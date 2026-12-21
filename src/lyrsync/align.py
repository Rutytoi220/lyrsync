"""Pluggable forced alignment backends, VAD gating, and optional ASR fallback."""

from __future__ import annotations

import logging
import re
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from lyrsync.models import LineTiming, LyricsDocument, VocalSegment, WordTiming
from lyrsync.separate import MissingMLDependencyError, release_cuda_memory, select_device

logger = logging.getLogger(__name__)


def _split_display_words(line: str) -> list[str]:
    return [tok for tok in line.split() if tok]


def _normalize_token(token: str) -> str:
    return re.sub(r"[^\w']+", "", token.lower())


def _load_mono_16k(audio_path: Path):
    """Decode audio to a 16 kHz mono float32 numpy array via soundfile + torchaudio."""
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]

        tensor = torch.from_numpy(mono).unsqueeze(0)
        mono = (
            torchaudio.functional.resample(tensor, sr, 16000)
            .squeeze(0)
            .numpy()
            .astype(np.float32)
        )
    return mono


def detect_vad_segments(
    audio_path: Path,
    *,
    device: str = "cpu",
    min_speech_duration_s: float = 0.25,
    min_silence_duration_s: float = 0.4,
) -> list[VocalSegment]:
    """Detect vocal activity intervals via ONNX Silero VAD (bundled with faster-whisper).

    Works on PyTorch 2.16+ without torch.jit.load. Returns an empty list with a
    warning if ONNX VAD dependencies are unavailable.
    """
    try:
        from faster_whisper.vad import (  # type: ignore[import-not-found]
            VadOptions,
            get_speech_timestamps,
        )
    except ImportError:
        logger.warning(
            "ONNX Silero VAD unavailable (install faster-whisper/onnxruntime); "
            "skipping VAD gating for %s",
            audio_path.name,
        )
        return []

    try:
        mono = _load_mono_16k(audio_path)
        vad_opts = VadOptions(
            min_speech_duration_ms=int(min_speech_duration_s * 1000),
            min_silence_duration_ms=int(min_silence_duration_s * 1000),
        )
        timestamps = get_speech_timestamps(mono, vad_options=vad_opts, sampling_rate=16000)
        return [
            VocalSegment(
                start_s=float(ts["start"]) / 16000.0,
                end_s=float(ts["end"]) / 16000.0,
            )
            for ts in timestamps
        ]
    except Exception as exc:  # pragma: no cover - runtime decode/onnx error
        logger.warning(
            "ONNX VAD failed for %s (%s); continuing without VAD gating.", audio_path, exc
        )
        return []


def apply_vad_gating(
    doc: LyricsDocument,
    vad_segments: list[VocalSegment],
    *,
    max_word_duration_s: float = 4.0,
) -> LyricsDocument:
    """Clamp word/line ends that stretch across long silent instrumental breaks.

    Preserves monotonic word and line timestamps after clamping.
    """
    if not vad_segments:
        return doc

    ordered_vad = sorted(vad_segments, key=lambda s: s.start_s)

    def clamp_end(start_s: float, end_s: float) -> float:
        for seg in ordered_vad:
            if seg.start_s <= start_s <= seg.end_s:
                if end_s > seg.end_s + 0.5:
                    return min(end_s, seg.end_s + 0.25)
                return end_s
        return min(end_s, start_s + max_word_duration_s)

    gated_lines: list[LineTiming] = []
    prev_word_end = 0.0
    for line in doc.lines:
        gated_words: list[WordTiming] = []
        for word in line.words:
            start_s = max(word.start_s, prev_word_end)
            clamped_end = clamp_end(start_s, max(start_s, word.end_s))
            clamped_end = min(clamped_end, start_s + max_word_duration_s)
            end_s = max(start_s, clamped_end)
            prev_word_end = end_s
            gated_words.append(
                WordTiming(
                    text=word.text,
                    start_s=start_s,
                    end_s=end_s,
                    confidence=word.confidence,
                )
            )

        if gated_words:
            line_start = gated_words[0].start_s
            line_end = max(w.end_s for w in gated_words)
        else:
            line_start = max(line.start_s, prev_word_end)
            line_end = max(line_start, clamp_end(line_start, max(line_start, line.end_s)))
            prev_word_end = line_end

        gated_lines.append(
            LineTiming(
                text=line.text,
                start_s=line_start,
                end_s=line_end,
                words=gated_words,
                confidence=line.confidence,
            )
        )

    return LyricsDocument(
        lines=gated_lines,
        source=doc.source,
        language=doc.language,
        title=doc.title,
        artist=doc.artist,
        album=doc.album,
        duration_s=doc.duration_s,
    )


def _group_words_into_lines(
    display_lines: list[str],
    timed_words: list[WordTiming],
    *,
    title: str | None = None,
    artist: str | None = None,
    album: str | None = None,
    duration_s: float | None = None,
    language: str | None = None,
) -> LyricsDocument:
    """Re-attach aligned word timings to original display lyric lines."""
    lines: list[LineTiming] = []
    cursor = 0

    for display_line in display_lines:
        tokens = _split_display_words(display_line)
        if not tokens:
            continue
        matched: list[WordTiming] = []
        for token in tokens:
            if cursor >= len(timed_words):
                break
            tw = timed_words[cursor]
            matched.append(
                WordTiming(
                    text=token,
                    start_s=tw.start_s,
                    end_s=tw.end_s,
                    confidence=tw.confidence,
                )
            )
            cursor += 1
        if not matched:
            continue
        scores = [w.confidence for w in matched if w.confidence is not None]
        if scores:
            mean_score = sum(scores) / len(scores)
            min_score = min(scores)
            # Min-aware line confidence so a single loose word pulls the score down.
            line_conf = 0.7 * mean_score + 0.3 * min_score
        else:
            line_conf = None
        lines.append(
            LineTiming(
                text=display_line,
                start_s=matched[0].start_s,
                end_s=matched[-1].end_s,
                words=matched,
                confidence=line_conf,
            )
        )

    return LyricsDocument(
        lines=lines,
        source="aligned",
        language=language,
        title=title,
        artist=artist,
        album=album,
        duration_s=duration_s,
    )


class Aligner(ABC):
    """Abstract interface for forced alignment backends."""

    @abstractmethod
    def align(
        self,
        audio_path: Path,
        lines: list[str],
        *,
        language: str = "en",
        vad_segments: list[VocalSegment] | None = None,
        title: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        duration_s: float | None = None,
    ) -> LyricsDocument:
        """Align ground-truth lyric lines against the provided audio file."""


def validate_ctc_lengths(num_frames: int, tokenized_transcript: list[int]) -> None:
    """Validate that tokenized transcript can fit inside CTC emission frames.

    Raises ValueError with a clear message instead of crashing inside PyTorch
    forced_align when tokens are empty or exceed the available frames (including
    mandatory blank separators between consecutive repeated tokens).
    """
    if not tokenized_transcript:
        raise ValueError(
            "Empty alignment span: transcript tokens do not match aligner vocabulary."
        )
    if num_frames <= 0:
        raise ValueError("Empty alignment span: acoustic emission contains zero frames.")
    num_repeats = sum(
        1
        for prev, curr in zip(tokenized_transcript, tokenized_transcript[1:], strict=False)
        if prev == curr
    )
    required_frames = len(tokenized_transcript) + num_repeats
    if required_frames > num_frames:
        raise ValueError(
            f"CTC length overflow: transcript requires {required_frames} frames "
            f"(tokens={len(tokenized_transcript)}, repeats={num_repeats}) "
            f"but audio only has {num_frames} frames."
        )


def compute_chunked_emissions(
    model_fn,
    waveform,
    *,
    sample_rate: int = 16000,
    window_s: float = 30.0,
    context_s: float = 2.0,
    device: str = "cpu",
):
    """Run acoustic emission inference in overlapping windows and stitch on CPU.

    `model_fn` accepts a tensor of shape `(1, num_samples)` on `device` and returns
    `(emissions, ...)` or `emissions` of shape `(1, num_frames, vocab_size)`.
    Overlap context frames on both sides of each window are trimmed before concatenation
    so VRAM stays bounded even on 6-10 minute live tracks.
    """
    import torch  # type: ignore[import-not-found]

    total_samples = int(waveform.shape[-1])
    if total_samples == 0:
        raise ValueError("Cannot compute emissions for an empty waveform.")

    window_samples = int(round(window_s * sample_rate))
    context_samples = int(round(context_s * sample_rate))

    chunks = []
    start = 0
    while start < total_samples:
        end = min(total_samples, start + window_samples)
        ctx_start = max(0, start - context_samples)
        ctx_end = min(total_samples, end + context_samples)

        chunk_wave = waveform[:, ctx_start:ctx_end].to(device)
        with torch.inference_mode():
            out = model_fn(chunk_wave)
        chunk_em = out[0] if isinstance(out, tuple) else out
        chunk_em = chunk_em.detach().cpu()

        chunk_len = ctx_end - ctx_start
        num_frames = int(chunk_em.shape[1])
        # Map sample boundaries proportionally onto emission frames.
        trim_left = int(round((start - ctx_start) / chunk_len * num_frames))
        trim_right = int(round((ctx_end - end) / chunk_len * num_frames))
        keep_end = num_frames - trim_right if trim_right > 0 else num_frames
        if keep_end > trim_left:
            chunks.append(chunk_em[:, trim_left:keep_end, :])

        del chunk_wave, out, chunk_em
        start = end

    return torch.cat(chunks, dim=1)


class CTCForcedAligner(Aligner):
    """Primary wav2vec2/MMS_FA forced aligner with chunked GPU emission inference."""

    def __init__(
        self,
        *,
        device: str = "auto",
        model_name: str | None = None,
        window_s: float = 30.0,
        context_s: float = 2.0,
    ) -> None:
        self.device = select_device(device)
        self.model_name = model_name
        self.window_s = window_s
        self.context_s = context_s

    def align(
        self,
        audio_path: Path,
        lines: list[str],
        *,
        language: str = "en",
        vad_segments: list[VocalSegment] | None = None,
        title: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        duration_s: float | None = None,
    ) -> LyricsDocument:
        try:
            import ctc_forced_aligner as cfa  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
            import torchaudio  # type: ignore[import-not-found]
            import torchaudio.functional as F  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingMLDependencyError(
                "ctc-forced-aligner is not installed. Install ML extras with "
                "`pip install 'lyrsync[ml]'`."
            ) from exc

        if not hasattr(cfa, "align") or not hasattr(cfa, "load_transcript"):
            raise RuntimeError(
                "Unsupported ctc-forced-aligner version: expected align() and load_transcript()."
            )

        clean_lines = [line.strip() for line in lines if line.strip()]
        model = None
        emission = None
        waveform = None
        transcript_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write("\n".join(clean_lines) + "\n")
                transcript_path = Path(tmp.name)

            waveform = cfa.load_audio(str(audio_path), ret_type="torch")
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)

            model_type = self.model_name or "MMS_FA"
            if model_type == "MMS_FA":
                bundle = torchaudio.pipelines.MMS_FA
                dictionary = bundle.get_dict(star=None)
                transcript, _ = cfa.load_transcript(str(transcript_path), dictionary)
                model = bundle.get_model(with_star=False).to(self.device)
            else:
                bundle = getattr(torchaudio.pipelines, model_type)
                labels = bundle.get_labels()
                dictionary = {char.lower(): idx for idx, char in enumerate(labels)}
                transcript, _ = cfa.load_transcript(str(transcript_path), dictionary)
                model = bundle.get_model().to(self.device)

            model.eval()
            emission = compute_chunked_emissions(
                model,
                waveform,
                sample_rate=bundle.sample_rate,
                window_s=self.window_s,
                context_s=self.context_s,
                device=self.device,
            )
            # Free acoustic model VRAM before running CTC forced alignment on CPU.
            del model
            model = None
            release_cuda_memory()

            tokenized_transcript = [
                dictionary[c]
                for word in transcript
                for c in word
                if c in dictionary and dictionary[c] != 0
            ]
            num_frames = int(emission.size(1))
            validate_ctc_lengths(num_frames, tokenized_transcript)

            aligned_tokens, alignment_scores = cfa.align(
                emission.to("cpu"), tokenized_transcript, torch.device("cpu")
            )
            token_spans = F.merge_tokens(aligned_tokens[0], alignment_scores[0])
            word_spans = cfa.unflatten(token_spans, [len(word) for word in transcript])
            if not token_spans or not word_spans or alignment_scores[0].numel() == 0:
                raise ValueError(
                    "Empty alignment span: transcript tokens do not match aligner vocabulary."
                )

            ratio = float(waveform.size(1)) / float(num_frames)
            # alignment_scores has shape (1, T); slice batch 0 directly instead of
            # cfa._postprocess_results() which slices the batch dim and returns 0.0.
            frame_scores_1d = alignment_scores[0].detach().cpu()
            frame_probs_1d = torch.exp(frame_scores_1d.clamp(max=0.0))

            word_timestamps = []
            for word_text, span in zip(transcript, word_spans, strict=False):
                if not span:
                    raise ValueError(
                        "Empty alignment span: transcript tokens do not match aligner vocabulary."
                    )
                start_frame = int(span[0].start)
                end_frame = int(span[-1].end)
                x0 = int(ratio * start_frame)
                x1 = int(ratio * end_frame)
                if end_frame > start_frame:
                    word_conf = float(frame_probs_1d[start_frame:end_frame].mean().item())
                else:
                    word_conf = float(frame_probs_1d[start_frame].item())
                word_timestamps.append(
                    {
                        "start": x0 / bundle.sample_rate,
                        "end": x1 / bundle.sample_rate,
                        "text": word_text,
                        "score": max(0.0, min(1.0, word_conf)),
                    }
                )
        finally:
            if transcript_path is not None and transcript_path.exists():
                transcript_path.unlink(missing_ok=True)
            del emission, waveform, model
            release_cuda_memory()

        timed_words: list[WordTiming] = []
        for item in word_timestamps:
            text = str(item["text"])
            raw_score = item.get("score")
            conf: float | None = None
            if raw_score is not None:
                conf = max(0.0, min(1.0, float(raw_score)))
            timed_words.append(
                WordTiming(
                    text=text,
                    start_s=float(item["start"]),
                    end_s=float(item["end"]),
                    confidence=conf,
                )
            )
        doc = _group_words_into_lines(
            clean_lines,
            timed_words,
            title=title,
            artist=artist,
            album=album,
            duration_s=duration_s,
            language=language,
        )
        return apply_vad_gating(doc, vad_segments or [])


class ASRTranscriber(ABC):
    """Abstract interface for fallback ASR transcription when no lyrics exist."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        title: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        duration_s: float | None = None,
    ) -> LyricsDocument:
        """Transcribe audio to a LyricsDocument marked source='asr_fallback'."""


class FasterWhisperFallback(ASRTranscriber):
    """Fallback ASR using faster-whisper with word timestamps."""

    def __init__(self, *, model_size: str = "medium", device: str = "auto") -> None:
        self.model_size = model_size
        resolved = select_device(device)
        self.device = "cuda" if resolved == "cuda" else "cpu"

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        title: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        duration_s: float | None = None,
    ) -> LyricsDocument:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingMLDependencyError(
                "faster-whisper is not installed. Install ML extras with "
                "`pip install 'lyrsync[ml]'`."
            ) from exc

        compute_type = "float16" if self.device == "cuda" else "int8"
        model = WhisperModel(self.model_size, device=self.device, compute_type=compute_type)
        lines: list[LineTiming] = []
        detected_language = language
        audio_input: str | object = str(audio_path)
        try:
            audio_input = _load_mono_16k(audio_path)
        except Exception as exc:
            logger.debug("Falling back to path input for faster-whisper (%s)", exc)

        try:
            segments, info = model.transcribe(
                audio_input,  # type: ignore[arg-type]
                language=language,
                word_timestamps=True,
                vad_filter=True,
            )
            detected_language = getattr(info, "language", language)
            for seg in segments:
                words: list[WordTiming] = []
                for w in seg.words or []:
                    words.append(
                        WordTiming(
                            text=w.word.strip(),
                            start_s=float(w.start),
                            end_s=float(w.end),
                            confidence=float(w.probability) if w.probability is not None else None,
                        )
                    )
                text = seg.text.strip()
                if not text:
                    continue
                conf_vals = [w.confidence for w in words if w.confidence is not None]
                lines.append(
                    LineTiming(
                        text=text,
                        start_s=float(seg.start),
                        end_s=float(seg.end),
                        words=words,
                        confidence=sum(conf_vals) / len(conf_vals) if conf_vals else None,
                    )
                )
        finally:
            del model
            release_cuda_memory()
        return LyricsDocument(
            lines=lines,
            source="asr_fallback",
            language=detected_language,
            title=title,
            artist=artist,
            album=album,
            duration_s=duration_s,
        )
