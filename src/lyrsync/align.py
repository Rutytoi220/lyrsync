"""Pluggable forced alignment backends, VAD gating, and optional ASR fallback."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path

from lyrsync.models import LineTiming, LyricsDocument, VocalSegment, WordTiming
from lyrsync.separate import MissingMLDependencyError, release_cuda_memory, select_device

logger = logging.getLogger(__name__)


def _split_display_words(line: str) -> list[str]:
    return [tok for tok in line.split() if tok]


def _normalize_token(token: str) -> str:
    return re.sub(r"[^\w']+", "", token.lower())


def detect_vad_segments(
    audio_path: Path,
    *,
    device: str = "cpu",
    min_speech_duration_s: float = 0.25,
    min_silence_duration_s: float = 0.4,
) -> list[VocalSegment]:
    """Detect vocal activity intervals using torchaudio/silero-vad when available.

    Returns an empty list when optional VAD dependencies are not installed so
    callers can gracefully degrade while logging a debug message.
    """
    try:
        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]
    except ImportError:
        logger.debug("torch/torchaudio not installed; skipping VAD gating for %s", audio_path.name)
        return []

    try:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        get_speech_timestamps = utils[0]
        waveform, sample_rate = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
            sample_rate = 16000
        model.to(device)
        timestamps = get_speech_timestamps(
            waveform.squeeze(0).to(device),
            model,
            sampling_rate=sample_rate,
            min_speech_duration_ms=int(min_speech_duration_s * 1000),
            min_silence_duration_ms=int(min_silence_duration_s * 1000),
        )
        return [
            VocalSegment(
                start_s=float(ts["start"]) / sample_rate,
                end_s=float(ts["end"]) / sample_rate,
            )
            for ts in timestamps
        ]
    except Exception as exc:  # pragma: no cover - optional runtime model download
        logger.warning("VAD failed for %s (%s); continuing without VAD gating.", audio_path, exc)
        return []


def apply_vad_gating(
    doc: LyricsDocument,
    vad_segments: list[VocalSegment],
    *,
    max_word_duration_s: float = 4.0,
) -> LyricsDocument:
    """Clamp word/line ends that stretch across long silent instrumental breaks."""
    if not vad_segments:
        return doc

    ordered_vad = sorted(vad_segments, key=lambda s: s.start_s)

    def clamp_end(start_s: float, end_s: float) -> float:
        # Find the VAD segment containing or immediately preceding start_s.
        for seg in ordered_vad:
            if seg.start_s <= start_s <= seg.end_s:
                if end_s > seg.end_s + 0.5:
                    return min(end_s, seg.end_s + 0.25)
                return end_s
        return min(end_s, start_s + max_word_duration_s)

    gated_lines: list[LineTiming] = []
    for line in doc.lines:
        gated_words: list[WordTiming] = []
        for word in line.words:
            clamped_end = clamp_end(word.start_s, word.end_s)
            clamped_end = min(clamped_end, word.start_s + max_word_duration_s)
            gated_words.append(
                WordTiming(
                    text=word.text,
                    start_s=word.start_s,
                    end_s=max(word.start_s, clamped_end),
                    confidence=word.confidence,
                )
            )

        if gated_words:
            line_start = gated_words[0].start_s
            line_end = max(w.end_s for w in gated_words)
        else:
            line_start = line.start_s
            line_end = max(line.start_s, clamp_end(line.start_s, line.end_s))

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
        line_conf = sum(scores) / len(scores) if scores else None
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


class CTCForcedAligner(Aligner):
    """Primary wav2vec2 forced aligner backed by ctc-forced-aligner."""

    def __init__(self, *, device: str = "auto", model_name: str | None = None) -> None:
        self.device = select_device(device)
        self.model_name = model_name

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
            from ctc_forced_aligner import (  # type: ignore[import-not-found]
                generate_emissions,
                get_alignments,
                get_spans,
                load_alignment_model,
                load_audio,
                postprocess_results,
                preprocess_text,
            )
        except ImportError as exc:
            raise MissingMLDependencyError(
                "ctc-forced-aligner is not installed. Install ML extras with "
                "`pip install 'lyrsync[ml]'`."
            ) from exc

        model, tokenizer = load_alignment_model(self.device)
        waveform = None
        emissions = None
        try:
            waveform = load_audio(str(audio_path), model.dtype, model.device)
            emissions, stride = generate_emissions(model, waveform)

            full_text = " ".join(line for line in lines if line.strip())
            tokens_starred, text_starred = preprocess_text(
                full_text,
                romanize=True,
                language=language,
            )
            segments, scores, blank_token = get_alignments(emissions, tokens_starred, tokenizer)
            spans = get_spans(tokens_starred, segments, blank_token)
            word_timestamps = postprocess_results(text_starred, spans, stride, scores)
        finally:
            del emissions, waveform, model, tokenizer
            release_cuda_memory()

        timed_words: list[WordTiming] = [
            WordTiming(
                text=str(item["text"]),
                start_s=float(item["start"]),
                end_s=float(item["end"]),
                confidence=float(item["score"]) if "score" in item else None,
            )
            for item in word_timestamps
        ]
        doc = _group_words_into_lines(
            lines,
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
            # Decode via numpy/torchaudio/soundfile to bypass PyAV API changes
            # (e.g. faster-whisper passing deprecated metadata_errors to av.open).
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
            audio_input = mono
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
