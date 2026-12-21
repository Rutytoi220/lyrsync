"""Unit tests for chunked emission stitching and overlap trimming."""

from __future__ import annotations

import pytest

from lyrsync.align import compute_chunked_emissions


def test_compute_chunked_emissions_trims_overlap_and_stitches() -> None:
    torch = pytest.importorskip("torch")

    # 10 seconds at 100 Hz sample rate -> 1000 samples; 10 frames per second (1 frame / 10 samples).
    sample_rate = 100
    total_samples = 1000
    waveform = torch.arange(total_samples, dtype=torch.float32).unsqueeze(0)

    def fake_model(chunk_wave):
        # Emit 1 frame per 10 samples containing the mean sample index in that frame.
        n = chunk_wave.shape[-1]
        num_frames = n // 10
        frames = (
            chunk_wave[:, : num_frames * 10]
            .reshape(1, num_frames, 10)
            .mean(dim=-1, keepdim=True)
        )
        return frames, None

    stitched = compute_chunked_emissions(
        fake_model,
        waveform,
        sample_rate=sample_rate,
        window_s=3.0,
        context_s=1.0,
        device="cpu",
    )

    assert stitched.shape == (1, 100, 1)
    expected = waveform.reshape(1, 100, 10).mean(dim=-1, keepdim=True)
    assert torch.allclose(stitched, expected)
