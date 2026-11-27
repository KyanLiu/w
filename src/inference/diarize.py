"""
Diarization stage

Loads a pretrained pyannote diarization pipeline (language-agnostic), runs it over a 16 kHz mono WAV, and slices
the waveform into per-turn segments ready for transcription.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pyannote.audio import Pipeline
import torch
import numpy as np
from preprocess.constants import TARGET_SAMPLE_RATE
from preprocess.prepare_audio import load_wav_mono16k


@dataclass
class Segment:
    """One diarized step for a speaker"""
    start: float # seconds
    end: float # seconds
    speaker: str # anonymous label
    audio: np.ndarray = field(repr=False)  # mono float32 16 kHz slice
    text: str = "" # transcribed text

    @property
    def duration(self) -> float:
        return self.end - self.start


def load_pipeline(
    pipeline_name: str,
    hf_token: str | None,
    device: str | None = None,
):
    """Load a pyannote diarization pipeline"""

    pipeline = Pipeline.from_pretrained(pipeline_name, use_auth_token=hf_token)
    if pipeline is None:
        raise RuntimeError(
            f"Pipeline.from_pretrained({pipeline_name!r}) returned None"
        )
    if device:
        pipeline.to(torch.device(device))
    return pipeline


def _merge_adjacent_turns(
    turns: list[tuple[float, float, str]], merge_gap_seconds: float
) -> list[tuple[float, float, str]]:
    """
    Merge consecutive same-speaker turns separated by a gap <= merge_gap_seconds.
    Reduces fragmentation and avoids chopping words across tiny silences.
    Input turns must be sorted by start time.
    """
    if not turns:
        return turns
    merged: list[tuple[float, float, str]] = [turns[0]]
    for start, end, spk in turns[1:]:
        p_start, p_end, p_spk = merged[-1]
        if spk == p_spk and (start - p_end) <= merge_gap_seconds:
            merged[-1] = (p_start, max(p_end, end), p_spk)
        else:
            merged.append((start, end, spk))
    return merged


def _chunk_long_turn(
    start: float, end: float, max_seconds: float
) -> list[tuple[float, float]]:
    """Split a turn longer than max_seconds into <= max_seconds sub-spans."""
    if (end - start) <= max_seconds:
        return [(start, end)]
    spans: list[tuple[float, float]] = []
    t = start
    while t < end:
        spans.append((t, min(t + max_seconds, end)))
        t += max_seconds
    return spans


def diarize(
    wav_path: str,
    pipeline,
    *,
    num_speakers: int | None = 2,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    merge_gap_seconds: float = 0.5,
    max_segment_seconds: float = 30.0,
) -> list[Segment]:
    """
    Run diarization on a 16 kHz mono WAV and return per-turn audio segments.

    Speaker count: pass `num_speakers` when known.
    Optional `min_speakers`/`max_speakers` bound the estimate.

    Segments are merged (adjacent same-speaker, small gap) then any turn longer
    than `max_segment_seconds` is chunked so each slice fits Whisper's 30 s window.
    """
    diar_kwargs: dict = {}
    if num_speakers is not None:
        diar_kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            diar_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            diar_kwargs["max_speakers"] = max_speakers

    annotation = pipeline(wav_path, **diar_kwargs)

    # Collect (start, end, speaker) turns, sorted by start time.
    turns = [
        (float(segment.start), float(segment.end), str(speaker))
        for segment, _, speaker in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t[0])
    turns = _merge_adjacent_turns(turns, merge_gap_seconds)

    wave = load_wav_mono16k(wav_path)
    n_samples = len(wave)
    segments: list[Segment] = []
    for start, end, spk in turns:
        for s, e in _chunk_long_turn(start, end, max_segment_seconds):
            i0 = max(0, int(s * TARGET_SAMPLE_RATE))
            i1 = min(n_samples, int(e * TARGET_SAMPLE_RATE))
            if i1 <= i0:
                continue
            segments.append(Segment(start=s, end=e, speaker=spk, audio=wave[i0:i1]))
    return segments
