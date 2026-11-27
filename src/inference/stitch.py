"""
Stitching stage: Assemble decoded segments into a transcript.

Takes diarized+transcribed segments, merges consecutive same-speaker segments
into readable turns, and emits a JSON with timestamps and a
human-readable .txt (one `SPEAKER_xx: text` line per turn).
"""
from __future__ import annotations
import json
from pathlib import Path
from inference.diarize import Segment


def _label(speaker: str, speaker_names: dict | None) -> str:
    if speaker_names and speaker in speaker_names:
        return speaker_names[speaker]
    return speaker


def build_turns(
    segments: list[Segment], speaker_names: dict | None = None
) -> list[dict]:
    """
    Merge consecutive same-speaker segments into turns.
    Returns a list of {speaker, start, end, text} dicts, ordered by start time.
    """
    ordered = sorted(segments, key=lambda s: s.start)
    turns: list[dict] = []
    for seg in ordered:
        text = seg.text.strip()
        label = _label(seg.speaker, speaker_names)
        if turns and turns[-1]["speaker"] == label:
            # extend the previous turn
            prev = turns[-1]
            prev["end"] = max(prev["end"], seg.end)
            prev["text"] = (prev["text"] + " " + text).strip() if text else prev["text"]
        else:
            turns.append(
                {"speaker": label, "start": seg.start, "end": seg.end, "text": text}
            )
    # drop empty turns (segments that decoded to nothing)
    return [t for t in turns if t["text"]]


def write_transcript(
    turns: list[dict],
    header: dict,
    output_dir: str,
    stem: str,
) -> tuple[Path, Path]:
    """Write <stem>.json (header + turns) and <stem>.txt (human transcript)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    txt_path = out / f"{stem}.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({**header, "turns": turns}, f, ensure_ascii=False, indent=2)

    lines = []
    for t in turns:
        ts = f"[{t['start']:.1f}-{t['end']:.1f}]"
        lines.append(f"{t['speaker']} {ts}: {t['text']}")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))

    return json_path, txt_path
