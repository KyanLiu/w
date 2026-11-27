"""
Phase E orchestrator: offline diarization + transcription of recordings.

For each input recording:
  1. normalize audio -> 16 kHz mono PCM-16 WAV (reuses preprocess conversion),
  2. diarize -> per-turn segments (pyannote),
  3. greedy-transcribe each segment with the frozen Phase C Whisper model
     (reuses the shared eval.decode helper),
  4. stitch -> speaker-attributed transcript (JSON + .txt).

Run:
    python -m inference.transcribe --config configs/infer.yaml --audio <file-or-dir>

The model + diarization pipeline are loaded once and reused across all inputs.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import torch
import yaml
from transformers import WhisperForConditionalGeneration

from preprocess.prepare_audio import to_wav16k
from training.dataset import load_processor
from eval.decode import transcribe_arrays
from inference.diarize import load_pipeline, diarize
from inference.stitch import build_turns, write_transcript


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma"}


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _collect_inputs(audio_arg: str) -> list[Path]:
    # Returns all audios in the path
    p = Path(audio_arg)
    if p.is_dir():
        files = sorted(f for f in p.iterdir()
                       if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        if not files:
            raise SystemExit(f"[infer] no audio files found in {p}")
        return files
    if p.is_file():
        return [p]
    raise SystemExit(f"[infer] audio path not found: {audio_arg}")


def _process_one(
    src: Path, model, processor, pipeline, cfg: dict, device, tmp_dir: Path
) -> None:
    stem = src.stem
    dec = cfg.get("decoding", {})
    diar = cfg.get("diarization", {})

    # Normalize to 16 kHz mono WAV
    wav_path = tmp_dir / f"{stem}.16k.wav"
    to_wav16k(str(src), str(wav_path))

    # Diarize + slice/partition
    t0 = time.time()
    segments = diarize(
        str(wav_path),
        pipeline,
        num_speakers=diar.get("num_speakers", 2),
        min_speakers=diar.get("min_speakers"),
        max_speakers=diar.get("max_speakers"),
        merge_gap_seconds=diar.get("merge_gap_seconds", 0.5),
        max_segment_seconds=cfg.get("max_audio_seconds", 30),
    )
    n_speakers = len({s.speaker for s in segments})
    t_diar = time.time() - t0
    print(f"[infer] {stem}: {len(segments)} segments, {n_speakers} speakers "
          f"(diarize {t_diar:.1f}s)")

    if not segments:
        print(f"[infer][skip] {stem}: diarization produced no speech segments")
        return

    # Transcribe each segment (greedy, kk)
    t0 = time.time()
    texts = transcribe_arrays(
        model,
        processor,
        [s.audio for s in segments],
        device=device,
        language=cfg.get("language", "kk"),
        task=cfg.get("task", "transcribe"),
        num_beams=dec.get("num_beams", 1),
        do_sample=dec.get("do_sample", False),
        generation_max_length=dec.get("generation_max_length", 225),
        batch_size=dec.get("per_device_eval_batch_size", 16),
    )
    for seg, text in zip(segments, texts):
        seg.text = text
    t_asr = time.time() - t0

    # Stitch + write
    turns = build_turns(segments, cfg.get("speaker_names"))
    header = {
        "source": str(src),
        "model": cfg["model"],
        "diarization_pipeline": diar.get("pipeline"),
        "num_speakers_requested": diar.get("num_speakers", 2),
        "num_speakers_found": n_speakers,
        "merge_gap_seconds": diar.get("merge_gap_seconds", 0.5),
        "language": cfg.get("language", "kk"),
    }
    jp, tp = write_transcript(turns, header, cfg.get("output_dir", "results/transcripts"), stem)
    print(f"[infer] {stem}: {len(turns)} turns (transcribe {t_asr:.1f}s) "
          f"-> {jp.name}, {tp.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="path to inference YAML")
    parser.add_argument("--audio", required=True,
                        help="a single audio file or a directory of recordings")
    args = parser.parse_args()

    # Load a root .env (if present) into os.environ so HF_TOKEN exists
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    cfg = _load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[infer] device={device}")

    inputs = _collect_inputs(args.audio)
    print(f"[infer] {len(inputs)} recording(s) to process")

    # Load the transcription model + processor once.
    model_path = cfg["model"]
    print(f"[infer] loading transcription model: {model_path}")
    processor = load_processor(model_path)
    model = WhisperForConditionalGeneration.from_pretrained(model_path).to(device)
    model.generation_config.language = cfg.get("language", "kk")
    model.generation_config.task = cfg.get("task", "transcribe")
    model.generation_config.forced_decoder_ids = None

    # Load the diarization pipeline once.
    diar = cfg.get("diarization", {})
    pipeline_name = diar.get("pipeline", "pyannote/speaker-diarization-3.1")
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("[infer][warn] HF_TOKEN not set; gated pyannote download may fail")
    print(f"[infer] loading diarization pipeline: {pipeline_name}")
    pipeline = load_pipeline(pipeline_name, hf_token, device=str(device))

    with tempfile.TemporaryDirectory(prefix="phase_e_") as tmp:
        tmp_dir = Path(tmp)
        for src in inputs:
            try:
                _process_one(src, model, processor, pipeline, cfg, device, tmp_dir)
            except Exception as e:  # keep going across a batch
                print(f"[infer][error] {src.name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
