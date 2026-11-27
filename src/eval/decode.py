"""
Shared greedy-decode helper.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import torch
from preprocess.constants import TARGET_SAMPLE_RATE


def transcribe_arrays(
    model: Any,
    processor: Any,
    arrays: list[np.ndarray],
    *,
    device: torch.device | str,
    language: str = "kk",
    task: str = "transcribe",
    num_beams: int = 1,
    do_sample: bool = False,
    generation_max_length: int = 225,
    batch_size: int = 16,
) -> list[str]:
    """
    Greedy-decode a list of mono float32 16 kHz audio arrays to text.

    Each array must already be mono float32 sampled at TARGET_SAMPLE_RATE
    (16 kHz) — the same contract dataset.py asserts for training/eval audio.
    Returns one decoded string per input array, in input order.
    """
    if not arrays:
        return []

    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    hyps: list[str] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(arrays), batch_size):
            chunk = arrays[start:start + batch_size]
            input_features = feature_extractor(
                chunk, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
            ).input_features.to(device)
            gen_ids = model.generate(
                input_features=input_features,
                num_beams=num_beams,
                do_sample=do_sample,
                max_length=generation_max_length,
                language=language,
                task=task,
            )
            hyps.extend(tokenizer.batch_decode(gen_ids, skip_special_tokens=True))
    return hyps
