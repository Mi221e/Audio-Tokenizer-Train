#!/usr/bin/env python3
"""Run Omni/AuT encoder + Qwen3 decoder-only ASR inference from raw audio."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from audio_tokenizer.asr.modeling_omni_asr import OmniQwenASRModel
from audio_tokenizer.asr.raw_audio_dataset import RawAudioTextDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--num_beams", type=int, default=1)
    return parser.parse_args()


def load_waveform(path: str, sample_rate: int) -> torch.Tensor:
    dataset = RawAudioTextDataset.__new__(RawAudioTextDataset)
    dataset.sample_rate = sample_rate
    dataset.max_audio_seconds = None
    return RawAudioTextDataset._load_audio(dataset, path)


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model = OmniQwenASRModel.from_pretrained(
        args.model_checkpoint,
        llm_torch_dtype=torch.bfloat16 if device != "cpu" else None,
    )
    model = model.to(device).eval()

    waveform = load_waveform(args.input, sample_rate=args.sample_rate)
    with torch.no_grad():
        transcript = model.generate(
            [waveform.to(device)],
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
        )[0]

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(transcript + "\n", encoding="utf-8")
    else:
        print(transcript)


if __name__ == "__main__":
    main()
