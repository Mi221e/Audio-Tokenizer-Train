#!/usr/bin/env python3
"""Run CAT-ASR inference from waveform or pretokenized CAT codes."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from audio_tokenizer.asr.cat_tokenizer import encode_audio_to_codes
from audio_tokenizer.asr.cat_tokenizer import load_audio
from audio_tokenizer.asr.cat_tokenizer import load_cat_model
from audio_tokenizer.asr.cat_tokenizer import load_codes_file
from audio_tokenizer.asr.modeling_cat_asr import CATASRModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cat_checkpoint", default="")
    parser.add_argument("--chunk_duration", type=float, default=30.0)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--num_beams", type=int, default=1)
    return parser.parse_args()


def load_input_codes(args, device: str):
    input_path = Path(args.input)
    if input_path.suffix == ".npy":
        codes = load_codes_file(input_path)
    else:
        if not args.cat_checkpoint:
            raise ValueError(
                "`--cat_checkpoint` is required when inferring from raw audio."
            )
        cat_model = load_cat_model(args.cat_checkpoint, device=device)
        audio = load_audio(str(input_path), cat_model.sample_rate, device)
        codes = encode_audio_to_codes(
            cat_model,
            audio,
            chunk_duration=args.chunk_duration,
        )
    codes_t = torch.from_numpy(codes).long().unsqueeze(0).to(device)
    attention_mask = torch.ones(codes_t.shape[0], codes_t.shape[2], dtype=torch.long, device=device)
    return codes_t, attention_mask


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    model = CATASRModel.from_pretrained(args.model_checkpoint)
    model = model.to(device).eval()

    speech_codes, speech_attention_mask = load_input_codes(args, device=device)
    with torch.no_grad():
        transcripts = model.generate(
            speech_codes=speech_codes,
            speech_attention_mask=speech_attention_mask,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
        )
    transcript = transcripts[0]

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(transcript + "\n", encoding="utf-8")
    else:
        print(transcript)


if __name__ == "__main__":
    main()
