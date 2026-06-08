#!/usr/bin/env python3
"""Run inference with official Hugging Face MOSS-Audio-Tokenizer checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from audio_tokenizer.hf_moss import decode_codes
from audio_tokenizer.hf_moss import encode_audio
from audio_tokenizer.hf_moss import is_hf_moss_checkpoint
from audio_tokenizer.hf_moss import load_audio
from audio_tokenizer.hf_moss import load_codes
from audio_tokenizer.hf_moss import load_hf_moss_model
from audio_tokenizer.hf_moss import save_audio
from audio_tokenizer.hf_moss import save_codes


def resolve_device(requested: str) -> str:
    if requested != "cpu" and not torch.cuda.is_available():
        return "cpu"
    return requested


def load_model_or_fail(args):
    if not is_hf_moss_checkpoint(args.model):
        raise ValueError(
            f"{args.model!r} does not look like an official HF MOSS-Audio-Tokenizer checkpoint."
        )
    device = resolve_device(args.device)
    start = time.time()
    model = load_hf_moss_model(args.model, device=device)
    print(f"Loaded official HF MOSS model in {time.time() - start:.2f}s on {device}")
    return model, device


def write_summary(path: str | None, summary: dict) -> None:
    if not path:
        return
    summary_path = Path(path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def encode(args) -> None:
    model, device = load_model_or_fail(args)
    audio = load_audio(
        args.input,
        target_sample_rate=model.sampling_rate,
        device=device,
        mono=not args.keep_channels,
    )

    start = time.time()
    codes = encode_audio(
        model,
        audio,
        num_quantizers=args.num_quantizers,
        chunk_duration=args.chunk_duration,
    )
    elapsed = time.time() - start

    save_codes(codes, args.output)
    print(f"Saved codes {tuple(codes.shape)} -> {args.output}")
    write_summary(
        args.summary,
        {
            "mode": "encode",
            "model": args.model,
            "input": args.input,
            "output": args.output,
            "sample_rate": model.sampling_rate,
            "codes_shape": list(codes.shape),
            "encode_sec": round(elapsed, 3),
            "device": device,
        },
    )


def decode(args) -> None:
    model, device = load_model_or_fail(args)
    codes = load_codes(args.input)

    start = time.time()
    audio = decode_codes(
        model,
        codes,
        device=device,
        num_quantizers=args.num_quantizers,
        chunk_duration=args.chunk_duration,
    )
    elapsed = time.time() - start

    save_audio(audio, args.output, sample_rate=model.sampling_rate)
    print(f"Saved audio {tuple(audio.shape)} -> {args.output}")
    write_summary(
        args.summary,
        {
            "mode": "decode",
            "model": args.model,
            "input": args.input,
            "output": args.output,
            "sample_rate": model.sampling_rate,
            "codes_shape": list(codes.shape),
            "audio_shape": list(audio.shape),
            "decode_sec": round(elapsed, 3),
            "device": device,
        },
    )


def reconstruct(args) -> None:
    model, device = load_model_or_fail(args)
    audio = load_audio(
        args.input,
        target_sample_rate=model.sampling_rate,
        device=device,
        mono=not args.keep_channels,
    )

    start = time.time()
    codes = encode_audio(
        model,
        audio,
        num_quantizers=args.num_quantizers,
        chunk_duration=args.chunk_duration,
    )
    encode_sec = time.time() - start

    start = time.time()
    recon = decode_codes(
        model,
        codes,
        device=device,
        num_quantizers=args.num_quantizers,
        chunk_duration=args.chunk_duration,
    )
    decode_sec = time.time() - start

    save_audio(recon, args.output, sample_rate=model.sampling_rate)
    if args.codes_output:
        save_codes(codes, args.codes_output)

    print(f"Saved reconstruction {tuple(recon.shape)} -> {args.output}")
    write_summary(
        args.summary,
        {
            "mode": "reconstruct",
            "model": args.model,
            "input": args.input,
            "output": args.output,
            "codes_output": args.codes_output,
            "sample_rate": model.sampling_rate,
            "codes_shape": list(codes.shape),
            "audio_shape": list(recon.shape),
            "encode_sec": round(encode_sec, 3),
            "decode_sec": round(decode_sec, 3),
            "device": device,
        },
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Inference for official Hugging Face MOSS-Audio-Tokenizer checkpoints."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="Official HF MOSS checkpoint directory")
    common.add_argument("--input", required=True, help="Input audio or codes file")
    common.add_argument("--output", required=True, help="Output file")
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--num_quantizers", type=int, default=None)
    common.add_argument("--chunk_duration", type=float, default=10.0)
    common.add_argument("--summary", default="")

    encode_parser = subparsers.add_parser("encode", parents=[common])
    encode_parser.add_argument("--keep_channels", action="store_true")

    subparsers.add_parser("decode", parents=[common])

    reconstruct_parser = subparsers.add_parser("reconstruct", parents=[common])
    reconstruct_parser.add_argument("--codes_output", default="")
    reconstruct_parser.add_argument("--keep_channels", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "encode":
        encode(args)
    elif args.mode == "decode":
        decode(args)
    elif args.mode == "reconstruct":
        reconstruct(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
