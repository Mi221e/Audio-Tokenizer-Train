#!/usr/bin/env python3
"""Convert audio+text TSV manifests into CAT-code manifests for ASR fine-tuning."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from audio_tokenizer.asr.cat_tokenizer import encode_audio_batch_to_codes
from audio_tokenizer.asr.cat_tokenizer import encode_audio_to_codes
from audio_tokenizer.asr.cat_tokenizer import load_audio_cpu
from audio_tokenizer.asr.cat_tokenizer import load_cat_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_manifest", required=True)
    parser.add_argument("--output_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cat_checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk_duration", type=float, default=30.0)
    parser.add_argument("--n_quantizers", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_loader_workers", type=int, default=4)
    parser.add_argument("--num_saver_workers", type=int, default=2)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--world_size", type=int, default=None)
    parser.add_argument("--merge_only", action="store_true")
    return parser.parse_args()


def resolve_distributed_args(args):
    rank = (
        args.rank
        if args.rank is not None
        else int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    )
    world_size = (
        args.world_size
        if args.world_size is not None
        else int(os.environ.get("WORLD_SIZE", 1))
    )
    return rank, world_size


def shard_manifest_path(output_manifest: Path, rank: int) -> Path:
    return output_manifest.with_suffix(f"{output_manifest.suffix}.part{rank:04d}")


def merge_shards(output_manifest: Path, world_size: int):
    merged_rows = []
    for rank in range(world_size):
        part_path = shard_manifest_path(output_manifest, rank)
        if not part_path.exists():
            raise FileNotFoundError(f"Missing shard manifest: {part_path}")
        with open(part_path, "r", encoding="utf-8") as f:
            merged_rows.extend(line.rstrip("\n") for line in f if line.strip())

    with open(output_manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(merged_rows))
        if merged_rows:
            f.write("\n")


def main():
    args = parse_args()
    rank, world_size = resolve_distributed_args(args)
    output_manifest = Path(args.output_manifest)

    if args.merge_only:
        merge_shards(output_manifest, world_size)
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    codes_dir = output_dir / "codes"
    codes_dir.mkdir(parents=True, exist_ok=True)

    model = load_cat_model(args.cat_checkpoint, device=args.device)

    manifest_rows = []
    with open(args.input_manifest, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    shard_lines = [
        (idx, line) for idx, line in enumerate(lines) if idx % world_size == rank
    ]
    desc = (
        f"Pretokenizing rank {rank}/{world_size}"
        if world_size > 1
        else "Pretokenizing"
    )

    pending_batch = []
    batch_size = max(1, args.batch_size)
    save_futures = []
    processed_count = 0
    skipped_count = 0

    progress = tqdm(
        shard_lines,
        desc=desc,
        position=rank if world_size > 1 else 0,
        leave=True,
        dynamic_ncols=True,
    )

    def flush_pending(loader_pool, saver_pool):
        nonlocal pending_batch, manifest_rows, processed_count, skipped_count
        if not pending_batch:
            return

        encode_items = [item for item in pending_batch if item["codes"] is None]
        skipped_count += len(pending_batch) - len(encode_items)
        if encode_items:
            audios = list(
                loader_pool.map(
                    lambda item: load_audio_cpu(
                        item["audio_path"],
                        model.sample_rate,
                        pin_memory=(args.device == "cuda"),
                    ),
                    encode_items,
                )
            )
            order = sorted(
                range(len(encode_items)),
                key=lambda idx: audios[idx].shape[-1],
                reverse=True,
            )
            encode_items = [encode_items[idx] for idx in order]
            audios = [audios[idx] for idx in order]
            if len(audios) == 1:
                encoded = [
                    encode_audio_to_codes(
                        model,
                        audios[0],
                        chunk_duration=args.chunk_duration,
                        n_quantizers=args.n_quantizers,
                    )
                ]
            else:
                encoded = encode_audio_batch_to_codes(
                    model,
                    audios,
                    chunk_duration=args.chunk_duration,
                    n_quantizers=args.n_quantizers,
                )
            for item, codes in zip(encode_items, encoded):
                item["codes"] = codes
                save_futures.append(
                    saver_pool.submit(
                        np.save,
                        item["target_path"],
                        codes.astype(np.uint16, copy=False),
                    )
                )

        for item in pending_batch:
            manifest_rows.append(
                f"{item['target_path']}\t{item['text']}\t{item['codes'].shape[1]}"
            )
        processed_count += len(pending_batch)
        progress.set_postfix(
            processed=processed_count,
            skipped=skipped_count,
            batch=len(pending_batch),
        )
        pending_batch = []

    with ThreadPoolExecutor(max_workers=max(1, args.num_loader_workers)) as loader_pool:
        with ThreadPoolExecutor(max_workers=max(1, args.num_saver_workers)) as saver_pool:
            for idx, line in progress:
                parts = line.split("\t")
                if len(parts) < 2:
                    raise ValueError(
                        "Input manifest rows must be `audio_path<TAB>text` for CAT-ASR."
                    )
                audio_path, text = parts[0], parts[1]
                target_path = codes_dir / f"{idx:08d}_{Path(audio_path).stem}.npy"

                item = {
                    "audio_path": audio_path,
                    "text": text,
                    "target_path": target_path,
                    "codes": None,
                }
                if target_path.exists() and args.skip_existing:
                    item["codes"] = np.load(target_path)

                pending_batch.append(item)
                if len(pending_batch) >= batch_size:
                    flush_pending(loader_pool, saver_pool)

            flush_pending(loader_pool, saver_pool)

    for future in save_futures:
        future.result()
    progress.set_postfix(
        processed=processed_count,
        skipped=skipped_count,
        batch=0,
        status="done",
    )
    progress.close()

    shard_output_manifest = shard_manifest_path(output_manifest, rank)
    with open(shard_output_manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_rows))
        if manifest_rows:
            f.write("\n")


if __name__ == "__main__":
    main()
