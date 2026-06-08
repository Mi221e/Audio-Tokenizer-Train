#!/usr/bin/env python3
"""Train Qwen-style decoder-only ASR on pretokenized CAT discrete codes."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from audio_tokenizer.asr.dataset import CatASRCollator
from audio_tokenizer.asr.dataset import PretokenizedASRDataset
from audio_tokenizer.asr.modeling_cat_asr import CATASRModel

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    yaml = None
    YAML_AVAILABLE = False

try:
    from accelerate import Accelerator
    ACCELERATE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    Accelerator = None
    ACCELERATE_AVAILABLE = False

try:
    from rapidfuzz.distance import Levenshtein
    RAPIDFUZZ_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    Levenshtein = None
    RAPIDFUZZ_AVAILABLE = False

try:
    from transformers import get_scheduler
    from transformers import set_seed as hf_set_seed
    TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    get_scheduler = None
    hf_set_seed = None
    TRANSFORMERS_AVAILABLE = False

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    wandb = None
    WANDB_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume_from", default="")
    return parser.parse_args()


def load_config(path: str) -> dict:
    if not YAML_AVAILABLE:
        raise ImportError("PyYAML is required for `scripts/train_cat_asr.py`.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hf_set_seed is not None:
        hf_set_seed(seed)


def normalize_eval_text(text: str) -> str:
    """Normalize Indonesian ASR text the same way as the external scorer."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"\.{2,}", " ", text)
    text = text.replace("…", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)

    words = text.split()
    out = []
    i = 0
    while i < len(words):
        if i < len(words) - 1 and words[i] == words[i + 1]:
            out.append(f"{words[i]}-{words[i]}")
            i += 2
        else:
            out.append(words[i])
            i += 1

    return re.sub(r"\s+", " ", " ".join(out)).strip()


def metric_fn(metric_name: str, references: list[str], predictions: list[str]) -> float:
    if not RAPIDFUZZ_AVAILABLE:
        raise ImportError(
            "rapidfuzz is required for CAT-ASR validation metrics."
        )

    total_distance = 0
    total_length = 0

    for ref, hyp in zip(references, predictions):
        ref_n = normalize_eval_text(ref)
        hyp_n = normalize_eval_text(hyp)
        if not ref_n or not hyp_n:
            continue

        if metric_name == "cer":
            total_distance += Levenshtein.distance(ref_n, hyp_n)
            total_length += len(ref_n)
        else:
            ref_words = ref_n.split()
            hyp_words = hyp_n.split()
            total_distance += Levenshtein.distance(ref_words, hyp_words)
            total_length += len(ref_words)

    if total_length == 0:
        return float("nan")
    return float(total_distance / total_length)


def cycle(iterable):
    while True:
        for item in iterable:
            yield item


def build_dataloaders(config: dict, tokenizer):
    train_dataset = PretokenizedASRDataset(
        manifest_path=config["train_manifest"],
        num_codebooks=config.get("num_codebooks", 32),
        max_audio_frames=config.get("max_audio_frames"),
    )

    val_dataset = None
    if config.get("val_manifest"):
        val_dataset = PretokenizedASRDataset(
            manifest_path=config["val_manifest"],
            num_codebooks=config.get("num_codebooks", 32),
            max_audio_frames=config.get("max_audio_frames"),
        )

    collator = CatASRCollator(
        tokenizer=tokenizer,
        max_text_tokens=config.get("max_text_tokens", 256),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("train_batch_size", 1),
        shuffle=True,
        num_workers=config.get("num_workers", 0),
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.get("eval_batch_size", 1),
            shuffle=False,
            num_workers=config.get("num_workers", 0),
            collate_fn=collator,
            pin_memory=True,
        )
    return train_loader, val_loader


def build_eval_loader(config: dict, tokenizer):
    if not config.get("val_manifest"):
        return None
    val_dataset = PretokenizedASRDataset(
        manifest_path=config["val_manifest"],
        num_codebooks=config.get("num_codebooks", 32),
        max_audio_frames=config.get("max_audio_frames"),
    )
    collator = CatASRCollator(
        tokenizer=tokenizer,
        max_text_tokens=config.get("max_text_tokens", 256),
    )
    return DataLoader(
        val_dataset,
        batch_size=config.get("eval_batch_size", 1),
        shuffle=False,
        num_workers=config.get("num_workers", 0),
        collate_fn=collator,
        pin_memory=True,
    )


def evaluate(model, dataloader, accelerator, config: dict) -> dict:
    if dataloader is None:
        return {}

    model.eval()
    max_batches = config.get("eval_max_batches")
    losses = []
    predictions = []
    references = []
    num_beams = config.get("decode_num_beams", 1)
    max_new_tokens = config.get("decode_max_new_tokens", 200)

    iterator = dataloader
    if accelerator.is_main_process:
        iterator = tqdm(dataloader, desc="Evaluating", leave=False)

    for batch_idx, batch in enumerate(iterator):
        if max_batches is not None and batch_idx >= max_batches:
            break

        speech_codes = batch["speech_codes"].to(accelerator.device)
        text_input_ids = batch["text_input_ids"].to(accelerator.device)
        attention_mask = batch["attention_mask"].to(accelerator.device)
        labels = batch["labels"].to(accelerator.device)
        speech_attention_mask = batch["speech_attention_mask"].to(accelerator.device)

        with torch.no_grad():
            outputs = model(
                speech_codes=speech_codes,
                text_input_ids=text_input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            gathered_loss = accelerator.gather_for_metrics(
                outputs.loss.detach().float().view(1)
            )
            losses.extend(gathered_loss.cpu().tolist())
            batch_predictions = model.generate(
                speech_codes=speech_codes,
                speech_attention_mask=speech_attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
            predictions.extend(batch_predictions)
            references.extend(batch["texts"])

    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        gathered_predictions = [None for _ in range(accelerator.num_processes)]
        gathered_references = [None for _ in range(accelerator.num_processes)]
        dist.all_gather_object(gathered_predictions, predictions)
        dist.all_gather_object(gathered_references, references)
        predictions = [
            text
            for rank_predictions in gathered_predictions
            for text in (rank_predictions or [])
        ]
        references = [
            text
            for rank_references in gathered_references
            for text in (rank_references or [])
        ]

    metrics = {}
    if accelerator.is_main_process and losses:
        metrics["val_loss"] = float(np.mean(losses))
    if accelerator.is_main_process and predictions and references:
        metrics[config.get("metric", "wer")] = metric_fn(
            config.get("metric", "wer"),
            references=references,
            predictions=predictions,
        )
        num_preview = max(int(config.get("eval_num_print_samples", 5)), 0)
        if num_preview > 0:
            metrics["sample_predictions"] = [
                {"reference": ref, "prediction": pred}
                for ref, pred in zip(references[:num_preview], predictions[:num_preview])
            ]

    model.train()
    return metrics


def save_checkpoint(model, output_dir: Path, step: int, tag: str):
    ckpt_dir = output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"step": step}, indent=2),
        encoding="utf-8",
    )


def should_use_wandb(config: dict) -> bool:
    if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return False
    return bool(config.get("use_wandb", False) or os.environ.get("WANDB_API_KEY"))


def init_wandb(config: dict, output_dir: Path):
    if not should_use_wandb(config):
        return None
    if not WANDB_AVAILABLE:
        raise ImportError("wandb is required when wandb logging is enabled.")

    try:
        return wandb.init(
            project=os.environ.get("WANDB_PROJECT") or config.get("wandb_project", "cat-asr"),
            entity=os.environ.get("WANDB_ENTITY") or config.get("wandb_entity") or None,
            name=os.environ.get("WANDB_RUN_NAME") or config.get("wandb_run_name") or None,
            notes=os.environ.get("WANDB_NOTES") or config.get("wandb_notes") or None,
            dir=str(output_dir),
            config={
                **config,
                "hostname": socket.gethostname(),
                "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "num_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            },
        )
    except Exception as exc:
        print(
            f"[WARN] wandb init failed: {exc}. "
            "Continuing training with wandb disabled."
        )
        return None


def main():
    if not ACCELERATE_AVAILABLE:
        raise ImportError("accelerate is required for `scripts/train_cat_asr.py`.")
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("transformers is required for `scripts/train_cat_asr.py`.")

    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = None

    set_seed(config.get("seed", 0))
    if not config.get("full_finetune", True):
        raise NotImplementedError(
            "This training entrypoint currently implements full-parameter fine-tuning only."
        )

    mixed_precision = "bf16" if config.get("bf16", True) else "no"
    accelerator = Accelerator(
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        mixed_precision=mixed_precision,
        log_with=None,
    )

    model_source = args.resume_from or config.get("model_checkpoint") or config["model_name"]
    if args.resume_from:
        model = CATASRModel.from_pretrained(args.resume_from)
    else:
        model = CATASRModel(
            model_name_or_path=model_source,
            num_codebooks=config.get("num_codebooks", 32),
            codebook_size=config.get("codebook_size", 1024),
            trust_remote_code=config.get("trust_remote_code", True),
            torch_dtype=torch.bfloat16 if config.get("bf16", True) else None,
        )

    if config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    if hasattr(model.llm, "config"):
        model.llm.config.use_cache = False

    train_loader, val_loader = build_dataloaders(config, tokenizer=model.tokenizer)

    optimizer = AdamW(
        model.parameters(),
        lr=config.get("peak_lr", 5e-5),
        weight_decay=config.get("weight_decay", 0.01),
    )

    num_epochs = int(config.get("num_epochs", 1))
    if num_epochs <= 0:
        raise ValueError("num_epochs must be >= 1.")

    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise RuntimeError("Train dataloader is empty.")
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = config.get("warmup_steps")
    if warmup_steps is None:
        warmup_ratio = float(config.get("warmup_ratio", 0.03))
        warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_scheduler(
        config.get("lr_scheduler", "cosine"),
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    best_metric = None
    metric_name = config.get("metric", "wer")
    global_step = 0
    eval_steps = int(config.get("eval_steps", 1000))
    save_steps = int(config.get("save_steps", 1000))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if accelerator.is_main_process:
        wandb_run = init_wandb(config, output_dir)

    for epoch in range(1, num_epochs + 1):
        progress = tqdm(
            train_loader,
            disable=not accelerator.is_main_process,
            desc=f"Epoch {epoch}/{num_epochs}",
            leave=True,
            dynamic_ncols=True,
        )

        for step_in_epoch, batch in enumerate(progress, start=1):
            with accelerator.accumulate(model):
                speech_codes = batch["speech_codes"].to(accelerator.device)
                text_input_ids = batch["text_input_ids"].to(accelerator.device)
                attention_mask = batch["attention_mask"].to(accelerator.device)
                labels = batch["labels"].to(accelerator.device)

                outputs = model(
                    speech_codes=speech_codes,
                    text_input_ids=text_input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), config.get("max_grad_norm", 1.0)
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1

            if (
                accelerator.is_main_process
                and global_step % config.get("logging_steps", 10) == 0
            ):
                train_log = {
                    "train/loss": float(loss.detach().float().item()),
                    "train/lr": float(scheduler.get_last_lr()[0]),
                    "train/epoch": epoch,
                    "train/global_step": global_step,
                }
                progress.set_postfix(
                    loss=f"{train_log['train/loss']:.4f}",
                    lr=f"{train_log['train/lr']:.2e}",
                    gstep=global_step,
                )
                if wandb_run is not None:
                    wandb.log(train_log, step=global_step)

            if eval_steps > 0 and global_step % eval_steps == 0:
                if val_loader is not None:
                    unwrapped = accelerator.unwrap_model(model)
                    metrics = evaluate(unwrapped, val_loader, accelerator, config)
                else:
                    metrics = {}
                if accelerator.is_main_process and metrics:
                    metric_value = metrics.get(metric_name)
                    loss_value = metrics.get("val_loss")
                    sample_predictions = metrics.get("sample_predictions", [])
                    log_payload = {
                        "epoch": epoch,
                        "global_step": global_step,
                        "val_loss": loss_value,
                        metric_name: metric_value,
                    }
                    print(json.dumps(log_payload, ensure_ascii=False))
                    for idx, sample in enumerate(sample_predictions, start=1):
                        print(
                            json.dumps(
                                {
                                    "eval_sample": idx,
                                    "reference": sample["reference"],
                                    "prediction": sample["prediction"],
                                },
                                ensure_ascii=False,
                            )
                        )
                    if wandb_run is not None:
                        wandb_payload = {
                            "eval/epoch": epoch,
                            "eval/global_step": global_step,
                            "eval/val_loss": loss_value,
                            f"eval/{metric_name}": metric_value,
                        }
                        if sample_predictions:
                            wandb_payload["eval/sample_predictions"] = wandb.Table(
                                columns=["reference", "prediction"],
                                data=[
                                    [sample["reference"], sample["prediction"]]
                                    for sample in sample_predictions
                                ],
                            )
                        wandb.log(wandb_payload, step=global_step)
                    if metric_value is not None and (
                        best_metric is None or metric_value < best_metric
                    ):
                        best_metric = metric_value
                        save_checkpoint(unwrapped, output_dir, global_step, "best")
                accelerator.wait_for_everyone()

            if (
                accelerator.is_main_process
                and save_steps > 0
                and global_step % save_steps == 0
            ):
                save_checkpoint(
                    accelerator.unwrap_model(model),
                    output_dir,
                    global_step,
                    f"step_{global_step}",
                )

        progress.close()

        if accelerator.is_main_process and wandb_run is not None:
            wandb.log({"train/epoch_done": epoch}, step=global_step)

    if accelerator.is_main_process:
        save_checkpoint(accelerator.unwrap_model(model), output_dir, global_step, "final")
        if wandb_run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
