"""
CAT Training Script — reproduces MOSS-Audio-Tokenizer (arXiv:2602.10934).

Two-stage training (paper Appendix A.3):
  Stage 1 – Non-adversarial pretraining:
      Losses: mel/loss + vq/commitment_loss + vq/codebook_loss + sem/loss
      Steps: 520 000  |  Batch: 1536  |  LR: 1e-4  |  No discriminator.

  Stage 2 – Adversarial fine-tuning:
      Losses: mel/loss + vq/* + sem/loss + adv/gen_loss + adv/feat_loss
      Steps: 500 000  |  Batch: 768   |  LR: 1e-4
      Loads Stage-1 checkpoint; adds discriminator training.

Semantic joint optimisation (paper Section 3.2):
  SemanticLLMHead (audio_proj + 0.5B LLM) is trained end-to-end with the
  CAT generator.  A dedicated ``optimizer_sem`` (semantic/AdamW.*) is used
  so LR and weight_decay can be tuned independently of the CAT generator.
  Checkpoint includes {save_path}/{tag}/semantic_head/{weights,optimizer,
  scheduler}.pth so that resume restores the fully-trained head state rather
  than re-initialising from the pre-trained LLM.

  To freeze the LLM backbone and only train audio_proj, set freeze_llm: true
  in the config (or pass --freeze_llm true on the CLI).

Usage (single GPU, stage 1):
    python scripts/train_cat.py \
        --args.load conf/cat/small.yml \
        --training_stage 1

Usage (DDP, stage 2, resume from stage-1 ckpt):
    torchrun --nproc_per_node 8 scripts/train_cat.py \
        --args.load conf/cat/base.yml \
        --training_stage 2 \
        --resume true \
        --resume_from runs/cat_stage1 \
        --save_path runs/cat_stage2
"""

import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import argbind
import torch
import torch.distributed as dist
from audiotools import AudioSignal
from audiotools import ml
from audiotools.core import util
from audiotools.ml.decorators import timer, Tracker, when
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from audio_tokenizer.models.cat import CAT
from audio_tokenizer.models.discriminator import Discriminator
from audio_tokenizer.nn.loss import CATMelSpectrogramLoss, GANLoss, SemanticCrossEntropyLoss
from audio_tokenizer.data.dataset import AudioTextDataset, AudioTextBatch

warnings.filterwarnings("ignore", category=UserWarning)

torch.backends.cudnn.benchmark = bool(int(os.getenv("CUDNN_BENCHMARK", 1)))


# ---------------------------------------------------------------------------
# argbind-bound wrappers
# ---------------------------------------------------------------------------

@argbind.bind("generator", "discriminator", "semantic")
def AdamW(
    params,
    lr: float = 1e-4,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    amsgrad: bool = False,
):
    if not isinstance(betas, tuple):
        betas = tuple(betas)
    return torch.optim.AdamW(
        params, lr=lr, betas=betas, eps=eps,
        weight_decay=weight_decay, amsgrad=amsgrad,
    )


@argbind.bind("generator", "discriminator", "semantic")
def ExponentialLR(optimizer, gamma: float = 1.0):
    return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)


Accelerator = argbind.bind(ml.Accelerator, without_prefix=True)

# Model bindings
CAT = argbind.bind(CAT)
Discriminator = argbind.bind(Discriminator)

# Loss bindings
CATMelSpectrogramLoss = argbind.bind(CATMelSpectrogramLoss)
SemanticCrossEntropyLoss = argbind.bind(SemanticCrossEntropyLoss)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

@argbind.bind("train", "val")
def build_audio_text_dataset(
    manifest_path: str = "",
    sample_rate: int = 24000,
    segment_duration: float = 3.0,
    max_text_length: int = 256,
    random_crop: bool = True,
    llm_name: str = "",
) -> Optional[AudioTextDataset]:
    """Build AudioTextDataset from a manifest file.

    The tokenizer is loaded lazily only when ``llm_name`` is non-empty so that
    stage-1 audio-only training does not require the LLM to be downloaded.
    """
    if not manifest_path:
        return None

    tokenizer = None
    if llm_name:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        except Exception as e:
            print(f"[WARNING] Could not load tokenizer from {llm_name!r}: {e}")

    return AudioTextDataset(
        manifest_path=manifest_path,
        sample_rate=sample_rate,
        segment_duration=segment_duration,
        tokenizer=tokenizer,
        max_text_length=max_text_length,
        random_crop=random_crop,
    )


def get_infinite_loader(dataloader):
    while True:
        for batch in dataloader:
            yield batch


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------

@dataclass
class State:
    generator: CAT
    optimizer_g: torch.optim.Optimizer
    scheduler_g: torch.optim.lr_scheduler._LRScheduler

    discriminator: Optional[Discriminator]
    optimizer_d: Optional[torch.optim.Optimizer]
    scheduler_d: Optional[torch.optim.lr_scheduler._LRScheduler]

    mel_loss: CATMelSpectrogramLoss
    gan_loss: Optional[GANLoss]
    sem_loss: SemanticCrossEntropyLoss

    # Semantic LLM head — kept as a separate reference so checkpoint() can
    # save/restore its weights independently of the CAT generator.
    semantic_head: Optional[torch.nn.Module]
    optimizer_sem: Optional[torch.optim.Optimizer]
    scheduler_sem: Optional[torch.optim.lr_scheduler._LRScheduler]

    train_data: Optional[AudioTextDataset]
    val_data: Optional[AudioTextDataset]

    tracker: Tracker
    training_stage: int   # 1 or 2
    sample_rate: int = 24000


# ---------------------------------------------------------------------------
# load()  — plain helper, NOT argbind-bound to avoid CLI arg conflicts
# ---------------------------------------------------------------------------

def load(
    args,
    accel: ml.Accelerator,
    tracker: Tracker,
    save_path: str,
    generator_config: str = "",
    resume_from: str = "",
    resume: bool = False,
    tag: str = "latest",
    load_weights: bool = False,
    training_stage: int = 1,
    llm_name: str = "Qwen/Qwen2.5-0.5B",
    llm_audio_dim: int = 768,
    use_semantic: bool = True,
    freeze_llm: bool = False,
) -> State:
    """Build all model/optimiser/data objects for one training run."""

    generator, g_extra = None, {}
    discriminator, d_extra = None, {}

    if resume:
        resume_root = Path(resume_from) if resume_from else Path(save_path)
        resume_folder = resume_root / tag
        tracker.print(f"Resuming from {str(Path('.').absolute())}/{resume_folder}")
        if not resume_folder.exists():
            raise FileNotFoundError(
                f"resume=True but checkpoint folder not found: {resume_folder}. "
                "Use --resume_from (or legacy --load_path) to point to a valid stage-1 run directory."
            )
        generator = CAT.from_pretrained(resume_folder)
        training_state_dir = resume_folder / "training_state"
        if training_state_dir.exists() and not load_weights:
            for filename in ("optimizer.pth", "scheduler.pth", "tracker.pth"):
                path = training_state_dir / filename
                if path.exists():
                    g_extra[filename] = torch.load(
                        path,
                        map_location="cpu",
                        weights_only=False,
                    )
        if (resume_folder / "discriminator").exists():
            discriminator, d_extra = Discriminator.load_from_folder(
                folder=str(resume_folder),
                map_location="cpu",
                package=not load_weights,
                weights_only=False,
            )

    if generator is None:
        generator = CAT.from_pretrained(generator_config) if generator_config else CAT()
    tracker.print(generator)
    _sample_rate = generator.sample_rate  # cache before prepare_model wraps it

    # Stage 2 always needs a discriminator
    if training_stage == 2 and discriminator is None:
        discriminator = Discriminator(sample_rate=_sample_rate)
        tracker.print(discriminator)

    generator = accel.prepare_model(generator)

    with argbind.scope(args, "generator"):
        optimizer_g = AdamW(generator.parameters())
        scheduler_g = ExponentialLR(optimizer_g)

    if "optimizer.pth" in g_extra:
        optimizer_g.load_state_dict(g_extra["optimizer.pth"])
    if "scheduler.pth" in g_extra:
        scheduler_g.load_state_dict(g_extra["scheduler.pth"])
    if "tracker.pth" in g_extra:
        tracker.load_state_dict(g_extra["tracker.pth"])

    optimizer_d, scheduler_d = None, None
    if discriminator is not None:
        discriminator = accel.prepare_model(discriminator)
        with argbind.scope(args, "discriminator"):
            optimizer_d = AdamW(discriminator.parameters())
            scheduler_d = ExponentialLR(optimizer_d)
        if "optimizer.pth" in d_extra:
            optimizer_d.load_state_dict(d_extra["optimizer.pth"])
        if "scheduler.pth" in d_extra:
            scheduler_d.load_state_dict(d_extra["scheduler.pth"])

    # Data
    with argbind.scope(args, "train"):
        train_data = build_audio_text_dataset()
    with argbind.scope(args, "val"):
        val_data = build_audio_text_dataset()

    # Losses
    mel_loss = CATMelSpectrogramLoss()
    gan_loss = GANLoss(discriminator) if discriminator is not None else None

    sem_loss = SemanticCrossEntropyLoss()
    semantic_head = None
    optimizer_sem = None
    scheduler_sem = None

    if use_semantic and llm_name:
        try:
            from audio_tokenizer.semantic.llm_head import SemanticLLMHead

            head = SemanticLLMHead(
                llm_name=llm_name,
                audio_dim=llm_audio_dim,
                freeze_llm=freeze_llm,
            )

            # ── Attempt to restore semantic head weights from checkpoint ──
            sem_ckpt_dir = None
            if resume:
                resume_root = Path(resume_from) if resume_from else Path(save_path)
                sem_ckpt_dir = resume_root / tag / "semantic_head"
            if sem_ckpt_dir is not None and (sem_ckpt_dir / "weights.pth").exists():
                ckpt_state = torch.load(
                    sem_ckpt_dir / "weights.pth",
                    map_location="cpu",
                    weights_only=False,
                )
                head.load_state_dict(ckpt_state)
                tracker.print(f"Restored SemanticLLMHead weights from {sem_ckpt_dir}")
            else:
                if resume:
                    tracker.print(
                        f"[WARNING] No saved SemanticLLMHead found at "
                        f"{sem_ckpt_dir}; starting from pre-trained LLM weights."
                    )
                else:
                    tracker.print(f"Loaded SemanticLLMHead from pre-trained {llm_name!r}")

            head = accel.prepare_model(head)
            sem_loss.set_head(head)
            semantic_head = head

            # ── Build semantic optimizer & scheduler ──────────────────────
            trainable_params = [p for p in head.parameters() if p.requires_grad]
            n_total = sum(p.numel() for p in head.parameters())
            n_trainable = sum(p.numel() for p in trainable_params)
            tracker.print(
                f"SemanticLLMHead: {n_total:,} total params, "
                f"{n_trainable:,} trainable "
                f"({'frozen LLM' if freeze_llm else 'LLM trainable'})"
            )

            if trainable_params:
                with argbind.scope(args, "semantic"):
                    optimizer_sem = AdamW(trainable_params)
                    scheduler_sem = ExponentialLR(optimizer_sem)

                # Restore semantic optimizer/scheduler state if available
                if sem_ckpt_dir is not None and (sem_ckpt_dir / "optimizer.pth").exists():
                    optimizer_sem.load_state_dict(
                        torch.load(
                            sem_ckpt_dir / "optimizer.pth",
                            map_location="cpu",
                            weights_only=False,
                        )
                    )
                    tracker.print("Restored semantic optimizer state.")
                if sem_ckpt_dir is not None and (sem_ckpt_dir / "scheduler.pth").exists():
                    scheduler_sem.load_state_dict(
                        torch.load(
                            sem_ckpt_dir / "scheduler.pth",
                            map_location="cpu",
                            weights_only=False,
                        )
                    )
            else:
                tracker.print(
                    "[WARNING] SemanticLLMHead has no trainable parameters "
                    "(freeze_llm=True and audio_proj frozen?). "
                    "Semantic loss will still flow back to the CAT encoder."
                )

        except Exception as e:
            tracker.print(f"[WARNING] Could not load SemanticLLMHead: {e}")

    return State(
        generator=generator,
        optimizer_g=optimizer_g,
        scheduler_g=scheduler_g,
        discriminator=discriminator,
        optimizer_d=optimizer_d,
        scheduler_d=scheduler_d,
        mel_loss=mel_loss,
        gan_loss=gan_loss,
        sem_loss=sem_loss,
        semantic_head=semantic_head,
        optimizer_sem=optimizer_sem,
        scheduler_sem=scheduler_sem,
        train_data=train_data,
        val_data=val_data,
        tracker=tracker,
        training_stage=training_stage,
        sample_rate=_sample_rate,
    )


# ---------------------------------------------------------------------------
# Train / validation loops
# ---------------------------------------------------------------------------

@timer()
def train_loop(state: State, batch: AudioTextBatch, accel, lambdas: dict) -> dict:
    state.generator.train()
    if state.discriminator is not None:
        state.discriminator.train()

    output = {}
    audio = batch.audio.to(accel.device)

    # ── Generator forward ──────────────────────────────────────────────────
    with accel.autocast():
        gen_out = state.generator(audio, state.sample_rate)
        recons_audio = gen_out["audio"]
        commitment_loss = gen_out["vq/commitment_loss"]
        codebook_loss = gen_out["vq/codebook_loss"]
        encoder_hs = gen_out["encoder_hidden_states"]

    recons = AudioSignal(recons_audio, state.sample_rate)
    signal = AudioSignal(audio, state.sample_rate)

    # ── Discriminator step (stage 2 only) ─────────────────────────────────
    if state.training_stage == 2 and state.gan_loss is not None:
        with accel.autocast():
            output["adv/disc_loss"] = state.gan_loss.discriminator_loss(recons, signal)

        state.optimizer_d.zero_grad()
        accel.backward(output["adv/disc_loss"])
        accel.scaler.unscale_(state.optimizer_d)
        output["other/grad_norm_d"] = torch.nn.utils.clip_grad_norm_(
            state.discriminator.parameters(), 10.0
        )
        accel.step(state.optimizer_d)
        state.scheduler_d.step()

    # ── Generator losses ──────────────────────────────────────────────────
    with accel.autocast():
        output["mel/loss"] = state.mel_loss(recons, signal)
        output["vq/commitment_loss"] = commitment_loss
        output["vq/codebook_loss"] = codebook_loss

        # Semantic loss (only for samples with text)
        if batch.has_text and batch.text_token_ids is not None:
            # Select only the audio hidden states for text-annotated samples
            text_hs = encoder_hs[batch.text_indices.to(accel.device)]
            text_ids = batch.text_token_ids.to(accel.device)
            tasks = batch.tasks
            # Average semantic loss across task types in batch
            sem_losses = []
            for task in set(tasks):
                task_mask = [t == task for t in tasks]
                task_ids = text_ids[[i for i, m in enumerate(task_mask) if m]]
                task_hs = text_hs[[i for i, m in enumerate(task_mask) if m]]
                sem_losses.append(state.sem_loss(task_hs, task_ids, task))
            output["sem/loss"] = torch.stack(sem_losses).mean()
        else:
            output["sem/loss"] = encoder_hs.new_zeros(1).squeeze()

        # Adversarial generator losses (stage 2)
        if state.training_stage == 2 and state.gan_loss is not None:
            output["adv/gen_loss"], output["adv/feat_loss"] = (
                state.gan_loss.generator_loss(recons, signal)
            )

        # Weighted sum
        total_loss = sum(
            v * output[k] for k, v in lambdas.items() if k in output
        )
        if isinstance(total_loss, torch.Tensor) and total_loss.numel() > 1:
            total_loss = total_loss.mean()
        output["loss"] = total_loss

    state.optimizer_g.zero_grad()
    if state.optimizer_sem is not None:
        state.optimizer_sem.zero_grad()
    accel.backward(output["loss"])

    accel.scaler.unscale_(state.optimizer_g)
    output["other/grad_norm"] = torch.nn.utils.clip_grad_norm_(
        state.generator.parameters(), 1e3
    )
    accel.step(state.optimizer_g)
    state.scheduler_g.step()

    if state.optimizer_sem is not None and state.semantic_head is not None:
        accel.scaler.unscale_(state.optimizer_sem)
        sem_trainable = [p for p in state.semantic_head.parameters() if p.requires_grad]
        output["other/grad_norm_sem"] = torch.nn.utils.clip_grad_norm_(
            sem_trainable, 1e3
        )
        accel.step(state.optimizer_sem)
        state.scheduler_sem.step()

    accel.update()

    output["other/learning_rate"] = state.optimizer_g.param_groups[0]["lr"]
    if state.optimizer_sem is not None:
        output["other/learning_rate_sem"] = state.optimizer_sem.param_groups[0]["lr"]
    output["other/batch_size"] = audio.shape[0] * accel.world_size
    return {k: v for k, v in sorted(output.items())}


@timer()
@torch.no_grad()
def val_loop(batch: AudioTextBatch, state: State, accel) -> dict:
    # In DDP mode, use the UNWRAPPED model so each rank runs independently
    # (avoids sync/deadlock on uneven validation batches). In single-process
    # mode (e.g. DataParallel), keep the wrapped model to use all visible GPUs.
    if dist.is_available() and dist.is_initialized() and accel.world_size > 1:
        model = accel.unwrap(state.generator)
    else:
        model = state.generator
    model.eval()
    audio = batch.audio.to(accel.device)
    gen_out = model(audio, state.sample_rate)
    recons = AudioSignal(gen_out["audio"], state.sample_rate)
    signal = AudioSignal(audio, state.sample_rate)
    mel = state.mel_loss(recons, signal)

    # Average the scalar loss across all ranks so every rank reports the same value.
    if dist.is_available() and dist.is_initialized():
        mel_t = mel.clone().detach()
        dist.all_reduce(mel_t, op=dist.ReduceOp.AVG)
        mel = mel_t

    return {
        "loss": mel,
        "mel/loss": mel,
    }


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def checkpoint(state: State, save_iters: list, save_path: str, accel):
    metadata = {"logs": state.tracker.history}
    tags = ["latest"]
    if state.tracker.is_best("val", "mel/loss"):
        tags.append("best")
    if state.tracker.step in save_iters:
        tags.append(f"{state.tracker.step // 1000}k")

    for tag in tags:
        generator_extra = {
            "optimizer.pth": state.optimizer_g.state_dict(),
            "scheduler.pth": state.scheduler_g.state_dict(),
            "tracker.pth": state.tracker.state_dict(),
            "metadata.pth": metadata,
        }
        accel.unwrap(state.generator).metadata = metadata
        generator_dir = Path(save_path) / tag
        accel.unwrap(state.generator).save_pretrained(generator_dir)
        training_state_dir = generator_dir / "training_state"
        training_state_dir.mkdir(exist_ok=True, parents=True)
        for filename, payload in generator_extra.items():
            torch.save(payload, training_state_dir / filename)
        if state.discriminator is not None and state.optimizer_d is not None:
            disc_extra = {
                "optimizer.pth": state.optimizer_d.state_dict(),
                "scheduler.pth": state.scheduler_d.state_dict(),
            }
            accel.unwrap(state.discriminator).save_to_folder(
                f"{save_path}/{tag}", disc_extra
            )

        # ── Semantic head checkpoint ──────────────────────────────────────
        # Saved to {save_path}/{tag}/semantic_head/ so that resume can
        # restore the fully-trained head state rather than re-initialising
        # from the pre-trained LLM weights.
        if state.semantic_head is not None:
            import json as _json
            sem_dir = Path(save_path) / tag / "semantic_head"
            sem_dir.mkdir(exist_ok=True, parents=True)
            raw_head = accel.unwrap(state.semantic_head)
            torch.save(raw_head.state_dict(), sem_dir / "weights.pth")
            # config.json lets infer_cat.py reconstruct the head without
            # requiring the user to pass --llm_name / --llm_audio_dim by hand.
            _json.dump(
                {"llm_name": raw_head.llm_name, "audio_dim": raw_head.audio_dim},
                open(sem_dir / "config.json", "w"),
                indent=2,
            )
            if state.optimizer_sem is not None:
                torch.save(
                    state.optimizer_sem.state_dict(),
                    sem_dir / "optimizer.pth",
                )
            if state.scheduler_sem is not None:
                torch.save(
                    state.scheduler_sem.state_dict(),
                    sem_dir / "scheduler.pth",
                )


@torch.no_grad()
def save_samples(state: State, val_idx: list, writer, accel):
    if state.val_data is None:
        return
    state.generator.eval()
    samples = [state.val_data[i] for i in val_idx if i < len(state.val_data)]
    if not samples:
        return
    batch = state.val_data.collate_fn(samples)
    audio = batch.audio.to(accel.device)
    gen_out = state.generator(audio, state.sample_rate)
    recons = AudioSignal(gen_out["audio"], state.sample_rate)

    if state.tracker.step == 0:
        for nb in range(recons.batch_size):
            AudioSignal(audio[nb:nb+1].cpu(), state.sample_rate).write_audio_to_tb(
                f"signal/sample_{nb}.wav", writer, 0
            )
    for nb in range(recons.batch_size):
        recons[nb].cpu().write_audio_to_tb(
            f"recons/sample_{nb}.wav", writer, state.tracker.step
        )


def validate(state: State, val_dataloader, accel) -> dict:
    for batch in val_dataloader:
        output = val_loop(batch, state, accel)
    if hasattr(state.optimizer_g, "consolidate_state_dict"):
        state.optimizer_g.consolidate_state_dict()
    return output


# ---------------------------------------------------------------------------
# Main train loop
# ---------------------------------------------------------------------------

@argbind.bind(without_prefix=True)
def train(
    args,
    accel: ml.Accelerator,
    seed: int = 0,
    save_path: str = "ckpt",
    generator_config: str = "",
    num_iters: int = 520000,
    save_iters: list = [50000, 100000, 200000, 300000, 500000],
    sample_freq: int = 10000,
    valid_freq: int = 1000,
    batch_size: int = 12,
    val_batch_size: int = 4,
    num_workers: int = 8,
    val_idx: list = [0, 1, 2, 3],
    training_stage: int = 1,
    # Checkpoint / resume options (previously in load())
    resume: bool = False,
    tag: str = "latest",
    load_weights: bool = False,
    resume_from: str = "",
    # LLM semantic head options (previously in load())
    llm_name: str = "Qwen/Qwen2.5-0.5B",
    llm_audio_dim: int = 768,
    use_semantic: bool = True,
    # If True, LLM backbone weights are frozen; only audio_proj is trained.
    # Paper default: False (full end-to-end joint optimisation).
    freeze_llm: bool = False,
    lambdas: dict = {
        "mel/loss":             15.0,
        "sem/loss":             20.0,
        "vq/commitment_loss":   0.25,
        "vq/codebook_loss":     1.0,
        "adv/gen_loss":         1.0,
        "adv/feat_loss":        2.0,
    },
):
    util.seed(seed)
    Path(save_path).mkdir(exist_ok=True, parents=True)
    writer = (
        SummaryWriter(log_dir=f"{save_path}/logs")
        if accel.local_rank == 0 else None
    )
    tracker = Tracker(
        writer=writer, log_file=f"{save_path}/log.txt", rank=accel.local_rank
    )

    state = load(
        args, accel, tracker, save_path,
        generator_config=generator_config,
        resume_from=resume_from,
        resume=resume, tag=tag, load_weights=load_weights,
        training_stage=training_stage,
        llm_name=llm_name, llm_audio_dim=llm_audio_dim,
        use_semantic=use_semantic, freeze_llm=freeze_llm,
    )

    def make_loader(dataset, bs, shuffle):
        if dataset is None:
            return None
        return DataLoader(
            dataset,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=dataset.collate_fn,
            pin_memory=True,
            drop_last=True,
        )

    train_loader = make_loader(state.train_data, batch_size, shuffle=True)
    val_loader   = make_loader(state.val_data,   val_batch_size, shuffle=False)

    if train_loader is None:
        raise RuntimeError(
            "Training manifest not configured. "
            "Set train/build_audio_text_dataset.manifest_path in your YAML config."
        )

    # ── Distributed validation dataloader ────────────────────────────────
    # Use DistributedSampler with drop_last=True so every rank processes the
    # SAME number of batches.  Without this, ranks with fewer samples finish
    # earlier and the all_reduce in val_loop hangs waiting for them.
    if state.val_data is not None and dist.is_available() and dist.is_initialized() and accel.world_size > 1:
        val_sampler = DistributedSampler(
            state.val_data,
            num_replicas=accel.world_size,
            rank=accel.local_rank,
            shuffle=False,
            drop_last=True,   # equal batches on every rank → no deadlock
        )
        val_dataloader = DataLoader(
            state.val_data,
            batch_size=val_batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            collate_fn=state.val_data.collate_fn,
            pin_memory=True,
        )
    else:
        val_dataloader = val_loader

    # Number of val steps per rank (used to size the progress bar)
    val_steps = len(val_dataloader) if val_dataloader is not None else 1

    # Wrap training utilities with Tracker decorators
    global train_loop, val_loop, validate, save_samples, checkpoint
    train_loop = tracker.log("train", "value", history=False)(
        tracker.track("train", num_iters, completed=state.tracker.step)(train_loop)
    )
    val_loop = tracker.track("val", val_steps)(val_loop)
    validate = tracker.log("val", "mean")(validate)
    save_samples = when(lambda: accel.local_rank == 0)(save_samples)
    checkpoint   = when(lambda: accel.local_rank == 0)(checkpoint)

    # For stage 1, only keep non-adversarial lambdas in the loss sum
    if training_stage == 1:
        stage_lambdas = {
            k: v for k, v in lambdas.items()
            if k not in ("adv/gen_loss", "adv/feat_loss")
        }
    else:
        stage_lambdas = lambdas

    # `batch_size` is PER-GPU.  audiotools prepare_dataloader divides by world_size
    # internally, so we multiply back up here so every GPU actually gets `batch_size`
    # samples (instead of `batch_size // world_size`).
    total_batch_size = batch_size * accel.world_size
    infinite_loader = get_infinite_loader(accel.prepare_dataloader(
        state.train_data,
        start_idx=state.tracker.step * total_batch_size,
        num_workers=num_workers,
        batch_size=total_batch_size,
        collate_fn=state.train_data.collate_fn,
    ) if hasattr(accel, "prepare_dataloader") else train_loader)

    with tracker.live:
        for tracker.step, batch in enumerate(infinite_loader, start=tracker.step):
            train_loop(state, batch, accel, stage_lambdas)
            last_iter = (tracker.step == num_iters - 1) if num_iters else False

            if tracker.step % sample_freq == 0 or last_iter:
                save_samples(state, val_idx, writer, accel)

            if tracker.step % valid_freq == 0 or last_iter:
                if val_dataloader is not None:
                    validate(state, val_dataloader, accel)
                checkpoint(state, save_iters, save_path, accel)
                tracker.done("val", f"Iteration {tracker.step}")
                # Sync all DDP ranks before resuming training
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()

            if last_iter:
                break


def main() -> None:
    """Run CAT training from CLI arguments."""
    # CLI compatibility: map legacy --load_path/--load-path to --resume_from
    # because argbind may not expose load_* names as expected.
    argv = sys.argv
    for i, tok in enumerate(argv):
        if tok == "--load_path" or tok == "--load-path":
            argv[i] = "--resume_from"

    args = argbind.parse_args()
    args["args.debug"] = int(os.getenv("LOCAL_RANK", 0)) == 0
    with argbind.scope(args):
        with Accelerator() as accel:
            if accel.local_rank != 0:
                sys.tracebacklimit = 0
            train(args, accel)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
