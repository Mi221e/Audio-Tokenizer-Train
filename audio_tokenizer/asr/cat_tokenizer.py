"""Helpers for converting audio into discrete CAT codes."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def get_model_device(model) -> torch.device:
    """Return the primary device of a PyTorch module."""
    if hasattr(model, "parameters"):
        try:
            return next(model.parameters()).device
        except (StopIteration, TypeError):
            pass
    return torch.device("cpu")


def load_cat_model(checkpoint_dir: str, device: str = "cpu"):
    """Load a CAT checkpoint saved via ``save_to_folder``."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from audio_tokenizer.models.cat import CAT

    ckpt_dir = Path(checkpoint_dir)
    load_root = ckpt_dir
    if ckpt_dir.name == "cat" and (ckpt_dir / "weights.pth").exists():
        load_root = ckpt_dir.parent
    elif not (ckpt_dir / "cat").exists() and (ckpt_dir / "weights.pth").exists():
        load_root = ckpt_dir.parent

    model, _ = CAT.load_from_folder(
        str(load_root),
        map_location="cuda" if device == "cuda" else "cpu",
        weights_only=False,
    )
    model = model.to(device).eval()
    return model


def load_audio_cpu(path: str, target_sr: int, pin_memory: bool = False) -> torch.Tensor:
    """Load audio as CPU tensor ``(1, 1, T)`` at the target sampling rate."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T)
    except Exception:
        import torchaudio

        waveform, sr = torchaudio.load(path)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        import torchaudio

        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    waveform = waveform.unsqueeze(0).contiguous()
    if pin_memory and torch.cuda.is_available():
        waveform = waveform.pin_memory()
    return waveform


def load_audio(path: str, target_sr: int, device: str, pin_memory: bool = False) -> torch.Tensor:
    """Load audio and move it to the requested device."""
    waveform = load_audio_cpu(path, target_sr, pin_memory=pin_memory)
    return waveform.to(device, non_blocking=pin_memory)


def encode_audio_to_codes(
    model,
    audio: torch.Tensor,
    chunk_duration: float = 30.0,
    n_quantizers: int | None = None,
) -> np.ndarray:
    """Encode waveform into CAT discrete codes with chunked inference."""
    device = get_model_device(model)
    n_q = n_quantizers or model.n_codebooks
    chunk_samples = int(chunk_duration * model.sample_rate)
    chunk_samples = max(chunk_samples, model.downsample_rate)
    chunk_samples = (
        math.ceil(chunk_samples / model.downsample_rate) * model.downsample_rate
    )

    total_samples = audio.shape[-1]
    all_codes = []
    with torch.inference_mode():
        for start in range(0, total_samples, chunk_samples):
            chunk = audio[:, :, start : start + chunk_samples]
            padded = model.preprocess(chunk, model.sample_rate)
            if padded.device != device:
                padded = padded.to(
                    device,
                    non_blocking=(padded.device.type == "cpu" and device.type == "cuda"),
                )
            _, codes, _, _, _ = model.encode(padded, n_quantizers=n_q)
            all_codes.append(codes[0].cpu())

    if not all_codes:
        return np.zeros((n_q, 0), dtype=np.uint16)
    codes = torch.cat(all_codes, dim=-1).numpy().astype(np.uint16, copy=False)
    return codes


def encode_audio_batch_to_codes(
    model,
    audios: list[torch.Tensor],
    chunk_duration: float = 30.0,
    n_quantizers: int | None = None,
) -> list[np.ndarray]:
    """Encode a batch of variable-length waveforms into CAT discrete codes.

    Each waveform must have shape ``(1, 1, T)`` and already be on the model
    device. Variable lengths are padded within each chunk window, then trimmed
    back to the exact token count per sample.
    """
    if not audios:
        return []

    device = get_model_device(model)
    n_q = n_quantizers or model.n_codebooks
    hop = model.downsample_rate
    chunk_samples = int(chunk_duration * model.sample_rate)
    chunk_samples = max(chunk_samples, hop)
    chunk_samples = math.ceil(chunk_samples / hop) * hop

    lengths = [audio.shape[-1] for audio in audios]
    max_total_samples = max(lengths)
    per_sample_codes: list[list[torch.Tensor]] = [[] for _ in audios]

    with torch.inference_mode():
        for start in range(0, max_total_samples, chunk_samples):
            batch_chunks = []
            token_lengths = []
            active_indices = []

            for sample_idx, audio in enumerate(audios):
                if start >= audio.shape[-1]:
                    continue

                chunk = audio[:, :, start : start + chunk_samples]
                valid_samples = chunk.shape[-1]
                valid_tokens = math.ceil(valid_samples / hop)
                padded_samples = valid_tokens * hop
                if chunk.shape[-1] < padded_samples:
                    chunk = F.pad(chunk, (0, padded_samples - chunk.shape[-1]))

                batch_chunks.append(chunk.squeeze(0))
                token_lengths.append(valid_tokens)
                active_indices.append(sample_idx)

            if not batch_chunks:
                continue

            max_chunk_len = max(chunk.shape[-1] for chunk in batch_chunks)
            padded_batch = []
            for chunk in batch_chunks:
                if chunk.shape[-1] < max_chunk_len:
                    chunk = F.pad(chunk, (0, max_chunk_len - chunk.shape[-1]))
                padded_batch.append(chunk)

            batch_audio = torch.stack(padded_batch, dim=0)
            if batch_audio.device != device:
                batch_audio = batch_audio.to(
                    device,
                    non_blocking=(batch_audio.device.type == "cpu" and device.type == "cuda"),
                )
            _, codes, _, _, _ = model.encode(batch_audio, n_quantizers=n_q)
            codes = codes.cpu()

            for local_idx, sample_idx in enumerate(active_indices):
                trimmed = codes[local_idx, :, : token_lengths[local_idx]]
                per_sample_codes[sample_idx].append(trimmed)

    output = []
    for chunks in per_sample_codes:
        if not chunks:
            output.append(np.zeros((n_q, 0), dtype=np.uint16))
            continue
        codes = torch.cat(chunks, dim=-1).numpy().astype(np.uint16, copy=False)
        output.append(codes)
    return output


def load_codes_file(path: str | Path) -> np.ndarray:
    """Load CAT codes from a raw ndarray or legacy dict-style ``.npy``."""
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype != object:
        codes = data
    else:
        maybe_dict = data[()]
        codes = maybe_dict["codes"] if isinstance(maybe_dict, dict) else data
    if codes.ndim != 2:
        raise ValueError(f"Expected 2D CAT codes array, got shape {codes.shape}.")
    return codes.astype(np.int64, copy=False)
