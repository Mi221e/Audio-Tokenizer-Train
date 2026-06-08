"""Utilities for official Hugging Face MOSS-Audio-Tokenizer checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def patch_transformers_pretrained_config_alias() -> None:
    """Patch a Transformers naming mismatch used by some official remote code.

    The local official MOSS-Audio-Tokenizer snapshot imports
    ``PreTrainedConfig``. Some Transformers releases expose the class as
    ``PretrainedConfig`` instead. This runtime alias keeps the model directory
    untouched while allowing ``trust_remote_code=True`` loading.
    """
    import transformers.configuration_utils as config_utils

    if not hasattr(config_utils, "PreTrainedConfig") and hasattr(
        config_utils, "PretrainedConfig"
    ):
        config_utils.PreTrainedConfig = config_utils.PretrainedConfig


def is_hf_moss_checkpoint(path: str | Path) -> bool:
    """Return whether a path looks like an official HF MOSS tokenizer checkout."""
    config_path = Path(path) / "config.json"
    if not config_path.exists():
        return False

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    auto_map = config.get("auto_map") or {}
    return (
        "configuration_moss_audio_tokenizer.MossAudioTokenizerConfig"
        in str(auto_map.get("AutoConfig", ""))
        and "modeling_moss_audio_tokenizer.MossAudioTokenizerModel"
        in str(auto_map.get("AutoModel", ""))
    )


def load_hf_moss_model(
    model_dir: str | Path,
    device: str = "cuda",
    dtype: torch.dtype | None = None,
):
    """Load the official Hugging Face MOSS-Audio-Tokenizer model."""
    from transformers import AutoModel

    patch_transformers_pretrained_config_alias()

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype

    selected_device = device
    if selected_device != "cpu" and not torch.cuda.is_available():
        selected_device = "cpu"

    model = AutoModel.from_pretrained(str(model_dir), **model_kwargs).eval()
    return model.to(selected_device)


def load_audio(
    path: str | Path,
    target_sample_rate: int,
    device: str,
    mono: bool = True,
) -> torch.Tensor:
    """Load audio as ``(batch=1, channels, samples)`` at target sample rate."""
    import torchaudio

    waveform, sample_rate = torchaudio.load(str(path))
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            sample_rate,
            target_sample_rate,
        )
    return waveform.unsqueeze(0).contiguous().to(device)


def save_audio(audio: torch.Tensor, path: str | Path, sample_rate: int) -> None:
    """Save decoded audio to a WAV file."""
    import torchaudio

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    waveform = audio.squeeze(0).detach().cpu().float()
    torchaudio.save(str(output_path), waveform, sample_rate=sample_rate)


def load_codes(path: str | Path) -> torch.Tensor:
    """Load MOSS audio codes from a raw array or a dict containing ``codes``."""
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype == object and data.shape == ():
        data = data.item()
    if isinstance(data, dict):
        data = data["codes"]
    return torch.from_numpy(np.asarray(data)).long()


def save_codes(codes: torch.Tensor, path: str | Path) -> None:
    """Save MOSS audio codes as a raw NumPy array."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, codes.detach().cpu().numpy())


def encode_audio(
    model,
    audio: torch.Tensor,
    num_quantizers: int | None = None,
    chunk_duration: float | None = 10.0,
) -> torch.Tensor:
    """Encode audio to official MOSS codes shaped ``(num_quantizers, batch, time)``."""
    with torch.inference_mode():
        encoded = model.encode(
            audio,
            return_dict=True,
            chunk_duration=chunk_duration,
            num_quantizers=num_quantizers,
        )
    return encoded.audio_codes


def decode_codes(
    model,
    codes: torch.Tensor,
    device: str,
    num_quantizers: int | None = None,
    chunk_duration: float | None = 10.0,
) -> torch.Tensor:
    """Decode official MOSS codes to audio shaped ``(batch, channels, samples)``."""
    codes = codes.to(device)
    with torch.inference_mode():
        decoded = model.decode(
            codes,
            return_dict=True,
            chunk_duration=chunk_duration,
            num_quantizers=num_quantizers,
        )
    return decoded.audio
