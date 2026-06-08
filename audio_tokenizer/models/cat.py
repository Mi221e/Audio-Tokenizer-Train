"""
CAT: Causal Audio Tokenizer with Transformer.

Reproduces the MOSS-Audio-Tokenizer architecture (arXiv:2602.10934) on top of
the shared audio tokenizer training infrastructure.

Architecture overview:
  Encoder: 4 stages, each composed of PatchedPretransform + ProjectedTransformer
  Quantizer: 32-layer RVQ with rvq_dim=512 bottleneck, codebook_size=1024
  Decoder: mirror of encoder (strictly causal)

The CAT class saves and loads generator weights using the Hugging Face
MOSS-Audio-Tokenizer safetensors layout. CodecMixin keeps the lightweight
compress/decompress helpers available for local workflows.
"""

import copy
import json
import math
import shutil
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from audiotools.ml import BaseModel
from safetensors.torch import load_file, save_file

from audio_tokenizer.models.base import CodecMixin
from audio_tokenizer.nn.quantize import CATResidualVectorQuantize
from audio_tokenizer.nn.transformer import (
    build_encoder_stage,
    build_decoder_stage,
)


# ---------------------------------------------------------------------------
# Default architecture configuration (matches MOSS 1.6B)
# ---------------------------------------------------------------------------

DEFAULT_ENCODER_KWARGS = [
    # Stage 0: raw waveform -> 100 Hz
    {"module_type": "PatchedPretransform", "patch_size": 240},
    {"module_type": "Transformer", "input_dimension": 240, "output_dimension": 384,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    # Stage 1: 100 Hz -> 50 Hz
    {"module_type": "PatchedPretransform", "patch_size": 2},
    {"module_type": "Transformer", "input_dimension": 768, "output_dimension": 384,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    # Stage 2: 50 Hz -> 25 Hz
    {"module_type": "PatchedPretransform", "patch_size": 2},
    {"module_type": "Transformer", "input_dimension": 768, "output_dimension": 640,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    # Stage 3: 25 Hz -> 12.5 Hz
    {"module_type": "PatchedPretransform", "patch_size": 2},
    {"module_type": "Transformer", "input_dimension": 1280, "output_dimension": 768,
     "d_model": 1280, "num_heads": 20, "num_layers": 32, "dim_feedforward": 5120,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
]

DEFAULT_DECODER_KWARGS = [
    # Mirror of encoder Stage 3
    {"module_type": "Transformer", "input_dimension": 768, "output_dimension": 1280,
     "d_model": 1280, "num_heads": 20, "num_layers": 32, "dim_feedforward": 5120,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    {"module_type": "PatchedPretransform", "patch_size": 2},
    # Mirror of encoder Stage 2
    {"module_type": "Transformer", "input_dimension": 640, "output_dimension": 768,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    {"module_type": "PatchedPretransform", "patch_size": 2},
    # Mirror of encoder Stage 1
    {"module_type": "Transformer", "input_dimension": 384, "output_dimension": 768,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    {"module_type": "PatchedPretransform", "patch_size": 2},
    # Mirror of encoder Stage 0
    {"module_type": "Transformer", "input_dimension": 384, "output_dimension": 240,
     "d_model": 768, "num_heads": 12, "num_layers": 12, "dim_feedforward": 3072,
     "causal": True, "conv_layout": True, "gating": "none", "layer_scale": 0.01,
     "max_period": 10000, "norm": "layer_norm", "positional_embedding": "rope"},
    {"module_type": "PatchedPretransform", "patch_size": 240},
]

DEFAULT_QUANTIZER_KWARGS = {
    "input_dim": 768,
    "rvq_dim": 512,
    "output_dim": 768,
    "num_quantizers": 32,
    "codebook_size": 1024,
    "codebook_dim": 8,
    "quantizer_dropout": 1.0,
    "quantizer_type": "rlfq",
}


def normalize_quantizer_kwargs(quantizer_kwargs: dict) -> dict:
    """Accept official HF and legacy repo quantizer config spellings."""
    quantizer_kwargs = dict(quantizer_kwargs)
    if "num_quantizers" in quantizer_kwargs and "n_codebooks" not in quantizer_kwargs:
        quantizer_kwargs["n_codebooks"] = quantizer_kwargs["num_quantizers"]
    quantizer_kwargs.setdefault("quantizer_dropout", 1.0)
    quantizer_kwargs.setdefault("quantizer_type", "rlfq")
    return quantizer_kwargs


def load_cat_config(path: str | Path) -> dict:
    """Load a CAT config JSON file or a HF model directory containing config.json."""
    config_path = Path(path)
    if config_path.is_dir():
        config_path = config_path / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_hf_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a single-file or sharded HF safetensors checkpoint."""
    model_dir = Path(path)
    single_file = model_dir / "model.safetensors"
    index_file = model_dir / "model.safetensors.index.json"
    if single_file.exists():
        return load_file(single_file, device="cpu")
    if index_file.exists():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        state: dict[str, torch.Tensor] = {}
        for shard in sorted(set(index["weight_map"].values())):
            state.update(load_file(model_dir / shard, device="cpu"))
        return state
    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json found in {model_dir}"
    )


# ---------------------------------------------------------------------------
# CAT model
# ---------------------------------------------------------------------------

class CAT(BaseModel, CodecMixin):
    """Causal Audio Tokenizer (CAT / MOSS-Audio-Tokenizer).

    Args:
        sample_rate: Audio sample rate in Hz (default: 24000).
        downsample_rate: Total temporal downsampling factor (default: 1920).
            This determines the output token frame rate:
            frame_rate = sample_rate / downsample_rate = 12.5 Hz.
        causal_context_duration: Seconds of context for each Transformer's
            sliding-window attention (default: 10.0).
        encoder_kwargs: List of stage config dicts (module_type + params).
            Defaults to DEFAULT_ENCODER_KWARGS (1.6B full model).
        decoder_kwargs: List of stage config dicts for the decoder.
            Defaults to DEFAULT_DECODER_KWARGS.
        quantizer_kwargs: Dict of CATResidualVectorQuantize parameters.
            Defaults to DEFAULT_QUANTIZER_KWARGS.
    """

    def __init__(
        self,
        sample_rate: int = None,
        downsample_rate: int = None,
        causal_context_duration: float = None,
        encoder_kwargs: Optional[List[dict]] = None,
        decoder_kwargs: Optional[List[dict]] = None,
        quantizer_kwargs: Optional[dict] = None,
        sampling_rate: int = None,
        config_path: str = "",
    ):
        super().__init__()
        self.hf_code_source_dir: str | None = None

        if config_path:
            config_path_obj = Path(config_path)
            if config_path_obj.is_dir():
                self.hf_code_source_dir = str(config_path_obj)
            config = load_cat_config(config_path)
            sampling_rate = sampling_rate or config.get("sampling_rate")
            sample_rate = sample_rate or config.get("sample_rate")
            downsample_rate = downsample_rate or config.get("downsample_rate")
            causal_context_duration = (
                causal_context_duration
                if causal_context_duration is not None
                else config.get("causal_transformer_context_duration")
            )
            encoder_kwargs = encoder_kwargs or config.get("encoder_kwargs")
            decoder_kwargs = decoder_kwargs or config.get("decoder_kwargs")
            quantizer_kwargs = quantizer_kwargs or config.get("quantizer_kwargs")

        sample_rate = sample_rate or sampling_rate or 24000
        downsample_rate = downsample_rate or 1920
        if causal_context_duration is None:
            causal_context_duration = 10.0

        self.sample_rate = sample_rate
        self.sampling_rate = sample_rate
        self.downsample_rate = downsample_rate
        self.hop_length = downsample_rate  # alias used by CodecMixin

        enc_kw = copy.deepcopy(encoder_kwargs if encoder_kwargs is not None else DEFAULT_ENCODER_KWARGS)
        dec_kw = copy.deepcopy(decoder_kwargs if decoder_kwargs is not None else DEFAULT_DECODER_KWARGS)
        quant_kw = normalize_quantizer_kwargs(
            quantizer_kwargs if quantizer_kwargs is not None else DEFAULT_QUANTIZER_KWARGS
        )
        self.encoder_kwargs = copy.deepcopy(enc_kw)
        self.decoder_kwargs = copy.deepcopy(dec_kw)
        self.quantizer_kwargs = copy.deepcopy(quant_kw)
        self.causal_context_duration = causal_context_duration

        # Build encoder
        self.encoder = nn.ModuleList()
        current_frame_rate = float(sample_rate)
        for stage_cfg in enc_kw:
            stage = build_encoder_stage(stage_cfg, context=int(current_frame_rate * causal_context_duration))
            self.encoder.append(stage)
            current_frame_rate /= stage.downsample_ratio

        # Build quantizer
        self.quantizer = CATResidualVectorQuantize(**quant_kw)
        self.n_codebooks = self.quantizer.n_codebooks
        self.num_quantizers = self.n_codebooks
        self.codebook_size = self.quantizer.codebook_size
        self.quantizer_type = self.quantizer.quantizer_type

        # Build decoder  (context computed from the quantizer output frame rate)
        self.decoder = nn.ModuleList()
        current_frame_rate_dec = current_frame_rate  # = sample_rate / downsample_rate = 12.5
        for stage_cfg in dec_kw:
            stage = build_decoder_stage(stage_cfg, context=int(current_frame_rate_dec * causal_context_duration))
            self.decoder.append(stage)
            current_frame_rate_dec *= stage.downsample_ratio

        # Delay is 0 for a purely causal model (no lookahead)
        self.delay = 0

    @classmethod
    def from_hf_config(cls, config: dict) -> "CAT":
        """Build CAT from an official Hugging Face MOSS config dictionary."""
        return cls(
            sampling_rate=config.get("sampling_rate", config.get("sample_rate", 24000)),
            downsample_rate=config.get("downsample_rate", 1920),
            causal_context_duration=config.get(
                "causal_transformer_context_duration", 10.0
            ),
            encoder_kwargs=config.get("encoder_kwargs"),
            decoder_kwargs=config.get("decoder_kwargs"),
            quantizer_kwargs=config.get("quantizer_kwargs"),
        )

    @classmethod
    def from_config_file(cls, path: str | Path) -> "CAT":
        """Build CAT from a JSON config file or a HF model directory."""
        return cls(config_path=str(path))

    @classmethod
    def from_pretrained(cls, path: str | Path, strict: bool = True) -> "CAT":
        """Load CAT directly from a Hugging Face-style safetensors directory."""
        model = cls.from_config_file(path)
        state = load_hf_safetensors(path)
        model.load_state_dict(state, strict=strict)
        return model

    def to_hf_config(self) -> dict:
        """Return a config dictionary compatible with official MOSS HF checkpoints."""
        quantizer_kwargs = copy.deepcopy(self.quantizer_kwargs)
        quantizer_kwargs["num_quantizers"] = quantizer_kwargs.get(
            "num_quantizers", quantizer_kwargs.get("n_codebooks", self.n_codebooks)
        )
        quantizer_kwargs.pop("n_codebooks", None)
        return {
            "architectures": ["MossAudioTokenizerModel"],
            "auto_map": {
                "AutoConfig": "configuration_moss_audio_tokenizer.MossAudioTokenizerConfig",
                "AutoModel": "modeling_moss_audio_tokenizer.MossAudioTokenizerModel",
            },
            "causal_transformer_context_duration": self.causal_context_duration,
            "code_dim": quantizer_kwargs.get("output_dim", 768),
            "decoder_kwargs": copy.deepcopy(self.decoder_kwargs),
            "downsample_rate": self.downsample_rate,
            "dtype": "float32",
            "encoder_kwargs": copy.deepcopy(self.encoder_kwargs),
            "model_type": "moss-audio-tokenizer",
            "quantizer_kwargs": quantizer_kwargs,
            "quantizer_type": quantizer_kwargs.get("quantizer_type", "rlfq"),
            "sampling_rate": self.sample_rate,
        }

    def save_pretrained(
        self,
        save_directory: str | Path,
        code_source_dir: str | Path | None = None,
    ) -> None:
        """Save CAT as a Hugging Face-style MOSS checkpoint directory."""
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        (save_dir / "config.json").write_text(
            json.dumps(self.to_hf_config(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            save_dir / "model.safetensors",
        )

        source = Path(code_source_dir) if code_source_dir else (
            Path(self.hf_code_source_dir) if self.hf_code_source_dir else None
        )
        if source is not None:
            for filename in (
                "__init__.py",
                "configuration_moss_audio_tokenizer.py",
                "modeling_moss_audio_tokenizer.py",
            ):
                src = source / filename
                if src.exists():
                    shutil.copy2(src, save_dir / filename)

    # ------------------------------------------------------------------
    # CodecMixin hooks
    # ------------------------------------------------------------------

    def preprocess(self, audio_data: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Pad waveform to a multiple of downsample_rate."""
        if sample_rate is None:
            sample_rate = self.sample_rate
        assert sample_rate == self.sample_rate, (
            f"Expected sample_rate={self.sample_rate}, got {sample_rate}"
        )
        length = audio_data.shape[-1]
        pad = math.ceil(length / self.downsample_rate) * self.downsample_rate - length
        if pad > 0:
            audio_data = nn.functional.pad(audio_data, (0, pad))
        return audio_data

    # ------------------------------------------------------------------
    # Core forward methods
    # ------------------------------------------------------------------

    def _run_encoder(self, audio_data: torch.Tensor) -> torch.Tensor:
        """Pass waveform through the encoder stack.

        Args:
            audio_data: (B, 1, T) — T must be a multiple of downsample_rate.
        Returns:
            z: (B, latent_dim, T // downsample_rate)
        """
        x = audio_data
        for stage in self.encoder:
            x = stage(x)
        return x

    def _run_decoder(self, z: torch.Tensor) -> torch.Tensor:
        """Pass quantised representation through the decoder stack.

        Args:
            z: (B, latent_dim, T_tokens)
        Returns:
            audio: (B, 1, T_tokens * downsample_rate)
        """
        x = z
        for stage in self.decoder:
            x = stage(x)
        return x

    def encode(
        self,
        audio_data: torch.Tensor,
        n_quantizers: int = None,
    ) -> tuple:
        """Encode waveform to discrete codes.

        Returns:
            z:               (B, output_dim, T_tokens) quantised continuous repr
            codes:           (B, N, T_tokens) discrete indices
            latents:         (B, sum_cdim, T_tokens) unquantised projections
            commitment_loss: scalar tensor
            codebook_loss:   scalar tensor
        """
        z_enc = self._run_encoder(audio_data)
        z_q, codes, latents, commitment_loss, codebook_loss = self.quantizer(
            z_enc, n_quantizers
        )
        return z_q, codes, latents, commitment_loss, codebook_loss

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode quantised representation to waveform.

        Args:
            z: (B, output_dim, T_tokens)
        Returns:
            (B, 1, T)
        """
        return self._run_decoder(z)

    def forward(
        self,
        audio_data: torch.Tensor,
        sample_rate: int = None,
        n_quantizers: int = None,
    ) -> dict:
        """Full encode-quantise-decode forward pass.

        Args:
            audio_data:   (B, 1, T) raw waveform.
            sample_rate:  Must match self.sample_rate.
            n_quantizers: Override number of quantiser layers at inference.

        Returns:
            dict with keys:
              "audio"               – (B, 1, T) reconstructed waveform
              "z"                   – (B, D, T_tok) quantised continuous repr
              "codes"               – (B, N, T_tok) discrete indices
              "latents"             – (B, sum_cdim, T_tok)
              "encoder_hidden_states" – same as "z", exposed for semantic LLM head
              "vq/commitment_loss"  – scalar
              "vq/codebook_loss"    – scalar
        """
        length = audio_data.shape[-1]
        audio_data = self.preprocess(audio_data, sample_rate)

        z, codes, latents, commitment_loss, codebook_loss = self.encode(
            audio_data, n_quantizers
        )

        audio_out = self.decode(z)

        return {
            "audio": audio_out[..., :length],
            "z": z,
            "codes": codes,
            "latents": latents,
            "encoder_hidden_states": z,   # for semantic LLM head
            "vq/commitment_loss": commitment_loss,
            "vq/codebook_loss": codebook_loss,
        }


if __name__ == "__main__":
    # Quick shape-check with a tiny configuration
    model = CAT(
        sample_rate=24000,
        downsample_rate=1920,
        encoder_kwargs=[
            {"module_type": "PatchedPretransform", "patch_size": 240},
            {"module_type": "Transformer", "input_dimension": 240, "output_dimension": 64,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 128, "output_dimension": 64,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 128, "output_dimension": 64,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 128, "output_dimension": 64,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
        ],
        decoder_kwargs=[
            {"module_type": "Transformer", "input_dimension": 64, "output_dimension": 128,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 64, "output_dimension": 128,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 64, "output_dimension": 128,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 2},
            {"module_type": "Transformer", "input_dimension": 64, "output_dimension": 240,
             "d_model": 128, "num_heads": 4, "num_layers": 2, "dim_feedforward": 256},
            {"module_type": "PatchedPretransform", "patch_size": 240},
        ],
        quantizer_kwargs={
            "input_dim": 64, "rvq_dim": 32, "output_dim": 64,
            "n_codebooks": 4, "codebook_size": 64, "codebook_dim": 8,
            "quantizer_dropout": 1.0,
        },
    )
    x = torch.randn(2, 1, 24000)   # 1 second @ 24 kHz
    out = model(x)
    print("Input :", x.shape)
    print("Audio :", out["audio"].shape)
    print("Codes :", out["codes"].shape)
    print("Z     :", out["z"].shape)
    print("commit:", out["vq/commitment_loss"].item())
