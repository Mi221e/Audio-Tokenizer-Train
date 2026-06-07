"""ASR baseline built on top of Qwen3 Omni audio encoder + CTC."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ctc_tokenizer import CharacterCTCTokenizer

try:
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoder,
    )

    HF_AVAILABLE = True
except ImportError:  # pragma: no cover
    WhisperFeatureExtractor = None
    Qwen3OmniMoeAudioEncoder = None
    HF_AVAILABLE = False


class OmniEncoderCTCModel(nn.Module):
    """Raw-audio ASR model using Qwen3 Omni audio encoder as the frontend."""

    CONFIG_FILENAME = "omni_ctc_config.json"
    WEIGHTS_FILENAME = "pytorch_model.bin"
    TOKENIZER_DIRNAME = "ctc_tokenizer"

    def __init__(
        self,
        encoder_name_or_path: str,
        tokenizer: CharacterCTCTokenizer,
        proj_dim: int = 512,
        dropout: float = 0.1,
        freeze_encoder: bool = False,
        torch_dtype: str = "bfloat16",
        feature_extractor=None,
        encoder=None,
    ):
        super().__init__()
        if not HF_AVAILABLE and (feature_extractor is None or encoder is None):
            raise ImportError(
                "transformers is required for OmniEncoderCTCModel unless "
                "feature_extractor and encoder are injected explicitly."
            )

        self.encoder_name_or_path = encoder_name_or_path
        self.tokenizer = tokenizer
        self.proj_dim = proj_dim
        self.dropout = dropout
        self.freeze_encoder = freeze_encoder
        self.torch_dtype = torch_dtype

        torch_dtype_obj = None
        if torch_dtype == "bfloat16":
            torch_dtype_obj = torch.bfloat16
        elif torch_dtype == "float16":
            torch_dtype_obj = torch.float16
        elif torch_dtype == "float32":
            torch_dtype_obj = torch.float32

        self.feature_extractor = feature_extractor or WhisperFeatureExtractor.from_pretrained(
            encoder_name_or_path
        )
        self.encoder = encoder or Qwen3OmniMoeAudioEncoder.from_pretrained(
            encoder_name_or_path,
            torch_dtype=torch_dtype_obj,
        )
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        hidden_size = getattr(self.encoder.config, "output_dim", None) or getattr(
            self.encoder.config, "d_model", None
        )
        if hidden_size is None:
            raise ValueError("Could not infer hidden size from Omni audio encoder config.")

        self._validate_audio_frontend()
        self.proj = nn.Linear(hidden_size, proj_dim)
        self.layer_norm = nn.LayerNorm(proj_dim)
        self.output_dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(proj_dim, len(tokenizer))
        self.ctc_loss = nn.CTCLoss(
            blank=tokenizer.blank_token_id,
            zero_infinity=True,
        )

    def _validate_audio_frontend(self):
        """Validate that the local AuT frontend matches the released 16k/128-bin setup.

        The 12.5 Hz sequence is produced by the encoder after its internal 8x
        downsampling over 100 Hz, 128-bin filterbank/log-mel inputs.
        """
        sampling_rate = getattr(self.feature_extractor, "sampling_rate", None)
        feature_size = getattr(self.feature_extractor, "feature_size", None)
        hop_length = getattr(self.feature_extractor, "hop_length", None)
        num_mel_bins = getattr(self.encoder.config, "num_mel_bins", None)

        if sampling_rate is not None and int(sampling_rate) != 16000:
            raise ValueError(
                f"AuT frontend expects 16 kHz audio, but feature extractor uses {sampling_rate}."
            )
        if feature_size is not None and int(feature_size) != 128:
            raise ValueError(
                f"AuT frontend expects 128-dim FBank/log-mel features, got {feature_size}."
            )
        if num_mel_bins is not None and int(num_mel_bins) != 128:
            raise ValueError(
                f"AuT encoder expects 128 mel/filterbank bins, got {num_mel_bins}."
            )
        if hop_length is not None and int(hop_length) != 160:
            raise ValueError(
                f"AuT frontend expects 10 ms hop_length=160 at 16 kHz, got {hop_length}."
            )

    def _resolve_encoder_dtype(self) -> torch.dtype | None:
        try:
            return next(self.encoder.parameters()).dtype
        except StopIteration:
            return None

    def _encode_one(self, waveform: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, int]:
        if waveform.ndim != 1:
            raise ValueError(f"Expected 1D waveform, got shape {waveform.shape}.")

        inputs = self.feature_extractor(
            waveform.detach().cpu().numpy().astype(np.float32, copy=False),
            sampling_rate=self.feature_extractor.sampling_rate,
            return_tensors="pt",
            padding=False,
        )
        input_features = inputs["input_features"][0].to(device)
        encoder_dtype = self._resolve_encoder_dtype()
        if encoder_dtype is not None:
            input_features = input_features.to(encoder_dtype)
        feature_len = torch.tensor([input_features.shape[-1]], dtype=torch.long, device=device)

        outputs = self.encoder(
            input_features=input_features,
            feature_lens=feature_len,
        )
        hidden = outputs.last_hidden_state
        if hidden.ndim == 3:
            hidden = hidden.squeeze(0)
        return hidden, int(hidden.shape[0])

    def encode_waveforms(
        self,
        waveforms: list[torch.Tensor],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_list = []
        input_lengths = []
        encoder_ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with encoder_ctx:
            if device.type == "cuda":
                encoder_dtype = self._resolve_encoder_dtype()
                autocast_dtype = None
                if encoder_dtype in {torch.float16, torch.bfloat16}:
                    autocast_dtype = encoder_dtype
                with torch.autocast(
                    device_type="cuda",
                    dtype=autocast_dtype or torch.float16,
                    enabled=autocast_dtype is not None,
                ):
                    for waveform in waveforms:
                        hidden, length = self._encode_one(waveform.to(device), device=device)
                        hidden_list.append(hidden.float())
                        input_lengths.append(length)
            else:
                for waveform in waveforms:
                    hidden, length = self._encode_one(waveform.to(device), device=device)
                    hidden_list.append(hidden.float())
                    input_lengths.append(length)

        padded = nn.utils.rnn.pad_sequence(hidden_list, batch_first=True)
        return padded, torch.tensor(input_lengths, dtype=torch.long, device=device)

    def forward(
        self,
        waveforms: list[torch.Tensor],
        target_ids: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
    ):
        device = next(self.parameters()).device
        hidden_states, input_lengths = self.encode_waveforms(waveforms, device=device)
        hidden_states = self.proj(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.output_dropout(hidden_states)
        logits = self.output_proj(hidden_states)
        log_probs = F.log_softmax(logits, dim=-1)

        loss = None
        if target_ids is not None and target_lengths is not None:
            target_ids = target_ids.to(device)
            target_lengths = target_lengths.to(device)
            flat_targets = []
            for row, target_len in zip(target_ids, target_lengths):
                flat_targets.append(row[: int(target_len.item())])
            targets = (
                torch.cat(flat_targets, dim=0)
                if flat_targets
                else torch.empty(0, dtype=torch.long, device=device)
            )
            loss = self.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                input_lengths,
                target_lengths,
            )

        return SimpleNamespace(
            loss=loss,
            logits=logits,
            log_probs=log_probs,
            input_lengths=input_lengths,
        )

    @torch.no_grad()
    def decode(self, waveforms: list[torch.Tensor]) -> list[str]:
        device = next(self.parameters()).device
        hidden_states, input_lengths = self.encode_waveforms(waveforms, device=device)
        hidden_states = self.proj(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.output_dropout(hidden_states)
        logits = self.output_proj(hidden_states)
        token_ids = logits.argmax(dim=-1)
        predictions = []
        for row, length in zip(token_ids, input_lengths.tolist()):
            predictions.append(self.tokenizer.decode_ctc(row[:length].tolist()))
        return predictions

    def save_pretrained(self, save_directory: str):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_dir / self.WEIGHTS_FILENAME)
        config = {
            "encoder_name_or_path": self.encoder_name_or_path,
            "proj_dim": self.proj_dim,
            "dropout": self.dropout,
            "freeze_encoder": self.freeze_encoder,
            "torch_dtype": self.torch_dtype,
        }
        (save_dir / self.CONFIG_FILENAME).write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )
        self.tokenizer.save_pretrained(save_dir / self.TOKENIZER_DIRNAME)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        map_location: str | torch.device = "cpu",
    ):
        load_dir = Path(model_path)
        config = json.loads((load_dir / cls.CONFIG_FILENAME).read_text(encoding="utf-8"))
        tokenizer = CharacterCTCTokenizer.from_pretrained(load_dir / cls.TOKENIZER_DIRNAME)
        model = cls(tokenizer=tokenizer, **config)
        state_dict = torch.load(
            load_dir / cls.WEIGHTS_FILENAME,
            map_location=map_location,
            weights_only=False,
        )
        model.load_state_dict(state_dict)
        return model
