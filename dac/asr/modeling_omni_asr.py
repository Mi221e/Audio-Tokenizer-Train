"""AuT encoder + Qwen3 decoder-only ASR model."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer
    from transformers import WhisperFeatureExtractor
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoder,
    )

    HF_AVAILABLE = True
except ImportError:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None
    WhisperFeatureExtractor = None
    Qwen3OmniMoeAudioEncoder = None
    HF_AVAILABLE = False


class OmniQwenASRModel(nn.Module):
    """Uses a pretrained Omni/AuT encoder as speech prefix for Qwen3 ASR."""

    METADATA_FILENAME = "omni_asr_config.json"
    WEIGHTS_FILENAME = "pytorch_model.bin"
    TOKENIZER_DIRNAME = "text_tokenizer"
    FEATURE_EXTRACTOR_DIRNAME = "feature_extractor"

    def __init__(
        self,
        encoder_name_or_path: str,
        model_name_or_path: str,
        tokenizer=None,
        llm=None,
        feature_extractor=None,
        encoder=None,
        projector_dropout: float = 0.1,
        freeze_encoder: bool = False,
        trust_remote_code: bool = True,
        llm_torch_dtype=None,
        encoder_torch_dtype: str = "bfloat16",
    ):
        super().__init__()
        if not HF_AVAILABLE and (
            tokenizer is None
            or llm is None
            or feature_extractor is None
            or encoder is None
        ):
            raise ImportError(
                "transformers is required for OmniQwenASRModel unless all "
                "components are injected explicitly."
            )

        self.encoder_name_or_path = encoder_name_or_path
        self.model_name_or_path = model_name_or_path
        self.projector_dropout = projector_dropout
        self.freeze_encoder = freeze_encoder
        self.encoder_torch_dtype = encoder_torch_dtype

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if getattr(self.tokenizer, "padding_side", None) is not None:
            self.tokenizer.padding_side = "right"

        self.llm = llm or AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=llm_torch_dtype,
        )
        self.feature_extractor = feature_extractor or WhisperFeatureExtractor.from_pretrained(
            encoder_name_or_path
        )

        encoder_dtype_obj = None
        if encoder_torch_dtype == "bfloat16":
            encoder_dtype_obj = torch.bfloat16
        elif encoder_torch_dtype == "float16":
            encoder_dtype_obj = torch.float16
        elif encoder_torch_dtype == "float32":
            encoder_dtype_obj = torch.float32

        self.encoder = encoder or Qwen3OmniMoeAudioEncoder.from_pretrained(
            encoder_name_or_path,
            torch_dtype=encoder_dtype_obj,
        )
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        encoder_hidden_size = getattr(self.encoder.config, "output_dim", None) or getattr(
            self.encoder.config,
            "d_model",
            None,
        )
        llm_hidden_size = getattr(self.llm.config, "hidden_size", None) or getattr(
            self.llm.config,
            "n_embd",
            None,
        )
        if encoder_hidden_size is None:
            raise ValueError("Could not infer hidden size from Omni encoder config.")
        if llm_hidden_size is None:
            raise ValueError("Could not infer hidden size from LLM config.")

        self._validate_audio_frontend()
        self.projector = nn.Linear(encoder_hidden_size, llm_hidden_size)
        self.projector_layer_norm = nn.LayerNorm(llm_hidden_size)
        self.projector_dropout_layer = nn.Dropout(projector_dropout)

    def _validate_audio_frontend(self):
        """Validate that the local AuT frontend matches the released 16k/128-bin setup.

        The paper's 12.5 Hz sequence is the encoder output rate after 8x downsampling.
        The input to AuT remains 100 Hz, 128-bin filterbank/log-mel features.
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

    def _resolve_llm_dtype(self) -> torch.dtype | None:
        try:
            return next(self.llm.parameters()).dtype
        except StopIteration:
            return None

    def gradient_checkpointing_enable(self):
        if hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable()
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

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
        speech_attention_mask = torch.zeros(
            padded.shape[0],
            padded.shape[1],
            dtype=torch.long,
            device=device,
        )
        for idx, length in enumerate(input_lengths):
            speech_attention_mask[idx, :length] = 1

        projected = self.projector(padded)
        projected = self.projector_layer_norm(projected)
        projected = self.projector_dropout_layer(projected)
        llm_dtype = self._resolve_llm_dtype()
        if llm_dtype is not None:
            projected = projected.to(llm_dtype)
        return projected, speech_attention_mask

    def build_labels(
        self,
        speech_prefix_length: int,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        labels = torch.full(
            (text_input_ids.shape[0], speech_prefix_length + text_input_ids.shape[1]),
            -100,
            dtype=torch.long,
            device=text_input_ids.device,
        )
        text_labels = text_input_ids.masked_fill(~text_attention_mask.bool(), -100)
        labels[:, speech_prefix_length:] = text_labels
        return labels

    def forward(
        self,
        waveforms: list[torch.Tensor],
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        device = next(self.parameters()).device
        speech_embeds, speech_attention_mask = self.encode_waveforms(
            waveforms=waveforms,
            device=device,
        )
        text_input_ids = text_input_ids.to(device)
        if text_attention_mask is None:
            text_attention_mask = text_input_ids.ne(self.tokenizer.pad_token_id).long()
        else:
            text_attention_mask = text_attention_mask.to(device)

        text_embeds = self.get_input_embeddings()(text_input_ids)
        inputs_embeds = torch.cat([speech_embeds, text_embeds], dim=1)
        attention_mask = torch.cat([speech_attention_mask, text_attention_mask], dim=1)

        if labels is None:
            labels = self.build_labels(
                speech_prefix_length=speech_embeds.shape[1],
                text_input_ids=text_input_ids,
                text_attention_mask=text_attention_mask,
            )
        else:
            labels = labels.to(device)

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

    @staticmethod
    def strip_thinking_tags(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
        return re.sub(r"\s+", " ", text).strip()

    @torch.no_grad()
    def generate(
        self,
        waveforms: list[torch.Tensor],
        max_new_tokens: int = 200,
        num_beams: int = 1,
        **generate_kwargs,
    ) -> list[str]:
        device = next(self.parameters()).device
        speech_embeds, speech_attention_mask = self.encode_waveforms(
            waveforms=waveforms,
            device=device,
        )
        dummy_input_ids = torch.full(
            speech_attention_mask.shape,
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        original_use_cache = getattr(self.llm.config, "use_cache", None)
        if original_use_cache is not None:
            self.llm.config.use_cache = True
        try:
            generated = self.llm.generate(
                input_ids=dummy_input_ids,
                inputs_embeds=speech_embeds,
                attention_mask=speech_attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **generate_kwargs,
            )
        finally:
            if original_use_cache is not None:
                self.llm.config.use_cache = original_use_cache
        new_tokens = generated[:, dummy_input_ids.shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [self.strip_thinking_tags(text) for text in texts]

    def save_pretrained(self, save_directory: str):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_dir / self.WEIGHTS_FILENAME)
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(save_dir / self.TOKENIZER_DIRNAME)
        if hasattr(self.feature_extractor, "save_pretrained"):
            self.feature_extractor.save_pretrained(save_dir / self.FEATURE_EXTRACTOR_DIRNAME)
        metadata = {
            "encoder_name_or_path": self.encoder_name_or_path,
            "model_name_or_path": self.model_name_or_path,
            "projector_dropout": self.projector_dropout,
            "freeze_encoder": self.freeze_encoder,
            "encoder_torch_dtype": self.encoder_torch_dtype,
        }
        (save_dir / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        map_location: str | torch.device = "cpu",
        trust_remote_code: bool = True,
        llm_torch_dtype=None,
    ):
        load_dir = Path(model_path)
        metadata = json.loads((load_dir / cls.METADATA_FILENAME).read_text(encoding="utf-8"))
        tokenizer_dir = load_dir / cls.TOKENIZER_DIRNAME
        feature_extractor_dir = load_dir / cls.FEATURE_EXTRACTOR_DIRNAME
        tokenizer = None
        feature_extractor = None
        if tokenizer_dir.exists():
            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_dir),
                trust_remote_code=trust_remote_code,
            )
        if feature_extractor_dir.exists():
            feature_extractor = WhisperFeatureExtractor.from_pretrained(str(feature_extractor_dir))
        model = cls(
            encoder_name_or_path=metadata["encoder_name_or_path"],
            model_name_or_path=metadata["model_name_or_path"],
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            projector_dropout=metadata.get("projector_dropout", 0.1),
            freeze_encoder=bool(metadata.get("freeze_encoder", False)),
            trust_remote_code=trust_remote_code,
            llm_torch_dtype=llm_torch_dtype,
            encoder_torch_dtype=metadata.get("encoder_torch_dtype", "bfloat16"),
        )
        state_dict = torch.load(
            load_dir / cls.WEIGHTS_FILENAME,
            map_location=map_location,
            weights_only=False,
        )
        model.load_state_dict(state_dict)
        return model
