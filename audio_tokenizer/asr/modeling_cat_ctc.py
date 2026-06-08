"""Transformer-CTC baseline on pretokenized CAT discrete codes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ctc_tokenizer import CharacterCTCTokenizer


def sinusoidal_positions(
    length: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    embeddings = torch.zeros(length, dim, device=device, dtype=torch.float32)
    embeddings[:, 0::2] = torch.sin(position * div_term)
    embeddings[:, 1::2] = torch.cos(position * div_term)
    return embeddings.to(dtype)


class CATCTCModel(nn.Module):
    """A small Transformer encoder + CTC head over frozen CAT codes."""

    CONFIG_FILENAME = "cat_ctc_config.json"
    WEIGHTS_FILENAME = "pytorch_model.bin"
    TOKENIZER_DIRNAME = "ctc_tokenizer"

    def __init__(
        self,
        tokenizer: CharacterCTCTokenizer,
        num_codebooks: int = 32,
        codebook_size: int = 1024,
        model_dim: int = 512,
        num_encoder_layers: int = 6,
        num_attention_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        layerdrop: float = 0.0,
    ):
        super().__init__()
        if model_dim % num_attention_heads != 0:
            raise ValueError("model_dim must be divisible by num_attention_heads.")

        self.tokenizer = tokenizer
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.model_dim = model_dim
        self.num_encoder_layers = num_encoder_layers
        self.num_attention_heads = num_attention_heads
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.layerdrop = layerdrop

        self.codebook_embeddings = nn.ModuleList(
            [nn.Embedding(codebook_size, model_dim) for _ in range(num_codebooks)]
        )
        self.input_layer_norm = nn.LayerNorm(model_dim)
        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_attention_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(model_dim),
        )
        self.output_proj = nn.Linear(model_dim, len(tokenizer))
        self.ctc_loss = nn.CTCLoss(
            blank=tokenizer.blank_token_id,
            zero_infinity=True,
        )

    def embed_speech_codes(self, speech_codes: torch.Tensor) -> torch.Tensor:
        if speech_codes.ndim != 3:
            raise ValueError(
                f"speech_codes must have shape [B, N, T], got {speech_codes.shape}."
            )
        if speech_codes.shape[1] != self.num_codebooks:
            raise ValueError(
                f"Expected {self.num_codebooks} codebooks, got {speech_codes.shape[1]}."
            )
        embeds = []
        for codebook_idx, embedding in enumerate(self.codebook_embeddings):
            codes = speech_codes[:, codebook_idx, :]
            embeds.append(embedding(codes))
        stacked = torch.stack(embeds, dim=1)
        return stacked.sum(dim=1) / math.sqrt(self.num_codebooks)

    def encode(
        self,
        speech_codes: torch.Tensor,
        speech_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = speech_codes.device
        hidden_states = self.embed_speech_codes(speech_codes)
        position_embeds = sinusoidal_positions(
            length=hidden_states.shape[1],
            dim=hidden_states.shape[2],
            device=device,
            dtype=hidden_states.dtype,
        )
        hidden_states = hidden_states + position_embeds.unsqueeze(0)
        hidden_states = self.input_layer_norm(hidden_states)
        hidden_states = self.input_dropout(hidden_states)

        if speech_attention_mask is None:
            speech_attention_mask = torch.ones(
                speech_codes.shape[0],
                speech_codes.shape[2],
                dtype=torch.long,
                device=device,
            )
        else:
            speech_attention_mask = speech_attention_mask.to(device)

        encoded = self.encoder(
            hidden_states,
            src_key_padding_mask=~speech_attention_mask.bool(),
        )
        return encoded, speech_attention_mask

    def forward(
        self,
        speech_codes: torch.Tensor,
        speech_attention_mask: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
        input_lengths: torch.Tensor | None = None,
    ):
        encoded, speech_attention_mask = self.encode(
            speech_codes=speech_codes,
            speech_attention_mask=speech_attention_mask,
        )
        logits = self.output_proj(encoded)
        log_probs = F.log_softmax(logits, dim=-1)

        loss = None
        if target_ids is not None and target_lengths is not None:
            if input_lengths is None:
                input_lengths = speech_attention_mask.sum(dim=1)
            flat_targets = []
            for row, target_len in zip(target_ids, target_lengths):
                flat_targets.append(row[: int(target_len.item())])
            targets = (
                torch.cat(flat_targets, dim=0)
                if flat_targets
                else torch.empty(0, dtype=torch.long, device=logits.device)
            )
            loss = self.ctc_loss(
                log_probs.transpose(0, 1),
                targets,
                input_lengths.to(logits.device),
                target_lengths.to(logits.device),
            )

        return SimpleNamespace(
            loss=loss,
            logits=logits,
            log_probs=log_probs,
        )

    @torch.no_grad()
    def decode(
        self,
        speech_codes: torch.Tensor,
        speech_attention_mask: torch.Tensor | None = None,
    ) -> list[str]:
        encoded, speech_attention_mask = self.encode(
            speech_codes=speech_codes,
            speech_attention_mask=speech_attention_mask,
        )
        logits = self.output_proj(encoded)
        token_ids = logits.argmax(dim=-1)
        lengths = speech_attention_mask.sum(dim=1).tolist()
        predictions = []
        for row, length in zip(token_ids, lengths):
            predictions.append(self.tokenizer.decode_ctc(row[:length].tolist()))
        return predictions

    def save_pretrained(self, save_directory: str):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_dir / self.WEIGHTS_FILENAME)
        config = {
            "num_codebooks": self.num_codebooks,
            "codebook_size": self.codebook_size,
            "model_dim": self.model_dim,
            "num_encoder_layers": self.num_encoder_layers,
            "num_attention_heads": self.num_attention_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout,
            "layerdrop": self.layerdrop,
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
        model_dir = Path(model_path)
        config = json.loads((model_dir / cls.CONFIG_FILENAME).read_text(encoding="utf-8"))
        tokenizer = CharacterCTCTokenizer.from_pretrained(
            model_dir / cls.TOKENIZER_DIRNAME
        )
        model = cls(tokenizer=tokenizer, **config)
        state_dict = torch.load(
            model_dir / cls.WEIGHTS_FILENAME,
            map_location=map_location,
            weights_only=False,
        )
        model.load_state_dict(state_dict)
        return model
