"""Discrete CAT-code conditioning for decoder-only ASR LLMs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn

try:
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer
    from transformers import LogitsProcessor
    from transformers import LogitsProcessorList

    HF_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    AutoModelForCausalLM = None
    AutoTokenizer = None
    LogitsProcessor = object
    LogitsProcessorList = list
    HF_AVAILABLE = False


class SuppressSpeechTokens(LogitsProcessor):
    """Blocks generation of the synthetic CAT speech token range."""

    def __init__(self, speech_token_start: int):
        self.speech_token_start = speech_token_start

    def __call__(self, input_ids, scores):
        scores[..., self.speech_token_start :] = torch.finfo(scores.dtype).min
        return scores


class CATASRModel(nn.Module):
    """Maps discrete CAT codes into a decoder-only LLM for ASR."""

    METADATA_FILENAME = "cat_asr_config.json"

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-1.7B",
        tokenizer=None,
        llm=None,
        num_codebooks: int = 32,
        codebook_size: int = 1024,
        trust_remote_code: bool = True,
        torch_dtype=None,
    ):
        super().__init__()
        if not HF_AVAILABLE:
            raise ImportError(
                "transformers>=4.51.0 is required for CAT-ASR. "
                "Install the project dependencies first."
            )

        self.model_name_or_path = model_name_or_path
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.num_speech_tokens = num_codebooks * codebook_size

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
            torch_dtype=torch_dtype,
        )

        self.text_vocab_size = len(self.tokenizer)
        self.total_vocab_size = self.text_vocab_size + self.num_speech_tokens
        self.llm.resize_token_embeddings(self.total_vocab_size)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        trust_remote_code: bool = True,
        torch_dtype=None,
    ):
        model_dir = Path(model_path)
        metadata = json.loads((model_dir / cls.METADATA_FILENAME).read_text())
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=trust_remote_code,
        )
        llm = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
        )
        return cls(
            model_name_or_path=str(model_dir),
            tokenizer=tokenizer,
            llm=llm,
            num_codebooks=metadata["num_codebooks"],
            codebook_size=metadata["codebook_size"],
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
        )

    def save_pretrained(self, save_directory: str):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.llm.save_pretrained(str(save_dir))
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(str(save_dir))
        metadata = {
            "model_name_or_path": self.model_name_or_path,
            "num_codebooks": self.num_codebooks,
            "codebook_size": self.codebook_size,
            "text_vocab_size": self.text_vocab_size,
            "total_vocab_size": self.total_vocab_size,
        }
        (save_dir / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    def gradient_checkpointing_enable(self):
        if hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable()

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def speech_token_ids_from_codes(self, speech_codes: torch.Tensor) -> torch.Tensor:
        if speech_codes.ndim != 3:
            raise ValueError(
                f"speech_codes must have shape [B, N, T], got {speech_codes.shape}."
            )
        if speech_codes.shape[1] != self.num_codebooks:
            raise ValueError(
                f"Expected {self.num_codebooks} codebooks, got {speech_codes.shape[1]}."
            )
        if torch.any(speech_codes < 0) or torch.any(speech_codes >= self.codebook_size):
            raise ValueError(
                f"speech_codes must be in [0, {self.codebook_size}), "
                "matching the CAT codebook size."
            )
        offsets = (
            torch.arange(
                self.num_codebooks,
                device=speech_codes.device,
                dtype=speech_codes.dtype,
            )
            * self.codebook_size
            + self.text_vocab_size
        )
        return speech_codes + offsets.view(1, self.num_codebooks, 1)

    def embed_speech_codes(self, speech_codes: torch.Tensor) -> torch.Tensor:
        speech_token_ids = self.speech_token_ids_from_codes(speech_codes)
        speech_embeds = self.get_input_embeddings()(speech_token_ids)
        return speech_embeds.sum(dim=1)

    def forward(
        self,
        speech_codes: torch.Tensor,
        text_input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        speech_embeds = self.embed_speech_codes(speech_codes)
        text_embeds = self.get_input_embeddings()(text_input_ids)
        inputs_embeds = torch.cat([speech_embeds, text_embeds], dim=1)
        inputs_embeds = inputs_embeds.to(next(self.llm.parameters()).dtype)

        if attention_mask is None:
            attention_mask = torch.ones(
                inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
            )

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

    @staticmethod
    def strip_thinking_tags(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL)
        return re.sub(r"\s+", " ", text).strip()

    def generate(
        self,
        speech_codes: torch.Tensor,
        speech_attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 200,
        num_beams: int = 1,
        **generate_kwargs,
    ) -> list[str]:
        device = next(self.parameters()).device
        speech_codes = speech_codes.to(device)
        speech_embeds = self.embed_speech_codes(speech_codes)
        speech_embeds = speech_embeds.to(next(self.llm.parameters()).dtype)

        if speech_attention_mask is None:
            speech_attention_mask = torch.ones(
                speech_embeds.shape[:2], dtype=torch.long, device=device
            )
        else:
            speech_attention_mask = speech_attention_mask.to(device)

        dummy_input_ids = torch.full(
            speech_attention_mask.shape,
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )

        logits_processor = LogitsProcessorList(
            [SuppressSpeechTokens(self.text_vocab_size)]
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
                logits_processor=logits_processor,
                **generate_kwargs,
            )
        finally:
            if original_use_cache is not None:
                self.llm.config.use_cache = original_use_cache
        new_tokens = generated[:, dummy_input_ids.shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [self.strip_thinking_tags(text) for text in texts]
