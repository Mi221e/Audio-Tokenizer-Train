"""Dataset and collator for CAT-ASR training on pretokenized speech codes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .cat_tokenizer import load_codes_file


@dataclass
class PretokenizedSample:
    speech_codes: torch.Tensor
    text: str
    num_frames: int
    source: str


class PretokenizedASRDataset(Dataset):
    """Reads ``codes_path<TAB>text<TAB>num_frames`` manifests."""

    def __init__(
        self,
        manifest_path: str,
        num_codebooks: int = 32,
        max_audio_frames: int | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.num_codebooks = num_codebooks
        self.max_audio_frames = max_audio_frames
        self.samples: list[dict] = []

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    raise ValueError(
                        "Each pretokenized manifest row must contain "
                        "`codes_path<TAB>text<TAB>num_frames`."
                    )
                codes_path = parts[0]
                text = parts[1]
                num_frames = int(parts[2]) if len(parts) >= 3 and parts[2] else None
                if self.max_audio_frames is not None and num_frames is not None:
                    if num_frames > self.max_audio_frames:
                        continue
                self.samples.append(
                    {"codes_path": codes_path, "text": text, "num_frames": num_frames}
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> PretokenizedSample:
        entry = self.samples[idx]
        codes = load_codes_file(entry["codes_path"])
        if codes.shape[0] != self.num_codebooks and codes.shape[1] == self.num_codebooks:
            codes = codes.T
        if codes.shape[0] != self.num_codebooks:
            raise ValueError(
                f"Expected {self.num_codebooks} codebooks, got shape {codes.shape} "
                f"from {entry['codes_path']}."
            )
        speech_codes = torch.from_numpy(codes).long()
        num_frames = entry["num_frames"] or speech_codes.shape[1]
        return PretokenizedSample(
            speech_codes=speech_codes,
            text=entry["text"],
            num_frames=num_frames,
            source=entry["codes_path"],
        )


class CatASRCollator:
    """Pads CAT code sequences and builds causal LM labels for ASR."""

    def __init__(
        self,
        tokenizer,
        max_text_tokens: int = 256,
        append_eos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens
        self.append_eos = append_eos
        if getattr(self.tokenizer, "padding_side", None) is not None:
            self.tokenizer.padding_side = "right"

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        self.pad_token_id = 0 if pad_id is None and eos_id is None else (
            eos_id if pad_id is None else pad_id
        )
        self.eos_token_id = (
            eos_id if eos_id is not None else self.pad_token_id
        )

    def _tokenize_text(self, text: str) -> list[int]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_text_tokens,
        )
        token_ids = encoded["input_ids"]
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        if self.append_eos:
            max_without_eos = max(self.max_text_tokens - 1, 0)
            token_ids = token_ids[:max_without_eos]
            token_ids = token_ids + [self.eos_token_id]
        return token_ids

    def __call__(self, samples: list[PretokenizedSample]) -> dict:
        batch_size = len(samples)
        num_codebooks = samples[0].speech_codes.shape[0]
        max_audio_frames = max(s.speech_codes.shape[1] for s in samples)

        speech_codes = torch.zeros(
            batch_size, num_codebooks, max_audio_frames, dtype=torch.long
        )
        speech_attention = torch.zeros(batch_size, max_audio_frames, dtype=torch.long)

        tokenized_text = [self._tokenize_text(s.text) for s in samples]
        max_text_len = max(len(ids) for ids in tokenized_text)
        text_input_ids = torch.full(
            (batch_size, max_text_len), self.pad_token_id, dtype=torch.long
        )
        text_attention = torch.zeros(batch_size, max_text_len, dtype=torch.long)

        labels = torch.full(
            (batch_size, max_audio_frames + max_text_len), -100, dtype=torch.long
        )

        for i, sample in enumerate(samples):
            frames = sample.speech_codes.shape[1]
            speech_codes[i, :, :frames] = sample.speech_codes
            speech_attention[i, :frames] = 1

            text_ids = torch.tensor(tokenized_text[i], dtype=torch.long)
            text_len = text_ids.shape[0]
            text_input_ids[i, :text_len] = text_ids
            text_attention[i, :text_len] = 1
            labels[i, max_audio_frames : max_audio_frames + text_len] = text_ids

        attention_mask = torch.cat([speech_attention, text_attention], dim=1)
        return {
            "speech_codes": speech_codes,
            "text_input_ids": text_input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "speech_attention_mask": speech_attention,
            "text_attention_mask": text_attention,
            "texts": [s.text for s in samples],
            "sources": [s.source for s in samples],
        }


class CatCTCCollator:
    """Pads CAT code sequences and prepares CTC targets."""

    def __init__(
        self,
        tokenizer,
        max_text_tokens: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

    def __call__(self, samples: list[PretokenizedSample]) -> dict:
        batch_size = len(samples)
        num_codebooks = samples[0].speech_codes.shape[0]
        max_audio_frames = max(s.speech_codes.shape[1] for s in samples)

        speech_codes = torch.zeros(
            batch_size, num_codebooks, max_audio_frames, dtype=torch.long
        )
        speech_attention = torch.zeros(batch_size, max_audio_frames, dtype=torch.long)
        input_lengths = torch.zeros(batch_size, dtype=torch.long)

        tokenized_text = [
            self.tokenizer.encode(s.text, max_length=self.max_text_tokens)
            for s in samples
        ]
        target_lengths = torch.tensor(
            [len(ids) for ids in tokenized_text],
            dtype=torch.long,
        )
        max_target_len = int(target_lengths.max().item()) if batch_size > 0 else 0
        target_ids = torch.full(
            (batch_size, max_target_len),
            fill_value=self.tokenizer.blank_token_id,
            dtype=torch.long,
        )

        for i, sample in enumerate(samples):
            frames = sample.speech_codes.shape[1]
            speech_codes[i, :, :frames] = sample.speech_codes
            speech_attention[i, :frames] = 1
            input_lengths[i] = frames

            text_ids = tokenized_text[i]
            if text_ids:
                target_ids[i, : len(text_ids)] = torch.tensor(text_ids, dtype=torch.long)

        return {
            "speech_codes": speech_codes,
            "speech_attention_mask": speech_attention,
            "input_lengths": input_lengths,
            "target_ids": target_ids,
            "target_lengths": target_lengths,
            "texts": [s.text for s in samples],
            "sources": [s.source for s in samples],
        }
