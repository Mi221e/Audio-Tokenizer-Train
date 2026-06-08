"""Raw-audio dataset and collator for Omni encoder ASR baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset


@dataclass
class RawAudioTextSample:
    waveform: torch.Tensor
    text: str
    num_samples: int
    source: str


class RawAudioTextDataset(Dataset):
    """Reads ``audio_path<TAB>text`` manifests for raw-audio ASR training."""

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        max_audio_seconds: float | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.sample_rate = sample_rate
        self.max_audio_seconds = max_audio_seconds
        self.samples: list[dict] = []

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    raise ValueError(
                        "Each raw-audio ASR manifest row must contain "
                        "`audio_path<TAB>text`."
                    )
                self.samples.append({"audio_path": parts[0], "text": parts[1]})

    def __len__(self) -> int:
        return len(self.samples)

    def _load_audio(self, path: str) -> torch.Tensor:
        try:
            import soundfile as sf

            data, sr = sf.read(path, dtype="float32", always_2d=True)
            waveform = torch.from_numpy(data.T)
        except Exception:
            import torchaudio

            waveform, sr = torchaudio.load(path)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            import torchaudio

            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        waveform = waveform.squeeze(0).contiguous()
        if self.max_audio_seconds is not None:
            max_samples = int(self.max_audio_seconds * self.sample_rate)
            waveform = waveform[:max_samples]
        return waveform

    def __getitem__(self, idx: int) -> RawAudioTextSample:
        entry = self.samples[idx]
        waveform = self._load_audio(entry["audio_path"])
        return RawAudioTextSample(
            waveform=waveform,
            text=entry["text"],
            num_samples=waveform.shape[-1],
            source=entry["audio_path"],
        )


class OmniCTCCollator:
    """Prepares raw waveforms and CTC targets for the Omni audio encoder."""

    def __init__(
        self,
        tokenizer,
        max_text_tokens: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

    def __call__(self, samples: list[RawAudioTextSample]) -> dict:
        waveforms = [sample.waveform for sample in samples]
        num_samples = torch.tensor(
            [sample.num_samples for sample in samples],
            dtype=torch.long,
        )

        tokenized_text = [
            self.tokenizer.encode(sample.text, max_length=self.max_text_tokens)
            for sample in samples
        ]
        target_lengths = torch.tensor(
            [len(ids) for ids in tokenized_text],
            dtype=torch.long,
        )
        max_target_len = int(target_lengths.max().item()) if samples else 0
        target_ids = torch.full(
            (len(samples), max_target_len),
            fill_value=self.tokenizer.blank_token_id,
            dtype=torch.long,
        )
        for idx, text_ids in enumerate(tokenized_text):
            if text_ids:
                target_ids[idx, : len(text_ids)] = torch.tensor(text_ids, dtype=torch.long)

        return {
            "waveforms": waveforms,
            "num_samples": num_samples,
            "target_ids": target_ids,
            "target_lengths": target_lengths,
            "texts": [sample.text for sample in samples],
            "sources": [sample.source for sample in samples],
        }


class OmniASRCollator:
    """Prepares raw waveforms and transcript tokens for decoder-only ASR."""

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
        self.eos_token_id = eos_id if eos_id is not None else self.pad_token_id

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

    def __call__(self, samples: list[RawAudioTextSample]) -> dict:
        waveforms = [sample.waveform for sample in samples]
        num_samples = torch.tensor(
            [sample.num_samples for sample in samples],
            dtype=torch.long,
        )

        tokenized_text = [self._tokenize_text(sample.text) for sample in samples]
        max_text_len = max(len(ids) for ids in tokenized_text) if samples else 0
        text_input_ids = torch.full(
            (len(samples), max_text_len),
            self.pad_token_id,
            dtype=torch.long,
        )
        text_attention_mask = torch.zeros(
            (len(samples), max_text_len),
            dtype=torch.long,
        )

        for idx, text_ids in enumerate(tokenized_text):
            if text_ids:
                text_tensor = torch.tensor(text_ids, dtype=torch.long)
                text_input_ids[idx, : len(text_ids)] = text_tensor
                text_attention_mask[idx, : len(text_ids)] = 1

        return {
            "waveforms": waveforms,
            "num_samples": num_samples,
            "text_input_ids": text_input_ids,
            "text_attention_mask": text_attention_mask,
            "texts": [sample.text for sample in samples],
            "sources": [sample.source for sample in samples],
        }
