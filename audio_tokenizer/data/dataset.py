"""
AudioTextDataset — data loading pipeline for CAT training.

Supports two sample formats in the manifest file (one sample per line):
  1. Audio-only:    /path/to/audio.wav
  2. Audio + text:  /path/to/audio.wav\ttranscription text

Samples without text are used for reconstruction/acoustic training.
Samples with text are additionally used for semantic LLM supervision.
A single batch can contain both types; the training loop inspects the
``has_text`` flag in the collated batch to gate the semantic loss.

Audio is loaded, resampled to 24 kHz and randomly cropped to a fixed
duration (``segment_samples``).  Short files are zero-padded on the right.
Text is tokenised on-the-fly using the LLM tokenizer passed at construction.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    import torchaudio
    # Newer torchaudio versions require torchcodec; test availability now.
    try:
        _test_buf = None
        import io as _io, numpy as _np
        _dummy = _np.zeros(24000, dtype=_np.float32)
        import soundfile as _sf
        with _io.BytesIO() as _buf:
            _sf.write(_buf, _dummy, 24000, format='WAV')
            _buf.seek(0)
            torchaudio.load(_buf)
        TORCHAUDIO_AVAILABLE = True
    except Exception:
        TORCHAUDIO_AVAILABLE = False
except ImportError:
    TORCHAUDIO_AVAILABLE = False

try:
    import soundfile as _soundfile_check
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class AudioTextSample:
    """Single training sample (before batching)."""
    audio: torch.Tensor        # (1, T) float32 at 24 kHz
    text: Optional[str]        # raw transcription / caption, or None
    task: str                  # "asr" | "multi_speaker_asr" | "captioning"
    source: str                # original audio file path


# ---------------------------------------------------------------------------
# Collated batch type
# ---------------------------------------------------------------------------

@dataclass
class AudioTextBatch:
    """Collated batch ready for the training loop."""
    audio: torch.Tensor               # (B, 1, T) float32
    text_token_ids: Optional[torch.Tensor]  # (B_text, L) long  or None
    text_indices: Optional[torch.Tensor]    # (B_text,) indices into batch dim
    tasks: list[str]                  # length B_text
    has_text: bool                    # True if any sample in batch has text


def collate_audio_text(
    samples: list[AudioTextSample],
    tokenizer=None,
    max_text_length: int = 256,
) -> AudioTextBatch:
    """Collate a list of AudioTextSamples into a batch.

    Args:
        samples: List of AudioTextSample objects.
        tokenizer: HuggingFace tokenizer for the semantic LLM.  If None, text
            features are skipped (useful for stage-1 audio-only pretraining).
        max_text_length: Maximum number of text tokens to keep per sample.

    Returns:
        AudioTextBatch with padded audio tensor and optional text token IDs.
    """
    # ── Audio ────────────────────────────────────────────────────────────────
    audio_list = [s.audio for s in samples]
    max_len = max(a.shape[-1] for a in audio_list)
    padded = []
    for a in audio_list:
        pad = max_len - a.shape[-1]
        padded.append(F.pad(a, (0, pad)) if pad > 0 else a)
    audio_batch = torch.stack(padded, dim=0)  # (B, 1, T)

    # ── Text ─────────────────────────────────────────────────────────────────
    text_indices = []
    text_token_ids_list = []
    tasks = []

    for i, s in enumerate(samples):
        if s.text is not None and tokenizer is not None:
            text_indices.append(i)
            tasks.append(s.task)
            enc = tokenizer(
                s.text,
                max_length=max_text_length,
                truncation=True,
                return_tensors="pt",
            )
            text_token_ids_list.append(enc["input_ids"].squeeze(0))  # (L,)

    has_text = len(text_indices) > 0

    if has_text and tokenizer is not None:
        # Pad to same length within this batch
        max_tlen = max(t.shape[0] for t in text_token_ids_list)
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else 0
        )
        padded_text = []
        for t in text_token_ids_list:
            pad = max_tlen - t.shape[0]
            padded_text.append(F.pad(t, (0, pad), value=pad_id))
        text_token_ids = torch.stack(padded_text, dim=0)        # (B_text, L)
        text_indices_t = torch.tensor(text_indices, dtype=torch.long)
    else:
        text_token_ids = None
        text_indices_t = None
        tasks = []

    return AudioTextBatch(
        audio=audio_batch,
        text_token_ids=text_token_ids,
        text_indices=text_indices_t,
        tasks=tasks,
        has_text=has_text,
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AudioTextDataset(Dataset):
    """Dataset for CAT training that supports audio-only and audio+text samples.

    Manifest format (one sample per line, UTF-8):
        /path/to/audio.flac
        /path/to/audio.wav<TAB>transcription text
        /path/to/audio.wav<TAB>caption text<TAB>captioning

    The optional third column sets the task type (default: "asr").

    Args:
        manifest_path: Path to the manifest file.
        sample_rate: Target sample rate in Hz (default: 24000).
        segment_duration: Audio segment length in seconds.  A random crop is
            taken from each file.  Files shorter than this are zero-padded.
        tokenizer: HuggingFace tokenizer for text samples.  Pass None to
            disable text loading (audio-only pretraining stage).
        max_text_length: Maximum token count for text sequences.
        random_crop: If True (default) crop randomly; otherwise crop from the
            beginning (useful for validation).
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 24000,
        segment_duration: float = 3.0,
        tokenizer=None,
        max_text_length: int = 256,
        random_crop: bool = True,
    ):
        if not TORCHAUDIO_AVAILABLE and not SOUNDFILE_AVAILABLE:
            raise ImportError(
                "Either torchaudio (with torchcodec) or soundfile is required. "
                "Install soundfile: pip install soundfile"
            )

        self.sample_rate = sample_rate
        self.segment_samples = int(segment_duration * sample_rate)
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.random_crop = random_crop

        self.samples: list[dict] = []
        manifest_path = Path(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                entry: dict = {"path": parts[0], "text": None, "task": "asr"}
                if len(parts) >= 2:
                    entry["text"] = parts[1]
                if len(parts) >= 3:
                    entry["task"] = parts[2]
                self.samples.append(entry)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AudioTextSample:
        entry = self.samples[idx]
        audio = self._load_audio(entry["path"])
        return AudioTextSample(
            audio=audio,
            text=entry["text"],
            task=entry["task"],
            source=entry["path"],
        )

    def _load_audio(self, path: str) -> torch.Tensor:
        """Load, resample, mono-mix, and crop an audio file.

        Uses soundfile as the primary backend (avoids torchcodec dependency),
        falling back to torchaudio when soundfile is unavailable.

        Returns:
            (1, segment_samples) float32 tensor.
        """
        if SOUNDFILE_AVAILABLE:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            # soundfile returns (T, C); convert to (C, T)
            waveform = torch.from_numpy(data.T)
        else:
            waveform, sr = torchaudio.load(path)      # (C, T)

        # Resample if needed
        if sr != self.sample_rate:
            if TORCHAUDIO_AVAILABLE:
                waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
            else:
                # Simple linear interpolation fallback via torch
                import torch.nn.functional as _nnf
                scale = self.sample_rate / sr
                waveform = _nnf.interpolate(
                    waveform.unsqueeze(0), scale_factor=scale, mode="linear",
                    align_corners=False
                ).squeeze(0)

        # Mix to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        T = waveform.shape[-1]
        seg = self.segment_samples

        if T >= seg:
            # Random or fixed crop
            if self.random_crop:
                start = random.randint(0, T - seg)
            else:
                start = 0
            waveform = waveform[:, start : start + seg]
        else:
            # Zero-pad short files
            waveform = F.pad(waveform, (0, seg - T))

        return waveform.float()

    def collate_fn(self, samples: list[AudioTextSample]) -> AudioTextBatch:
        """Collate method suitable for use as DataLoader's ``collate_fn``."""
        return collate_audio_text(
            samples,
            tokenizer=self.tokenizer,
            max_text_length=self.max_text_length,
        )
