from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import audio_tokenizer.asr.modeling_omni_ctc as omni_module
from audio_tokenizer.asr.ctc_tokenizer import CharacterCTCTokenizer
from audio_tokenizer.asr.modeling_omni_ctc import OmniEncoderCTCModel
from audio_tokenizer.asr.raw_audio_dataset import OmniCTCCollator
from audio_tokenizer.asr.raw_audio_dataset import RawAudioTextSample


class DummyFeatureExtractor:
    sampling_rate = 16000

    def __call__(self, waveform, sampling_rate, return_tensors, padding):
        assert sampling_rate == self.sampling_rate
        assert return_tensors == "pt"
        assert padding is False
        waveform = np.asarray(waveform, dtype=np.float32)
        num_frames = max(2, waveform.shape[-1] // 160)
        values = torch.linspace(0.0, 1.0, steps=80 * num_frames, dtype=torch.float32)
        scale = float(np.abs(waveform).mean()) + 1.0
        return {"input_features": (values * scale).view(1, 80, num_frames)}

    @classmethod
    def from_pretrained(cls, _path):
        return cls()


class DummyOmniEncoder(nn.Module):
    def __init__(self, hidden_size: int = 12):
        super().__init__()
        self.config = SimpleNamespace(output_dim=hidden_size)
        self.proj = nn.Linear(80, hidden_size, bias=False)

    def forward(self, input_features, feature_lens=None):
        del feature_lens
        hidden = self.proj(input_features.transpose(0, 1))
        return SimpleNamespace(last_hidden_state=hidden)

    @classmethod
    def from_pretrained(cls, _path, torch_dtype=None):
        model = cls()
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        return model


def test_omni_ctc_collator_pads_targets():
    tokenizer = CharacterCTCTokenizer.build_from_texts(["halo", "dunia"])
    collator = OmniCTCCollator(tokenizer=tokenizer, max_text_tokens=8)

    batch = collator(
        [
            RawAudioTextSample(
                waveform=torch.randn(3200),
                text="halo",
                num_samples=3200,
                source="a.wav",
            ),
            RawAudioTextSample(
                waveform=torch.randn(1600),
                text="du",
                num_samples=1600,
                source="b.wav",
            ),
        ]
    )

    assert len(batch["waveforms"]) == 2
    assert batch["num_samples"].tolist() == [3200, 1600]
    assert batch["target_lengths"].tolist() == [4, 2]
    assert batch["target_ids"].shape == (2, 4)
    assert batch["texts"] == ["halo", "du"]


def test_omni_ctc_model_forward_decode_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(omni_module, "HF_AVAILABLE", True)
    monkeypatch.setattr(omni_module, "WhisperFeatureExtractor", DummyFeatureExtractor)
    monkeypatch.setattr(omni_module, "Qwen3OmniMoeAudioEncoder", DummyOmniEncoder)

    tokenizer = CharacterCTCTokenizer.build_from_texts(["halo", "dunia"])
    collator = OmniCTCCollator(tokenizer=tokenizer, max_text_tokens=16)
    batch = collator(
        [
            RawAudioTextSample(
                waveform=torch.randn(3200),
                text="halo",
                num_samples=3200,
                source="a.wav",
            ),
            RawAudioTextSample(
                waveform=torch.randn(2400),
                text="dunia",
                num_samples=2400,
                source="b.wav",
            ),
        ]
    )

    model = OmniEncoderCTCModel(
        encoder_name_or_path="dummy-omni",
        tokenizer=tokenizer,
        proj_dim=8,
        dropout=0.0,
        torch_dtype="float32",
        feature_extractor=DummyFeatureExtractor(),
        encoder=DummyOmniEncoder(hidden_size=12),
    )

    outputs = model(
        waveforms=batch["waveforms"],
        target_ids=batch["target_ids"],
        target_lengths=batch["target_lengths"],
    )
    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert model.output_proj.weight.grad is not None

    predictions = model.decode(batch["waveforms"])
    assert len(predictions) == 2
    assert all(isinstance(prediction, str) for prediction in predictions)

    save_dir = tmp_path / "omni_ctc"
    model.save_pretrained(save_dir)
    reloaded = OmniEncoderCTCModel.from_pretrained(save_dir)
    reloaded_predictions = reloaded.decode(batch["waveforms"])
    assert reloaded_predictions == predictions


def test_omni_ctc_model_can_freeze_encoder():
    tokenizer = CharacterCTCTokenizer.build_from_texts(["a"])
    model = OmniEncoderCTCModel(
        encoder_name_or_path="dummy-omni",
        tokenizer=tokenizer,
        proj_dim=8,
        dropout=0.0,
        freeze_encoder=True,
        torch_dtype="float32",
        feature_extractor=DummyFeatureExtractor(),
        encoder=DummyOmniEncoder(hidden_size=12),
    )
    assert all(not param.requires_grad for param in model.encoder.parameters())
