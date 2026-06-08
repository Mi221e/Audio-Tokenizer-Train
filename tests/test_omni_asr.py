from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

import audio_tokenizer.asr.modeling_omni_asr as omni_asr_module
from audio_tokenizer.asr.modeling_omni_asr import OmniQwenASRModel
from audio_tokenizer.asr.raw_audio_dataset import OmniASRCollator
from audio_tokenizer.asr.raw_audio_dataset import RawAudioTextSample


class DummyTokenizer:
    VOCAB_FILENAME = "dummy_vocab.txt"

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"
        self._vocab = {" ": 2}
        next_id = 3
        for ch in "abcdefghijklmnopqrstuvwxyz":
            self._vocab[ch] = next_id
            next_id += 1

    def __len__(self):
        return 64

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        del add_special_tokens
        ids = [self._vocab.get(ch.lower(), 2) for ch in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens=True):
        reverse_vocab = {v: k for k, v in self._vocab.items()}
        chars = []
        for token_id in token_ids:
            token_id = int(token_id)
            if skip_special_tokens and token_id in {self.pad_token_id, self.eos_token_id}:
                continue
            chars.append(reverse_vocab.get(token_id, "?"))
        return "".join(chars).strip()

    def batch_decode(self, batch_token_ids, skip_special_tokens=True):
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batch_token_ids]

    def save_pretrained(self, save_directory):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / self.VOCAB_FILENAME).write_text("dummy\n", encoding="utf-8")

    @classmethod
    def from_pretrained(cls, _path, trust_remote_code=True):
        del trust_remote_code
        return cls()


class DummyFeatureExtractor:
    sampling_rate = 16000

    def __call__(self, waveform, sampling_rate, return_tensors, padding):
        del return_tensors, padding
        assert sampling_rate == self.sampling_rate
        num_frames = max(2, len(waveform) // 160)
        values = torch.linspace(0.0, 1.0, steps=80 * num_frames, dtype=torch.float32)
        return {"input_features": values.view(1, 80, num_frames)}

    def save_pretrained(self, save_directory):
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")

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


class DummyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, use_cache=False)
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embeddings

    def gradient_checkpointing_enable(self):
        return None

    def forward(self, inputs_embeds, attention_mask=None, labels=None):
        del attention_mask
        logits = self.lm_head(inputs_embeds)
        loss = None
        if labels is not None:
            active = labels.ne(-100)
            if active.any():
                loss = F.cross_entropy(logits[active], labels[active])
            else:
                loss = logits.sum() * 0.0
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(
        self,
        input_ids,
        inputs_embeds,
        attention_mask=None,
        max_new_tokens=1,
        num_beams=1,
        do_sample=False,
        use_cache=True,
        pad_token_id=0,
        eos_token_id=1,
        **kwargs,
    ):
        del attention_mask, num_beams, do_sample, use_cache, pad_token_id, kwargs
        logits = self.lm_head(inputs_embeds[:, -1:, :])
        next_token = logits.argmax(dim=-1)
        generated = [next_token]
        for _ in range(max_new_tokens - 1):
            if (generated[-1] == eos_token_id).all():
                break
            generated.append(generated[-1])
        new_tokens = torch.cat(generated, dim=1)
        return torch.cat([input_ids, new_tokens], dim=1)

    @classmethod
    def from_pretrained(cls, _path, trust_remote_code=True, torch_dtype=None):
        del trust_remote_code
        model = cls()
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        return model


def test_omni_asr_collator_builds_text_inputs():
    collator = OmniASRCollator(tokenizer=DummyTokenizer(), max_text_tokens=4)
    batch = collator(
        [
            RawAudioTextSample(torch.randn(3200), "ab", 3200, "a.wav"),
            RawAudioTextSample(torch.randn(1600), "c", 1600, "b.wav"),
        ]
    )
    assert len(batch["waveforms"]) == 2
    assert batch["text_input_ids"].shape == (2, 3)
    assert batch["text_attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_omni_qwen_asr_forward_generate_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(omni_asr_module, "HF_AVAILABLE", True)
    monkeypatch.setattr(omni_asr_module, "AutoTokenizer", DummyTokenizer)
    monkeypatch.setattr(omni_asr_module, "AutoModelForCausalLM", DummyLM)
    monkeypatch.setattr(omni_asr_module, "WhisperFeatureExtractor", DummyFeatureExtractor)
    monkeypatch.setattr(omni_asr_module, "Qwen3OmniMoeAudioEncoder", DummyOmniEncoder)

    model = OmniQwenASRModel(
        encoder_name_or_path="dummy-encoder",
        model_name_or_path="dummy-llm",
        tokenizer=DummyTokenizer(),
        llm=DummyLM(),
        feature_extractor=DummyFeatureExtractor(),
        encoder=DummyOmniEncoder(),
        projector_dropout=0.0,
        encoder_torch_dtype="float32",
    )
    collator = OmniASRCollator(tokenizer=model.tokenizer, max_text_tokens=8)
    batch = collator(
        [
            RawAudioTextSample(torch.randn(3200), "abc", 3200, "a.wav"),
            RawAudioTextSample(torch.randn(2400), "de", 2400, "b.wav"),
        ]
    )

    outputs = model(
        waveforms=batch["waveforms"],
        text_input_ids=batch["text_input_ids"],
        text_attention_mask=batch["text_attention_mask"],
    )
    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert model.projector.weight.grad is not None

    predictions = model.generate(batch["waveforms"], max_new_tokens=2, num_beams=1)
    assert len(predictions) == 2
    assert all(isinstance(prediction, str) for prediction in predictions)

    save_dir = tmp_path / "omni_asr"
    model.save_pretrained(save_dir)
    reloaded = OmniQwenASRModel.from_pretrained(save_dir, map_location="cpu")
    reloaded_predictions = reloaded.generate(batch["waveforms"], max_new_tokens=2, num_beams=1)
    assert reloaded_predictions == predictions


def test_omni_qwen_asr_build_labels():
    model = OmniQwenASRModel(
        encoder_name_or_path="dummy-encoder",
        model_name_or_path="dummy-llm",
        tokenizer=DummyTokenizer(),
        llm=DummyLM(),
        feature_extractor=DummyFeatureExtractor(),
        encoder=DummyOmniEncoder(),
        projector_dropout=0.0,
        encoder_torch_dtype="float32",
    )
    text_input_ids = torch.tensor([[3, 4, 1], [5, 1, 0]], dtype=torch.long)
    text_attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long)
    labels = model.build_labels(
        speech_prefix_length=5,
        text_input_ids=text_input_ids,
        text_attention_mask=text_attention_mask,
    )
    assert labels.shape == (2, 8)
    assert torch.all(labels[:, :5] == -100)
    assert labels[0, 5:].tolist() == [3, 4, 1]
    assert labels[1, 5:].tolist() == [5, 1, -100]
