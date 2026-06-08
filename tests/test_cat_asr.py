import numpy as np
import pytest
import torch

from audio_tokenizer.asr.dataset import CatASRCollator
from audio_tokenizer.asr.dataset import PretokenizedASRDataset
from audio_tokenizer.asr.dataset import PretokenizedSample
from audio_tokenizer.asr.cat_tokenizer import encode_audio_batch_to_codes
from scripts.pretokenize_cat_asr import merge_shards
from scripts.pretokenize_cat_asr import shard_manifest_path
from scripts.train_cat_asr import metric_fn
from scripts.train_cat_asr import normalize_eval_text


class DummyTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "right"
        self._vocab = {" ": 2}
        next_id = 3
        for ch in "abcdefghijklmnopqrstuvwxyz":
            self._vocab[ch] = next_id
            next_id += 1

    def __len__(self):
        return 64

    def __call__(
        self,
        text,
        add_special_tokens=False,
        truncation=False,
        max_length=None,
    ):
        ids = [self._vocab.get(ch.lower(), 2) for ch in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens=True):
        reverse_vocab = {v: k for k, v in self._vocab.items()}
        chars = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in {self.pad_token_id, self.eos_token_id}:
                continue
            chars.append(reverse_vocab.get(int(token_id), "?"))
        return "".join(chars).strip()

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in token_ids]


def test_pretokenized_dataset_filters_long_samples(tmp_path):
    short_codes = np.zeros((32, 8), dtype=np.uint16)
    long_codes = np.zeros((32, 20), dtype=np.uint16)
    short_path = tmp_path / "short.npy"
    long_path = tmp_path / "long.npy"
    np.save(short_path, short_codes)
    np.save(long_path, long_codes)

    manifest_path = tmp_path / "manifest.tsv"
    manifest_path.write_text(
        f"{short_path}\thello\t8\n{long_path}\tworld\t20\n",
        encoding="utf-8",
    )

    dataset = PretokenizedASRDataset(
        manifest_path=str(manifest_path),
        max_audio_frames=10,
    )

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample.speech_codes.shape == (32, 8)
    assert sample.text == "hello"


def test_cat_asr_collator_builds_masks_and_labels():
    tokenizer = DummyTokenizer()
    collator = CatASRCollator(tokenizer=tokenizer, max_text_tokens=4)

    batch = collator(
        [
            PretokenizedSample(
                speech_codes=torch.tensor([[1, 2, 3], [4, 5, 6]]),
                text="ab",
                num_frames=3,
                source="a.npy",
            ),
            PretokenizedSample(
                speech_codes=torch.tensor([[7, 8], [9, 10]]),
                text="c",
                num_frames=2,
                source="b.npy",
            ),
        ]
    )

    assert batch["speech_codes"].shape == (2, 2, 3)
    assert batch["text_input_ids"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 6)
    assert torch.equal(batch["attention_mask"][0], torch.tensor([1, 1, 1, 1, 1, 1]))
    assert torch.equal(batch["attention_mask"][1], torch.tensor([1, 1, 0, 1, 1, 0]))
    assert torch.all(batch["labels"][:, :3] == -100)
    assert batch["labels"][0, 3:].tolist()[-1] == tokenizer.eos_token_id
    assert batch["labels"][1, 5].item() == -100


def test_indonesian_metric_normalization_and_scoring():
    assert normalize_eval_text("Halo... halo, Dunia!!") == "halo-halo dunia"
    assert normalize_eval_text("Apa… kabar?") == "apa kabar"

    wer_score = metric_fn(
        "wer",
        references=["halo halo dunia"],
        predictions=["Halo... halo, Dunia!!"],
    )
    cer_score = metric_fn(
        "cer",
        references=["Apa kabar"],
        predictions=["Apa… kabar"],
    )

    assert wer_score == pytest.approx(0.0)
    assert cer_score == pytest.approx(0.0)


def test_pretokenize_manifest_shard_merge(tmp_path):
    output_manifest = tmp_path / "train.tsv"
    shard_manifest_path(output_manifest, 0).write_text(
        "a.npy\ttext a\t10\n",
        encoding="utf-8",
    )
    shard_manifest_path(output_manifest, 1).write_text(
        "b.npy\ttext b\t12\n",
        encoding="utf-8",
    )

    merge_shards(output_manifest, world_size=2)

    assert output_manifest.read_text(encoding="utf-8") == (
        "a.npy\ttext a\t10\nb.npy\ttext b\t12\n"
    )


def test_encode_audio_batch_to_codes_trims_per_sample_lengths():
    class DummyModel:
        sample_rate = 4
        downsample_rate = 2
        n_codebooks = 2

        def encode(self, batch_audio, n_quantizers=None):
            batch_size = batch_audio.shape[0]
            time_steps = batch_audio.shape[-1] // self.downsample_rate
            codes = torch.arange(
                batch_size * self.n_codebooks * time_steps,
                dtype=torch.long,
            ).reshape(batch_size, self.n_codebooks, time_steps)
            return None, codes, None, None, None

    model = DummyModel()
    audios = [
        torch.ones(1, 1, 5),
        torch.ones(1, 1, 3),
    ]

    codes = encode_audio_batch_to_codes(
        model,
        audios,
        chunk_duration=2.0,
    )

    assert len(codes) == 2
    assert codes[0].shape == (2, 3)
    assert codes[1].shape == (2, 2)


try:
    import transformers
except ImportError:  # pragma: no cover - optional dependency
    transformers = None

if transformers is not None:
    from audio_tokenizer.asr.modeling_cat_asr import CATASRModel


def build_tiny_model():
    llm = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=64,
            n_positions=32,
            n_ctx=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
        )
    )
    tokenizer = DummyTokenizer()
    return CATASRModel(
        model_name_or_path="dummy",
        tokenizer=tokenizer,
        llm=llm,
        num_codebooks=2,
        codebook_size=8,
    )


@pytest.mark.skipif(transformers is None, reason="transformers is not installed")
def test_speech_token_offsets_and_embeddings():
    model = build_tiny_model()
    speech_codes = torch.tensor([[[0, 1, 2], [3, 4, 5]]], dtype=torch.long)

    speech_token_ids = model.speech_token_ids_from_codes(speech_codes)
    expected_ids = torch.tensor([[[64, 65, 66], [75, 76, 77]]], dtype=torch.long)
    assert torch.equal(speech_token_ids, expected_ids)

    embeds = model.embed_speech_codes(speech_codes)
    expected_embeds = model.get_input_embeddings()(speech_token_ids).sum(dim=1)
    assert torch.allclose(embeds, expected_embeds)


@pytest.mark.skipif(transformers is None, reason="transformers is not installed")
def test_forward_backward_runs_with_text_loss_only_on_text_positions():
    model = build_tiny_model()
    collator = CatASRCollator(tokenizer=DummyTokenizer(), max_text_tokens=8)
    batch = collator(
        [
            PretokenizedSample(
                speech_codes=torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
                text="abc",
                num_frames=4,
                source="a.npy",
            ),
            PretokenizedSample(
                speech_codes=torch.tensor([[1, 2, 3], [1, 2, 3]]),
                text="de",
                num_frames=3,
                source="b.npy",
            ),
        ]
    )

    outputs = model(
        speech_codes=batch["speech_codes"],
        text_input_ids=batch["text_input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()

    embedding_grad = model.get_input_embeddings().weight.grad
    assert embedding_grad is not None
    assert torch.any(embedding_grad != 0)


@pytest.mark.skipif(transformers is None, reason="transformers is not installed")
def test_strip_thinking_tags():
    assert (
        CATASRModel.strip_thinking_tags("<think>reasoning</think> final transcript")
        == "final transcript"
    )
