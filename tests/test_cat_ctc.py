import numpy as np
import torch

from audio_tokenizer.asr.ctc_tokenizer import CharacterCTCTokenizer
from audio_tokenizer.asr.dataset import CatCTCCollator
from audio_tokenizer.asr.dataset import PretokenizedSample
from audio_tokenizer.asr.modeling_cat_ctc import CATCTCModel


def test_character_ctc_tokenizer_builds_and_decodes():
    tokenizer = CharacterCTCTokenizer.build_from_texts(["halo", "dunia"])

    ids = tokenizer.encode("halo")
    assert tokenizer.decode(ids) == "halo"

    blank = tokenizer.blank_token_id
    decoded = tokenizer.decode_ctc([ids[0], ids[0], blank, ids[1], ids[1], ids[2]])
    assert decoded == "hal"


def test_cat_ctc_collator_pads_codes_and_targets():
    tokenizer = CharacterCTCTokenizer.build_from_texts(["ab", "c"])
    collator = CatCTCCollator(tokenizer=tokenizer, max_text_tokens=8)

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
    assert torch.equal(batch["speech_attention_mask"][0], torch.tensor([1, 1, 1]))
    assert torch.equal(batch["speech_attention_mask"][1], torch.tensor([1, 1, 0]))
    assert batch["target_ids"].shape == (2, 2)
    assert batch["target_lengths"].tolist() == [2, 1]
    assert batch["input_lengths"].tolist() == [3, 2]


def test_cat_ctc_model_forward_decode_and_reload(tmp_path):
    tokenizer = CharacterCTCTokenizer.build_from_texts(["abc", "de"])
    model = CATCTCModel(
        tokenizer=tokenizer,
        num_codebooks=2,
        codebook_size=16,
        model_dim=16,
        num_encoder_layers=2,
        num_attention_heads=4,
        ff_dim=32,
        dropout=0.0,
    )
    collator = CatCTCCollator(tokenizer=tokenizer, max_text_tokens=8)
    batch = collator(
        [
            PretokenizedSample(
                speech_codes=torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]),
                text="abc",
                num_frames=4,
                source="a.npy",
            ),
            PretokenizedSample(
                speech_codes=torch.tensor([[2, 2, 2], [1, 1, 1]]),
                text="de",
                num_frames=3,
                source="b.npy",
            ),
        ]
    )

    outputs = model(
        speech_codes=batch["speech_codes"],
        speech_attention_mask=batch["speech_attention_mask"],
        target_ids=batch["target_ids"],
        target_lengths=batch["target_lengths"],
        input_lengths=batch["input_lengths"],
    )
    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert model.output_proj.weight.grad is not None

    predictions = model.decode(
        speech_codes=batch["speech_codes"],
        speech_attention_mask=batch["speech_attention_mask"],
    )
    assert len(predictions) == 2
    assert all(isinstance(pred, str) for pred in predictions)

    save_dir = tmp_path / "cat_ctc"
    model.save_pretrained(save_dir)
    reloaded = CATCTCModel.from_pretrained(save_dir)
    reloaded_predictions = reloaded.decode(
        speech_codes=batch["speech_codes"],
        speech_attention_mask=batch["speech_attention_mask"],
    )
    assert reloaded_predictions == predictions


def test_character_ctc_tokenizer_build_from_manifest(tmp_path):
    codes = np.zeros((2, 3), dtype=np.uint16)
    codes_path = tmp_path / "codes.npy"
    np.save(codes_path, codes)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        f"{codes_path}\tHalo\n{codes_path}\tDunia\n",
        encoding="utf-8",
    )

    tokenizer = CharacterCTCTokenizer.build_from_manifests([str(manifest)], lowercase=True)
    assert tokenizer.decode(tokenizer.encode("HALO")) == "halo"
