import json

import torch
from safetensors.torch import load_file

from audio_tokenizer.models.cat import CAT


def _tiny_official_config():
    transformer = {
        "module_type": "Transformer",
        "input_dimension": 4,
        "output_dimension": 4,
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 1,
        "dim_feedforward": 16,
        "causal": True,
        "conv_layout": True,
        "gating": "none",
        "layer_scale": 0.01,
        "max_period": 10000,
        "norm": "layer_norm",
        "positional_embedding": "rope",
    }
    return {
        "sampling_rate": 24000,
        "downsample_rate": 4,
        "causal_transformer_context_duration": 10,
        "encoder_kwargs": [
            {"module_type": "PatchedPretransform", "patch_size": 4},
            transformer,
        ],
        "decoder_kwargs": [
            transformer,
            {"module_type": "PatchedPretransform", "patch_size": 4},
        ],
        "quantizer_kwargs": {
            "input_dim": 4,
            "rvq_dim": 4,
            "output_dim": 4,
            "num_quantizers": 2,
            "codebook_size": 8,
            "codebook_dim": 2,
            "quantizer_type": "rlfq",
        },
    }


def test_cat_accepts_official_hf_config_field_names():
    model = CAT.from_hf_config(_tiny_official_config())

    assert model.sample_rate == 24000
    assert model.sampling_rate == 24000
    assert model.downsample_rate == 4
    assert model.causal_context_duration == 10
    assert model.n_codebooks == 2
    assert model.num_quantizers == 2
    assert model.quantizer_type == "rlfq"
    assert model.quantizer_kwargs["n_codebooks"] == 2


def test_cat_loads_config_json_from_hf_model_directory(tmp_path):
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(_tiny_official_config()),
        encoding="utf-8",
    )

    model = CAT.from_config_file(model_dir)

    assert model.sample_rate == 24000
    assert model.n_codebooks == 2


def test_cat_state_dict_uses_official_hf_parameter_names():
    model = CAT.from_hf_config(_tiny_official_config())
    keys = set(model.state_dict())

    assert "encoder.1.transformer.layers.0.self_attn.in_projs.0.weight" in keys
    assert "encoder.1.transformer.layers.0.self_attn.out_projs.0.weight" in keys
    assert "encoder.1.transformer.layers.0.layer_scale_1.scale" in keys
    assert "encoder.1.transformer.layers.0.linear1.weight" in keys
    assert "encoder.1.transformer.layers.0.linear2.weight" in keys
    assert "quantizer.quantizers.0.in_proj.parametrizations.weight.original0" in keys
    assert "encoder.1.transformer.layers.0.attn.qkv_proj.weight" not in keys
    assert "quantizer.quantizers.0.in_proj.weight_g" not in keys


def test_cat_save_pretrained_writes_hf_config_and_safetensors(tmp_path):
    model = CAT.from_hf_config(_tiny_official_config())
    with torch.no_grad():
        model.state_dict()["encoder.1.input_proj.weight"].fill_(0.25)

    model.save_pretrained(tmp_path)

    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    state = load_file(tmp_path / "model.safetensors")

    assert config["model_type"] == "moss-audio-tokenizer"
    assert config["sampling_rate"] == 24000
    assert config["quantizer_kwargs"]["num_quantizers"] == 2
    assert "encoder.1.input_proj.weight" in state
    assert torch.equal(state["encoder.1.input_proj.weight"], model.state_dict()["encoder.1.input_proj.weight"])


def test_asr_cat_loader_reads_hf_safetensors_checkpoint(tmp_path):
    from audio_tokenizer.asr.cat_tokenizer import load_cat_model

    model = CAT.from_hf_config(_tiny_official_config())
    model.save_pretrained(tmp_path)

    loaded = load_cat_model(str(tmp_path), device="cpu")

    assert loaded.sample_rate == model.sample_rate
    assert loaded.n_codebooks == model.n_codebooks
