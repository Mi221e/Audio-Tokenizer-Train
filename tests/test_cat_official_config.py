import json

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
