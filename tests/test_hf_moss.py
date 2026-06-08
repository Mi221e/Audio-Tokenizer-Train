import json


def test_detects_hf_moss_checkpoint(tmp_path):
    from audio_tokenizer.hf_moss import is_hf_moss_checkpoint

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "auto_map": {
                    "AutoConfig": "configuration_moss_audio_tokenizer.MossAudioTokenizerConfig",
                    "AutoModel": "modeling_moss_audio_tokenizer.MossAudioTokenizerModel",
                }
            }
        ),
        encoding="utf-8",
    )

    assert is_hf_moss_checkpoint(model_dir)
    assert not is_hf_moss_checkpoint(tmp_path / "missing")


def test_patches_transformers_pretrained_config_alias(monkeypatch):
    import transformers.configuration_utils as config_utils

    from audio_tokenizer.hf_moss import patch_transformers_pretrained_config_alias

    monkeypatch.delattr(config_utils, "PreTrainedConfig", raising=False)

    assert hasattr(config_utils, "PretrainedConfig")
    assert not hasattr(config_utils, "PreTrainedConfig")

    patch_transformers_pretrained_config_alias()

    assert config_utils.PreTrainedConfig is config_utils.PretrainedConfig
