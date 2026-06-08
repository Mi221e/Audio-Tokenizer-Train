"""Import smoke tests for the public package surface."""


def test_audio_tokenizer_public_imports():
    import audio_tokenizer
    from audio_tokenizer.models.cat import CAT
    from audio_tokenizer.models.dac import DAC

    assert audio_tokenizer.__version__
    assert CAT.__name__ == "CAT"
    assert DAC.__name__ == "DAC"
