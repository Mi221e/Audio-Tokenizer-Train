from importlib import import_module

__version__ = "1.0.0"

__model_version__ = "latest"

__all__ = [
    "CAT",
    "DAC",
    "DACFile",
    "Discriminator",
    "asr",
    "data",
    "models",
    "nn",
    "semantic",
]


def _register_audiotools_package() -> None:
    try:
        import audiotools
    except ModuleNotFoundError:
        return

    if "audio_tokenizer.**" not in audiotools.ml.BaseModel.INTERN:
        audiotools.ml.BaseModel.INTERN += ["audio_tokenizer.**"]
    if "einops" not in audiotools.ml.BaseModel.EXTERN:
        audiotools.ml.BaseModel.EXTERN += ["einops"]


_register_audiotools_package()


def __getattr__(name):
    if name in {"asr", "data", "models", "nn", "semantic"}:
        return import_module(f"{__name__}.{name}")
    if name in {"CAT", "DAC", "DACFile", "Discriminator"}:
        models = import_module(f"{__name__}.models")
        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
