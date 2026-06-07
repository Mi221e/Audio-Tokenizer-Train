"""CAT-ASR components built on top of pretokenized CAT codes."""

from .cat_tokenizer import encode_audio_to_codes
from .cat_tokenizer import load_cat_model
from .cat_tokenizer import load_codes_file
from .ctc_tokenizer import CharacterCTCTokenizer
from .dataset import CatCTCCollator
from .dataset import CatASRCollator
from .dataset import PretokenizedSample
from .dataset import PretokenizedASRDataset
from .raw_audio_dataset import OmniCTCCollator
from .raw_audio_dataset import OmniASRCollator
from .raw_audio_dataset import RawAudioTextDataset
from .raw_audio_dataset import RawAudioTextSample

try:
    from .modeling_cat_asr import CATASRModel
except ImportError:  # pragma: no cover - optional dependency
    CATASRModel = None

from .modeling_cat_ctc import CATCTCModel
from .modeling_omni_asr import OmniQwenASRModel
from .modeling_omni_ctc import OmniEncoderCTCModel

__all__ = [
    "CATASRModel",
    "CATCTCModel",
    "CatASRCollator",
    "CatCTCCollator",
    "CharacterCTCTokenizer",
    "OmniASRCollator",
    "OmniCTCCollator",
    "OmniQwenASRModel",
    "OmniEncoderCTCModel",
    "PretokenizedASRDataset",
    "PretokenizedSample",
    "RawAudioTextDataset",
    "RawAudioTextSample",
    "encode_audio_to_codes",
    "load_cat_model",
    "load_codes_file",
]
