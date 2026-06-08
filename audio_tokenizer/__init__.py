__version__ = "1.0.0"

__model_version__ = "latest"

import audiotools

audiotools.ml.BaseModel.INTERN += ["audio_tokenizer.**"]
audiotools.ml.BaseModel.EXTERN += ["einops"]

from . import asr
from . import data
from . import models
from . import nn
from . import semantic
from .models import CAT
from .models import DAC
from .models import DACFile
from .models import Discriminator
