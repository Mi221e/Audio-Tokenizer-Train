# Audio Tokenizer Train

Training code for audio tokenizers. CAT is the primary supported tokenizer
workflow in this repository. DAC is retained as a model type under
`audio_tokenizer.models` for reference and future extension, but the original
Descript DAC download/encode/decode CLI is not part of this repo surface.

## Repository Layout

- `audio_tokenizer/models/`: tokenizer models and shared codec utilities.
- `audio_tokenizer/nn/`: layers, quantizers, losses, and transformer blocks.
- `audio_tokenizer/data/`: CAT tokenizer training dataset.
- `audio_tokenizer/semantic/`: semantic LLM head for CAT training.
- `audio_tokenizer/asr/`: CAT-ASR and CAT-CTC downstream models and data code.
- `scripts/`: CAT tokenizer training, CAT inference, pretokenization, CAT-ASR,
  and CAT-CTC entry points.
- `conf/cat/`: CAT tokenizer training configs.
- `conf/asr/`: CAT-ASR and CAT-CTC downstream configs.

## Installation

Use Python 3.10 or newer in a dedicated virtual environment or conda
environment.

Create and activate an environment:

```bash
conda create -n audio-tokenizer-train python=3.10 -y
conda activate audio-tokenizer-train
```

Install PyTorch first. Pick the wheel that matches your CUDA driver and runtime
from the official PyTorch install selector. For example, for a CUDA-enabled
environment:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only setup:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Install this repository in editable mode:

```bash
pip install -e .
```

For development and tests, install the optional dev dependencies:

```bash
pip install -e ".[dev]"
```

If your environment already provides PyTorch, install this repository after
activating that environment and keep the existing PyTorch build. Verify the
package import after installation:

```bash
python - <<'PY'
import audio_tokenizer
from audio_tokenizer.models.cat import CAT
from audio_tokenizer.models.dac import DAC

print(audio_tokenizer.__version__)
print(CAT.__name__, DAC.__name__)
PY
```

Full CAT training also requires local audio manifests, model/checkpoint paths,
and GPU resources. Update the paths in `conf/cat/` and `conf/asr/` before
running training commands.

## CAT Training Data

CAT tokenizer training uses a UTF-8 manifest file with one sample per line.

Audio-only sample:

```text
/path/to/audio.wav
```

Audio plus text sample:

```text
/path/to/audio.wav<TAB>transcription text<TAB>asr
```

The third column is optional and defaults to `asr`. The dataset loader resamples
audio, mono-mixes it, and crops or pads to the configured segment duration.

## Train CAT

Small debug config:

```bash
python scripts/train_cat.py \
  --args.load conf/cat/small.yml \
  --training_stage 1 \
  --save_path runs/cat_small
```

Full stage 1:

```bash
python scripts/train_cat.py \
  --args.load conf/cat/base.yml \
  --training_stage 1 \
  --save_path runs/cat_base_s1
```

Stage 2 adversarial fine-tuning from a stage 1 checkpoint:

```bash
python scripts/train_cat.py \
  --args.load conf/cat/base.yml \
  --training_stage 2 \
  --resume true \
  --resume_from runs/cat_base_s1 \
  --save_path runs/cat_base_s2
```

For distributed training, launch the same script with `torchrun`:

```bash
torchrun --nproc_per_node 8 scripts/train_cat.py \
  --args.load conf/cat/base.yml \
  --training_stage 1 \
  --save_path runs/cat_base_s1
```

Update manifest paths, model paths, batch sizes, and worker counts in the YAML
configs for your machine before running full training.

## CAT Inference

Use `scripts/infer_cat.py` for reconstruction or tokenization checks against a
CAT checkpoint trained and saved by this repository:

```bash
python scripts/infer_cat.py --help
```

Official Hugging Face MOSS-Audio-Tokenizer checkpoints use a different
`config.json` plus `model-*.safetensors` format. Use `scripts/infer_hf_moss.py`
for those checkpoints:

```bash
python scripts/infer_hf_moss.py reconstruct \
  --model /path/to/MOSS-Audio-Tokenizer \
  --input /path/to/audio.wav \
  --output runs/hf_moss_recon.wav \
  --codes_output runs/hf_moss_codes.npy \
  --summary runs/hf_moss_summary.json
```

This path loads the official checkpoint with `trust_remote_code=True` and keeps
the original `scripts/infer_cat.py` path dedicated to this repo's own CAT
checkpoints.

## CAT-ASR And CAT-CTC

Pretokenize audio with a CAT checkpoint before training downstream models:

```bash
python scripts/pretokenize_cat_asr.py --help
```

Train CAT-CTC:

```bash
python scripts/train_cat_ctc.py --config conf/asr/cat_ctc_small.yml
```

Train CAT-ASR:

```bash
python scripts/train_cat_asr.py --config conf/asr/qwen3_1.7b_full.yml
```

The ASR configs include example local paths. Replace them with your model,
checkpoint, and manifest paths.

## Tests

Run retained smoke and downstream tests:

```bash
python -m pytest tests/test_imports.py tests/test_cat_ctc.py tests/test_cat_asr.py
```

Some training and inference commands require local audio manifests, model
checkpoints, Hugging Face model paths, and GPU resources.

## Checkpoint Compatibility

New checkpoints are saved under the `audio_tokenizer.*` package path. This repo
does not keep a `dac` compatibility package, so checkpoints serialized with old
`dac.*` module paths are not guaranteed to load.

## Acknowledgements

This repository is based on the original
[Descript Audio Codec (DAC)](https://github.com/descriptinc/descript-audio-codec)
codebase. We thank the DAC authors and contributors for releasing the project
and making it a strong foundation for this audio tokenizer training repository.
