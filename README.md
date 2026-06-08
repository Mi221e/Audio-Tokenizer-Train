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

```bash
pip install -e ".[dev]"
```

Install CUDA-enabled PyTorch separately if your environment requires a specific
CUDA wheel.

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
trained CAT checkpoint:

```bash
python scripts/infer_cat.py --help
```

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
