# Audio Tokenizer Repository Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the repo into an `audio_tokenizer` training codebase with CAT as the primary workflow, DAC retained as a model type, CAT-ASR/CAT-CTC retained, and old Descript DAC/Omni surfaces removed.

**Architecture:** Rename the package from `dac` to `audio_tokenizer`, update all retained imports and checkpoint package registration, then prune scripts/configs/tests/docs outside the retained surface. Keep the existing model/training logic intact except for package paths and removals.

**Tech Stack:** Python, PyTorch, torchaudio/soundfile, audiotools, argbind, transformers, pytest, shell utilities (`mv`, `rm`, `rg`).

---

## File Structure

Create or modify:

- Create: `audio_tokenizer/` by moving current `dac/`.
- Modify: `audio_tokenizer/__init__.py` to register `audio_tokenizer.**` and export from `models`.
- Modify: `audio_tokenizer/models/__init__.py` after moving `model/` to `models/`.
- Modify: all retained Python files under `audio_tokenizer/`, `scripts/`, and `tests/` to use `audio_tokenizer.*` imports.
- Modify: `setup.py` package metadata.
- Modify: `README.md` to describe the new audio tokenizer training repo.
- Create: `tests/test_imports.py` for lightweight import coverage.
- Delete: `dac/` after migration.
- Delete: `assets/`.
- Delete: `descript_audio_codec.egg-info/`.
- Delete: old DAC baseline scripts/configs/tests.
- Delete: Omni ASR/CTC scripts/configs/tests/modules.

Retain:

- `audio_tokenizer/models/cat.py`
- `audio_tokenizer/models/dac.py`
- `audio_tokenizer/models/discriminator.py`
- `audio_tokenizer/models/base.py`
- `audio_tokenizer/nn/`
- `audio_tokenizer/data/`
- `audio_tokenizer/semantic/`
- CAT-only files under `audio_tokenizer/asr/`
- CAT tokenizer and CAT-ASR/CAT-CTC scripts/configs/tests.

---

### Task 1: Add Import Guard Tests

**Files:**
- Create: `tests/test_imports.py`
- Modify later: this test will fail until the package migration is complete.

- [ ] **Step 1: Create the failing import test**

Use `apply_patch` to add:

```python
"""Import smoke tests for the public package surface."""


def test_audio_tokenizer_public_imports():
    import audio_tokenizer
    from audio_tokenizer.models.cat import CAT
    from audio_tokenizer.models.dac import DAC

    assert audio_tokenizer.__version__
    assert CAT.__name__ == "CAT"
    assert DAC.__name__ == "DAC"
```

- [ ] **Step 2: Run the import test and verify it fails**

Run:

```bash
python -m pytest tests/test_imports.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'audio_tokenizer'`.

- [ ] **Step 3: Commit the failing test**

Run:

```bash
git add tests/test_imports.py
git commit -m "test: add audio tokenizer import smoke test"
```

Expected: commit succeeds.

---

### Task 2: Rename Package And Model Directory

**Files:**
- Move: `dac/` to `audio_tokenizer/`
- Move: `audio_tokenizer/model/` to `audio_tokenizer/models/`
- Modify: `audio_tokenizer/__init__.py`
- Modify: `audio_tokenizer/models/__init__.py`

- [ ] **Step 1: Move package directories**

Run:

```bash
mv dac audio_tokenizer
mv audio_tokenizer/model audio_tokenizer/models
```

Expected: `audio_tokenizer/models/cat.py` and `audio_tokenizer/models/dac.py` exist; `dac/` no longer exists.

- [ ] **Step 2: Update `audio_tokenizer/__init__.py`**

Replace the file with:

```python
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
```

- [ ] **Step 3: Update `audio_tokenizer/models/__init__.py`**

Replace the file with:

```python
from .base import CodecMixin
from .base import DACFile
from .cat import CAT
from .dac import DAC
from .discriminator import Discriminator
```

- [ ] **Step 4: Bulk-rewrite retained imports to the new package**

Run:

```bash
find audio_tokenizer scripts tests -type f -name '*.py' -print0 |
  xargs -0 perl -pi -e '
    s/from dac\./from audio_tokenizer\./g;
    s/import dac\./import audio_tokenizer\./g;
    s/^import dac$/import audio_tokenizer/g;
    s/import dac as /import audio_tokenizer as /g;
    s/dac\.model\./audio_tokenizer.models./g;
    s/dac\.model\b/audio_tokenizer.models/g;
    s/dac\.nn\./audio_tokenizer.nn./g;
    s/dac\.data\./audio_tokenizer.data./g;
    s/dac\.asr\./audio_tokenizer.asr./g;
    s/dac\.semantic\./audio_tokenizer.semantic./g;
    s/dac\.utils/audio_tokenizer.utils/g;
  '
```

Expected: retained Python files no longer import from `dac.*`.

- [ ] **Step 5: Fix references created by `import dac` rewrites**

Run:

```bash
rg -n "\bdac\b|audio_tokenizer\.models\.cat|audio_tokenizer\.models\.dac" audio_tokenizer scripts tests
```

For any retained code that still uses `dac` as a variable after import rewrite, replace it with `audio_tokenizer`. For example, in retained scripts:

```python
import audio_tokenizer

DAC = argbind.bind(audio_tokenizer.models.DAC)
```

Expected: `rg -n "\bdac\b" audio_tokenizer scripts tests` only reports intentional strings in comments for DAC model naming, not import paths or variables.

- [ ] **Step 6: Run the import test**

Run:

```bash
python -m pytest tests/test_imports.py -q
```

Expected: PASS, unless a dependency import fails. If a dependency fails, fix only package-path issues in this task; record missing external dependency in the final verification note.

- [ ] **Step 7: Commit package migration**

Run:

```bash
git add audio_tokenizer tests/test_imports.py
git add -u dac
git commit -m "refactor: rename package to audio_tokenizer"
```

Expected: commit succeeds.

---

### Task 3: Remove Old DAC CLI And Baseline Training Surface

**Files:**
- Delete: `audio_tokenizer/__main__.py`
- Delete: `audio_tokenizer/utils/`
- Delete: `audio_tokenizer/compare/`
- Delete: `scripts/train.py`
- Delete: `scripts/train_no_adv.py`
- Delete: `scripts/compute_entropy.py`
- Delete: `scripts/evaluate.py`
- Delete: `scripts/get_samples.py`
- Delete: `scripts/mushra.py`
- Delete: `scripts/organize_daps.py`
- Delete: `scripts/read_npy.py`
- Delete: `scripts/save_test_set.py`
- Delete: `scripts/test_recon.txt`
- Delete: `scripts/test_recon.wav`
- Delete: `scripts/test_recon.wav.npy`
- Delete: `tests/test_cli.py`
- Delete: `tests/test_train.py`

- [ ] **Step 1: Delete old DAC CLI/baseline files**

Run:

```bash
rm -rf audio_tokenizer/utils audio_tokenizer/compare
rm -f audio_tokenizer/__main__.py
rm -f scripts/train.py scripts/train_no_adv.py scripts/compute_entropy.py
rm -f scripts/evaluate.py scripts/get_samples.py scripts/mushra.py
rm -f scripts/organize_daps.py scripts/read_npy.py scripts/save_test_set.py
rm -f scripts/test_recon.txt scripts/test_recon.wav scripts/test_recon.wav.npy
rm -f tests/test_cli.py tests/test_train.py
```

Expected: files are removed from the worktree.

- [ ] **Step 2: Verify no retained imports reference removed modules**

Run:

```bash
rg -n "audio_tokenizer\.utils|audio_tokenizer\.compare|__main__|scripts/train\.py|python -m dac" audio_tokenizer scripts tests README.md conf || true
```

Expected: no matches.

- [ ] **Step 3: Run retained import test**

Run:

```bash
python -m pytest tests/test_imports.py -q
```

Expected: PASS.

- [ ] **Step 4: Commit old DAC surface removal**

Run:

```bash
git add -u audio_tokenizer scripts tests
git commit -m "chore: remove old dac cli and baseline scripts"
```

Expected: commit succeeds.

---

### Task 4: Remove Omni Surface And Keep CAT-ASR/CAT-CTC

**Files:**
- Delete: `audio_tokenizer/asr/modeling_omni_asr.py`
- Delete: `audio_tokenizer/asr/modeling_omni_ctc.py`
- Delete: `audio_tokenizer/asr/raw_audio_dataset.py`
- Delete: `scripts/train_omni_asr.py`
- Delete: `scripts/train_omni_ctc.py`
- Delete: `scripts/infer_omni_asr.py`
- Delete: `scripts/infer_omni_ctc.py`
- Delete: `scripts/run_train_omni_asr.sh`
- Delete: `scripts/run_train_omni_ctc.sh`
- Delete: `tests/test_omni_asr.py`
- Delete: `tests/test_omni_ctc.py`
- Modify: `audio_tokenizer/asr/__init__.py` if it imports Omni modules.

- [ ] **Step 1: Delete Omni files**

Run:

```bash
rm -f audio_tokenizer/asr/modeling_omni_asr.py
rm -f audio_tokenizer/asr/modeling_omni_ctc.py
rm -f audio_tokenizer/asr/raw_audio_dataset.py
rm -f scripts/train_omni_asr.py scripts/train_omni_ctc.py
rm -f scripts/infer_omni_asr.py scripts/infer_omni_ctc.py
rm -f scripts/run_train_omni_asr.sh scripts/run_train_omni_ctc.sh
rm -f tests/test_omni_asr.py tests/test_omni_ctc.py
```

Expected: files are removed.

- [ ] **Step 2: Ensure `audio_tokenizer/asr/__init__.py` is CAT-only**

If the file imports Omni modules, replace it with:

```python
from .cat_tokenizer import encode_audio_batch_to_codes
from .cat_tokenizer import encode_audio_to_codes
from .ctc_tokenizer import CharacterCTCTokenizer
from .dataset import CatASRCollator
from .dataset import CatCTCCollator
from .dataset import PretokenizedASRDataset
from .modeling_cat_asr import CATASRModel
from .modeling_cat_ctc import CATCTCModel
```

If the file is empty, leave it empty.

- [ ] **Step 3: Verify Omni references are gone**

Run:

```bash
rg -n "Omni|omni|modeling_omni|raw_audio_dataset|run_train_omni" audio_tokenizer scripts tests conf README.md || true
```

Expected: no matches outside the committed design/plan docs.

- [ ] **Step 4: Run retained tests**

Run:

```bash
python -m pytest tests/test_imports.py tests/test_cat_ctc.py tests/test_cat_asr.py -q
```

Expected: PASS or failures only from external dependency/resource gaps. Any import-path failure must be fixed in this task.

- [ ] **Step 5: Commit Omni removal**

Run:

```bash
git add -u audio_tokenizer scripts tests
git commit -m "chore: remove omni asr experiments"
```

Expected: commit succeeds.

---

### Task 5: Prune Configurations

**Files:**
- Delete: `conf/ablations/`
- Delete: `conf/downsampling/`
- Delete: `conf/final/`
- Delete: `conf/quantizer/`
- Delete: `conf/size/`
- Delete: `conf/base.yml`
- Delete: `conf/test.yml`
- Delete: Omni configs under `conf/asr/`
- Keep: `conf/cat/base.yml`
- Keep: `conf/cat/small.yml`
- Keep: `conf/asr/cat_ctc_overfit_100.yml`
- Keep: `conf/asr/cat_ctc_small.yml`
- Keep: `conf/asr/qwen3_1.7b_overfit_100.yml`
- Keep: `conf/asr/qwen3_1.7b_full.yml`
- Modify: retained configs only if they contain `dac` import/package strings or removed script names.

- [ ] **Step 1: Delete old config groups**

Run:

```bash
rm -rf conf/ablations conf/downsampling conf/final conf/quantizer conf/size
rm -f conf/base.yml conf/test.yml
rm -f conf/asr/omni_encoder_ctc_overfit_100.yml
rm -f conf/asr/omni_encoder_ctc_small.yml
rm -f conf/asr/omni_qwen3_1.7b_full.yml
rm -f conf/asr/omni_qwen3_1.7b_overfit_100.yml
```

Expected: only CAT tokenizer and CAT-ASR/CAT-CTC configs remain.

- [ ] **Step 2: Verify retained config list**

Run:

```bash
find conf -type f | sort
```

Expected output:

```text
conf/1gpu.yml
conf/asr/cat_ctc_overfit_100.yml
conf/asr/cat_ctc_small.yml
conf/asr/qwen3_1.7b_full.yml
conf/asr/qwen3_1.7b_overfit_100.yml
conf/cat/base.yml
conf/cat/small.yml
```

- [ ] **Step 3: Search retained configs for removed surface**

Run:

```bash
rg -n "omni|Omni|python -m dac|scripts/train\.py|scripts/train_no_adv|descript-audio-codec" conf || true
```

Expected: no Omni or old script references. Machine-specific paths containing the old repository folder may appear in sample manifests; replace only paths that point inside this repo with relative examples.

If the two overfit configs still reference this repo root in `data/asr_subsets`, replace:

```yaml
train_manifest: /home/chenmingzhen/Arc_Audio_Tokenizer/descript-audio-codec/data/asr_subsets/gigaspeech2_dev_cat_asr_pretok_100.tsv
val_manifest: /home/chenmingzhen/Arc_Audio_Tokenizer/descript-audio-codec/data/asr_subsets/gigaspeech2_dev_cat_asr_pretok_100.tsv
```

with:

```yaml
train_manifest: data/asr_subsets/gigaspeech2_dev_cat_asr_pretok_100.tsv
val_manifest: data/asr_subsets/gigaspeech2_dev_cat_asr_pretok_100.tsv
```

- [ ] **Step 4: Commit config pruning**

Run:

```bash
git add -u conf
git commit -m "chore: keep only cat tokenizer configs"
```

Expected: commit succeeds.

---

### Task 6: Remove Assets And Generated Package Metadata

**Files:**
- Delete: `assets/`
- Delete: `descript_audio_codec.egg-info/`
- Keep: `data/asr_subsets/` sample CAT-ASR manifests.

- [ ] **Step 1: Delete removed assets and generated metadata**

Run:

```bash
rm -rf assets descript_audio_codec.egg-info
```

Expected: directories are removed.

- [ ] **Step 2: Verify README references do not require assets before rewrite**

Run:

```bash
rg -n "assets/|comparsion_stats|objective_comparisons|descript_audio_codec" . --glob '!docs/superpowers/**' || true
```

Expected: README may still match before Task 8; no retained code should match.

- [ ] **Step 3: Commit removal**

Run:

```bash
git add -u assets descript_audio_codec.egg-info
git commit -m "chore: remove descript assets and egg-info"
```

Expected: commit succeeds.

---

### Task 7: Update Packaging Metadata

**Files:**
- Modify: `setup.py`
- Modify: `requirements.txt` only if it contains old package metadata or obsolete direct dependencies.

- [ ] **Step 1: Replace `setup.py` metadata**

Edit `setup.py` so the `setup(...)` call has these metadata fields:

```python
setup(
    name="audio-tokenizer-train",
    version="1.0.0",
    classifiers=[
        "Intended Audience :: Developers",
        "Natural Language :: English",
        "Programming Language :: Python :: 3",
        "Topic :: Multimedia :: Sound/Audio",
        "Topic :: Software Development :: Libraries",
    ],
    description="Training code for audio tokenizers, with CAT as the primary workflow.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="",
    author_email="",
    url="",
    license="MIT",
    packages=find_packages(),
    keywords=["audio", "tokenizer", "codec", "machine learning"],
    install_requires=[
        "argbind>=0.3.7",
        "descript-audiotools>=0.7.2",
        "einops",
        "numpy",
        "PyYAML",
        "torch",
        "torchaudio",
        "tqdm",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "jiwer",
        "rapidfuzz",
        "protobuf<3.20,>=3.19.2",
        "wandb==0.17.9",
    ],
    extras_require={
        "dev": [
            "pytest",
            "pytest-cov",
            "pynvml",
            "psutil",
            "pandas",
            "onnx",
            "onnx-simplifier",
            "seaborn",
            "jupyterlab",
            "watchdog",
            "pesq",
            "tabulate",
            "encodec",
        ],
    },
)
```

- [ ] **Step 2: Verify package discovery**

Run:

```bash
python - <<'PY'
from setuptools import find_packages
print("\n".join(sorted(find_packages())))
PY
```

Expected: output includes `audio_tokenizer`, `audio_tokenizer.models`, `audio_tokenizer.nn`, `audio_tokenizer.data`, `audio_tokenizer.semantic`, `audio_tokenizer.asr`; output does not include `dac`.

- [ ] **Step 3: Run import test**

Run:

```bash
python -m pytest tests/test_imports.py -q
```

Expected: PASS.

- [ ] **Step 4: Commit packaging update**

Run:

```bash
git add setup.py requirements.txt
git commit -m "build: update package metadata"
```

Expected: commit succeeds. If `requirements.txt` was unchanged, omit it from `git add`.

---

### Task 8: Rewrite README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace README content**

Replace `README.md` with:

```markdown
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
```

- [ ] **Step 2: Verify README has no removed references**

Run:

```bash
rg -n "assets|python -m dac|descript-audio-codec|Omni|omni|Demo Site|Model Weights" README.md || true
```

Expected: no matches.

- [ ] **Step 3: Commit README rewrite**

Run:

```bash
git add README.md
git commit -m "docs: rewrite readme for audio tokenizer training"
```

Expected: commit succeeds.

---

### Task 9: Final Import And Reference Sweep

**Files:**
- Modify any retained file reported by the searches below.

- [ ] **Step 1: Search for old package imports**

Run:

```bash
rg -n "from dac|import dac|dac\.|python -m dac" . --glob '!docs/superpowers/**' --glob '!.git/**' || true
```

Expected: no matches.

- [ ] **Step 2: Search for removed Omni surface**

Run:

```bash
rg -n "Omni|omni|modeling_omni|raw_audio_dataset|run_train_omni" . --glob '!docs/superpowers/**' --glob '!.git/**' || true
```

Expected: no matches.

- [ ] **Step 3: Search for removed assets and old package metadata**

Run:

```bash
rg -n "assets/|comparsion_stats|objective_comparisons|descript_audio_codec|descript-audio-codec" . --glob '!docs/superpowers/**' --glob '!.git/**' || true
```

Expected: no matches, except machine-specific sample paths in configs if intentionally retained.

- [ ] **Step 4: Run retained tests**

Run:

```bash
python -m pytest tests/test_imports.py tests/test_cat_ctc.py tests/test_cat_asr.py -q
```

Expected: PASS. If failures are due to missing optional local resources, capture the exact error and decide whether the test should be adjusted to mock that resource.

- [ ] **Step 5: Commit sweep fixes**

Run:

```bash
git add -A
git commit -m "chore: finalize audio tokenizer cleanup"
```

Expected: commit succeeds if there were remaining fixes. If the worktree is clean, skip this commit.

---

### Task 10: Verification Summary

**Files:**
- No file changes expected unless a verification command exposes a real issue.

- [ ] **Step 1: Check git status**

Run:

```bash
git status --short
```

Expected: clean worktree.

- [ ] **Step 2: Run final package import command**

Run:

```bash
python - <<'PY'
import audio_tokenizer
from audio_tokenizer.models.cat import CAT
from audio_tokenizer.models.dac import DAC
print(audio_tokenizer.__version__)
print(CAT.__name__, DAC.__name__)
PY
```

Expected output:

```text
1.0.0
CAT DAC
```

- [ ] **Step 3: Run final pytest command**

Run:

```bash
python -m pytest tests/test_imports.py tests/test_cat_ctc.py tests/test_cat_asr.py -q
```

Expected: all selected tests pass.

- [ ] **Step 4: Record unavailable training verification**

If local manifests/checkpoints/GPU are unavailable, include this exact note in the final implementation summary:

```text
Short CAT training was not run because the retained configs require local dataset/model paths and GPU resources. Import and retained unit tests were run instead.
```

If a short training smoke test is feasible, run:

```bash
python scripts/train_cat.py --args.load conf/cat/small.yml --num_iters 1 --save_path runs/cat_smoke
```

Expected: one training iteration completes or fails only because the config manifest path is not available. Do not report it as passing unless the command exits with code 0.
