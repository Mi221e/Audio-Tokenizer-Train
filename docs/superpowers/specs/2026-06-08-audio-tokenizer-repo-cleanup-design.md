# Audio Tokenizer Repository Cleanup Design

Date: 2026-06-08

## Goal

Restructure this repository from a Descript Audio Codec derived codebase into a
general audio tokenizer training repository. CAT is the primary training path.
DAC remains as one tokenizer model type for extensibility, but the old
Descript DAC repository identity, assets, baseline training workflow, and CLI
surface are removed.

## Decisions

- Rename the Python package from `dac` to `audio_tokenizer`.
- Do not keep a `dac` compatibility package or alias imports.
- Keep CAT tokenizer training as the main workflow.
- Keep DAC as a model type under the new package, not as the repository's main
  training target.
- Keep CAT-ASR and CAT-CTC downstream training/evaluation code.
- Remove Omni ASR/CTC code and configuration.
- Remove old Descript DAC marketing assets and README content.
- Remove original DAC baseline training scripts/configs from the active repo
  surface.

## Target Package Layout

The current `dac/` package is migrated to `audio_tokenizer/` with light boundary
cleanup:

- `audio_tokenizer/models/`
  - `cat.py`: CAT tokenizer model.
  - `dac.py`: DAC tokenizer model retained as an extensible model type.
  - `discriminator.py`: discriminator used by adversarial tokenizer training.
  - `base.py`: codec file/mixin utilities shared by tokenizer models.
  - `__init__.py`: exports model classes from the new package path.
- `audio_tokenizer/nn/`
  - Common layers, quantizers, losses, and transformer blocks.
- `audio_tokenizer/data/`
  - CAT tokenizer training dataset and batch collation.
- `audio_tokenizer/semantic/`
  - Semantic LLM head used by CAT training.
- `audio_tokenizer/asr/`
  - CAT-ASR and CAT-CTC datasets, tokenizers, and models.
  - Omni-specific files are removed.

All imports are changed from `dac.*` to `audio_tokenizer.*`. The
`audiotools.ml.BaseModel.INTERN` package registration is updated to
`audio_tokenizer.**` so newly saved checkpoints point at the new package path.
Because no compatibility package is retained, old checkpoints serialized with
`dac.*` paths are not guaranteed to load.

## Scripts

Keep scripts that support the CAT tokenizer workflow and CAT-token downstream
tasks:

- `scripts/train_cat.py`
- `scripts/infer_cat.py`
- `scripts/train_cat_asr.py`
- `scripts/infer_cat_asr.py`
- `scripts/train_cat_ctc.py`
- `scripts/infer_cat_ctc.py`
- `scripts/pretokenize_cat_asr.py`

Remove scripts that are outside the new repository surface:

- Original DAC baseline training and no-adversarial training scripts.
- Local run wrappers with machine-specific paths or credentials.
- One-off manifest subset helpers that are not part of the documented workflow.
- Descript DAC encode/decode/download CLI helpers.
- Omni ASR/CTC training and inference scripts.
- MUSHRA, EnCodec comparison, DAPS organization, and miscellaneous helper
  scripts that are not part of CAT tokenizer training or CAT-token downstream
  workflows.
- Generated sample artifacts under `scripts/`.

## Configuration

Keep and adjust:

- `conf/cat/`
- CAT-ASR and CAT-CTC configs under `conf/asr/`

Remove:

- DAC baseline, ablation, downsampling, final, quantizer, and size configs.
- Omni configs under `conf/asr/`.

Configs may still include example dataset/checkpoint paths, but README must
state that users should replace them with local manifests and model paths.
Machine-specific paths should not be presented as portable defaults.

## Data Flow

CAT tokenizer training keeps the current manifest-driven flow:

- Manifest lines are either `audio_path` or
  `audio_path<TAB>text<TAB>task`.
- `AudioTextDataset` loads audio, resamples, mono-mixes, crops or pads to the
  configured segment length, and optionally tokenizes text.
- `scripts/train_cat.py` runs CAT training:
  - Stage 1 trains the CAT generator with mel, VQ, and optional semantic loss.
  - Stage 2 resumes from a stage 1 checkpoint and adds discriminator,
    adversarial loss, and feature loss.
- The semantic head remains checkpointed separately under
  `semantic_head/{weights,optimizer,scheduler}.pth`.
- `pretokenize_cat_asr.py` encodes audio with a trained CAT checkpoint and
  writes pretokenized manifests for CAT-ASR/CAT-CTC.
- CAT-ASR and CAT-CTC scripts train downstream models from CAT token manifests.
- `infer_cat.py` remains the primary reconstruction/encoding smoke-test entry
  for CAT checkpoints.

## README

Rewrite README around the new repository identity:

- Introduce the repository as audio tokenizer training code.
- Explain that CAT is the primary supported training path.
- Mention that DAC remains as a model type for extension/reference, but the old
  Descript DAC weights/download/encode/decode workflow is not the active
  surface.
- Document installation with editable package install.
- Document directory layout.
- Document CAT stage 1 and stage 2 training commands.
- Document CAT inference/reconstruction smoke test.
- Document pretokenization and CAT-ASR/CAT-CTC training.
- Document expected manifest formats.
- Document tests and known local-resource requirements.

The README should not reference removed assets, official Descript DAC release
weights, or old `python -m dac` commands.

## Packaging

Update package metadata to match the new repository:

- Distribution name: `audio-tokenizer-train`.
- Import package: `audio_tokenizer`.
- Description: audio tokenizer training code with CAT as the primary workflow.
- Keep dependency declarations required by the retained CAT, DAC model type,
  and CAT-ASR/CAT-CTC workflows.

Generated egg-info from the old package should be removed from the repository.

## Tests

Remove tests for deleted surfaces:

- Old Descript DAC CLI tests.
- Original DAC baseline training tests.
- Omni ASR/CTC tests.

Keep and update tests for retained code:

- CAT-ASR tests.
- CAT-CTC tests.

Add or update lightweight import coverage:

- `import audio_tokenizer`
- `from audio_tokenizer.models.cat import CAT`
- `from audio_tokenizer.models.dac import DAC`

Verification after implementation should include:

- `python -m pytest tests/test_cat_ctc.py tests/test_cat_asr.py`
- The lightweight import test.

If short CAT training cannot be run because local data/GPU resources are not
available, that limitation should be reported explicitly instead of being
treated as a passing verification.

## Error Handling And Migration Risks

- All retained code must use `audio_tokenizer.*` imports.
- No `dac` import path should remain in retained code, scripts, tests, or README.
- Newly saved checkpoints should serialize under `audio_tokenizer.*`.
- Existing checkpoints saved under `dac.*` may fail to load because the project
  intentionally does not keep a compatibility layer.
- Removed scripts/configs must not be referenced by README or tests.
- CAT-ASR/CTC configs should not reference removed Omni modules or scripts.

## Scope Boundary

This cleanup intentionally does not introduce a tokenizer registry or plugin
system. The repository is organized so future tokenizer types can be added
under `audio_tokenizer/models/`, but the current implementation should avoid a
large configuration or training abstraction rewrite.
