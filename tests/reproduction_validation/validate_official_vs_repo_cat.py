#!/usr/bin/env python3
"""Validate this repo's CAT implementation against the official HF checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from audio_tokenizer.hf_moss import load_hf_moss_model
from audio_tokenizer.models.cat import CAT


MODEL_DIR = Path("/data2/dataarc/chenmingzhen/TTS_models/MOSS-Audio-Tokenizer")
REPORT_PATH = Path(__file__).with_name("official_vs_repo_cat_validation.json")


def map_official_key(key: str) -> str:
    return (
        key.replace(".self_attn.in_projs.0.weight", ".attn.qkv_proj.weight")
        .replace(".self_attn.out_projs.0.weight", ".attn.out_proj.weight")
        .replace(".linear1.weight", ".ff.0.weight")
        .replace(".linear2.weight", ".ff.2.weight")
        .replace(".layer_scale_1.scale", ".ls1.scale")
        .replace(".layer_scale_2.scale", ".ls2.scale")
        .replace(".parametrizations.weight.original0", ".weight_g")
        .replace(".parametrizations.weight.original1", ".weight_v")
    )


def load_official_safetensors(model_dir: Path) -> dict[str, torch.Tensor]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(model_dir / shard, device="cpu"))
    return state


def tensor_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float | list[int]]:
    diff = (a.detach().cpu().float() - b.detach().cpu().float()).abs()
    return {
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "mae": float(diff.mean().item()),
        "max_abs": float(diff.max().item()),
        "rmse": float(torch.sqrt((diff * diff).mean()).item()),
    }


def main() -> None:
    torch.manual_seed(0)
    device = "cpu"

    official_state = load_official_safetensors(MODEL_DIR)
    repo_model = CAT.from_config_file(MODEL_DIR).to(device).eval()
    repo_state = repo_model.state_dict()

    direct = repo_model.load_state_dict(official_state, strict=False)
    mapped_state = {map_official_key(k): v for k, v in official_state.items()}

    mapped_missing = sorted(set(repo_state) - set(mapped_state))
    mapped_extra = sorted(set(mapped_state) - set(repo_state))
    mapped_shape_mismatches = sorted(
        {
            key: {
                "repo": list(repo_state[key].shape),
                "official_mapped": list(mapped_state[key].shape),
            }
            for key in set(repo_state) & set(mapped_state)
            if repo_state[key].shape != mapped_state[key].shape
        }.items()
    )

    mapped_load_status = "not_attempted"
    mapped_load_error = ""
    if not mapped_missing and not mapped_extra and not mapped_shape_mismatches:
        try:
            repo_model.load_state_dict(mapped_state, strict=True)
            mapped_load_status = "passed"
        except Exception as exc:  # pragma: no cover - validation artifact
            mapped_load_status = "failed"
            mapped_load_error = repr(exc)

    output_validation: dict[str, object] = {"status": "blocked"}
    if mapped_load_status == "passed":
        official_model = load_hf_moss_model(MODEL_DIR, device=device).eval()
        # Exactly one final tokenizer frame. This keeps CPU validation practical.
        audio = torch.linspace(-0.5, 0.5, steps=1920, dtype=torch.float32).view(1, 1, -1)

        with torch.inference_mode():
            official_encoded = official_model.encode(
                audio,
                return_dict=True,
                chunk_duration=None,
            )
            repo_zq, repo_codes, _, _, _ = repo_model.encode(audio)
            official_codes = official_encoded.audio_codes
            official_codes_repo_layout = official_codes.permute(1, 0, 2).contiguous()

            official_recon = official_model.decode(
                official_codes,
                return_dict=True,
                chunk_duration=None,
            ).audio
            repo_recon_from_repo_codes = repo_model.decode(repo_zq)
            repo_zq_from_official_codes = repo_model.quantizer.from_codes(
                official_codes_repo_layout
            )
            repo_recon_from_official_codes = repo_model.decode(repo_zq_from_official_codes)

        code_mismatches = (repo_codes.cpu() != official_codes_repo_layout.cpu()).sum().item()
        code_total = repo_codes.numel()
        output_validation = {
            "status": "passed" if code_mismatches == 0 else "failed",
            "input_shape": list(audio.shape),
            "official_codes_shape": list(official_codes.shape),
            "repo_codes_shape": list(repo_codes.shape),
            "code_equal": code_mismatches == 0,
            "code_mismatches": int(code_mismatches),
            "code_total": int(code_total),
            "code_mismatch_rate": float(code_mismatches / code_total),
            "encoder_hidden_stats": tensor_stats(
                official_encoded.encoder_hidden_states, repo_model._run_encoder(audio)
            ),
            "recon_from_own_codes_stats": tensor_stats(
                official_recon[..., : repo_recon_from_repo_codes.shape[-1]],
                repo_recon_from_repo_codes,
            ),
            "recon_from_official_codes_stats": tensor_stats(
                official_recon[..., : repo_recon_from_official_codes.shape[-1]],
                repo_recon_from_official_codes,
            ),
        }

    exact_key_matches = sorted(set(repo_state) & set(official_state))
    exact_key_and_shape_matches = [
        key for key in exact_key_matches if repo_state[key].shape == official_state[key].shape
    ]

    report = {
        "official_model_dir": str(MODEL_DIR),
        "repo_model_class": "audio_tokenizer.models.cat.CAT",
        "repo_model_construction": "CAT.from_config_file(official_model_dir)",
        "validation_steps": {
            "1_load_official_weights": {
                "status": "passed_with_key_mapping"
                if mapped_load_status == "passed"
                else "failed",
                "native_strict_load_status": "failed",
                "native_strict_load_reason": (
                    "Official HF safetensors use different module names, so direct "
                    "strict loading into this repo's CAT state_dict is not possible."
                ),
                "native_missing_key_count": len(direct.missing_keys),
                "native_unexpected_key_count": len(direct.unexpected_keys),
                "mapped_strict_load_status": mapped_load_status,
                "mapped_strict_load_error": mapped_load_error,
            },
            "2_parameter_name_and_shape_alignment": {
                "status": "passed_with_key_mapping"
                if not mapped_missing and not mapped_extra and not mapped_shape_mismatches
                else "failed",
                "official_key_count": len(official_state),
                "repo_key_count": len(repo_state),
                "exact_key_matches": len(exact_key_matches),
                "exact_key_and_shape_matches": len(exact_key_and_shape_matches),
                "mapped_key_count": len(mapped_state),
                "mapped_missing_key_count": len(mapped_missing),
                "mapped_extra_key_count": len(mapped_extra),
                "mapped_shape_mismatch_count": len(mapped_shape_mismatches),
                "mapping_rules": [
                    "self_attn.in_projs.0.weight -> attn.qkv_proj.weight",
                    "self_attn.out_projs.0.weight -> attn.out_proj.weight",
                    "linear1.weight -> ff.0.weight",
                    "linear2.weight -> ff.2.weight",
                    "layer_scale_1.scale -> ls1.scale",
                    "layer_scale_2.scale -> ls2.scale",
                    "parametrizations.weight.original0 -> weight_g",
                    "parametrizations.weight.original1 -> weight_v",
                ],
            },
            "3_same_input_output_consistency": output_validation,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["validation_steps"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
