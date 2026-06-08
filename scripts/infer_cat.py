"""
CAT Inference Script — encode / decode / reconstruct / transcribe audio using a trained CAT checkpoint.

Supported modes:
  encode      : audio file  ->  discrete codes (.npy)
  decode      : codes .npy  ->  reconstructed audio (.wav)
  reconstruct : audio file  ->  reconstructed audio (.wav)  [encode + decode in one step]
  transcribe  : audio file  ->  text transcript (.txt)      [CAT encoder + SemanticLLMHead]

Usage examples:
  # Reconstruct (encode + decode) — quickest sanity check
  python scripts/infer_cat.py reconstruct \
      --checkpoint /data1/models/arc_audio_tokenizer/cat_base_continue_s2/latest \
      --input  /path/to/audio.wav \
      --output /path/to/recon.wav

  # Encode only  -> saves codes as .npy  (shape: [n_codebooks, T_tokens])
  python scripts/infer_cat.py encode \
      --checkpoint runs/cat_arabic_s1/best \
      --input  /path/to/audio.wav \
      --output /path/to/codes.npy \
      --n_quantizers 8

  # Decode codes -> audio
  python scripts/infer_cat.py decode \
      --checkpoint runs/cat_arabic_s1/best \
      --input  /path/to/codes.npy \
      --output /path/to/recon.wav

  # Transcribe audio to text using the jointly-trained SemanticLLMHead
  python scripts/infer_cat.py transcribe \
      --checkpoint runs/cat_base_s1/best \
      --input  /path/to/speech.wav \
      --output /path/to/transcript.txt \
      --task   asr \
      --chunk_duration 3.0
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

if TYPE_CHECKING:
    from audio_tokenizer.models.cat import CAT
    from audio_tokenizer.semantic.llm_head import SemanticLLMHead


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_model(checkpoint_dir: str, device: str) -> "CAT":
    """Load a CAT model from a save_to_folder checkpoint."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from audio_tokenizer.models.cat import CAT

    ckpt_dir = Path(checkpoint_dir)

    # audiotools BaseModel.load_from_folder expects the *root* save folder
    # (e.g. ".../best"), and it will append "/cat" internally.
    # If user passes ".../best/cat", normalize back to ".../best".
    load_root = ckpt_dir
    if ckpt_dir.name == "cat" and (ckpt_dir / "weights.pth").exists():
        load_root = ckpt_dir.parent
    elif not (ckpt_dir / "cat").exists() and (ckpt_dir / "weights.pth").exists():
        # Keep compatibility in case checkpoint_dir itself is already model folder.
        load_root = ckpt_dir.parent

    # PyTorch >=2.6 defaults torch.load(weights_only=True), which can break
    # older/full checkpoints saved by audiotools with extra pickled metadata.
    # This checkpoint is user-provided and trusted in local workflow.
    model, _ = CAT.load_from_folder(
        str(load_root),
        map_location="cuda" if device == "cuda" else "cpu",
        # map_location="cpu",
        weights_only=False,
    )
    model = model.to(device).eval()
    print(f"Loaded CAT from {ckpt_dir}  (sr={model.sample_rate} Hz)")
    return model


def load_semantic_head(
    checkpoint_dir: str,
    device: str,
    llm_name: Optional[str] = None,
    llm_audio_dim: Optional[int] = None,
) -> "SemanticLLMHead":
    """Load a trained SemanticLLMHead from a CAT checkpoint directory.

    The function first looks for ``semantic_head/config.json`` written by the
    training script to reconstruct the head automatically.  If the config is
    absent, ``llm_name`` and ``llm_audio_dim`` must be supplied explicitly.

    Args:
        checkpoint_dir: Same checkpoint root passed to ``load_model()``
            (e.g. ``runs/cat_base/best``).
        device: Target device string (``"cuda"`` or ``"cpu"``).
        llm_name: HuggingFace model name for the LLM backbone.  Taken from
            ``config.json`` when available; required otherwise.
        llm_audio_dim: Dimension of the CAT encoder output fed to the head.
            Inferred from ``audio_proj.weight`` when ``config.json`` is absent.

    Returns:
        SemanticLLMHead in eval mode on ``device``.
    """
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from audio_tokenizer.semantic.llm_head import SemanticLLMHead

    ckpt_dir = Path(checkpoint_dir)
    # Normalise to root dir (same logic as load_model)
    load_root = ckpt_dir
    if ckpt_dir.name == "cat" and (ckpt_dir / "weights.pth").exists():
        load_root = ckpt_dir.parent
    elif not (ckpt_dir / "cat").exists() and (ckpt_dir / "weights.pth").exists():
        load_root = ckpt_dir.parent

    sem_dir = load_root / "semantic_head"
    weights_path = sem_dir / "weights.pth"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"No SemanticLLMHead weights found at {weights_path}.\n"
            "Ensure the model was trained with use_semantic=true and that\n"
            "the checkpoint contains a semantic_head/ directory."
        )

    # ── Resolve llm_name and audio_dim ────────────────────────────────────
    config_path = sem_dir / "config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        llm_name = llm_name or cfg.get("llm_name")
        llm_audio_dim = llm_audio_dim or cfg.get("audio_dim")
        print(f"Loaded semantic head config from {config_path}")
    else:
        # Fallback: infer audio_dim from the projection weight shape
        state_tmp = torch.load(weights_path, map_location="cpu", weights_only=False)
        if llm_audio_dim is None and "audio_proj.weight" in state_tmp:
            llm_audio_dim = state_tmp["audio_proj.weight"].shape[1]
            print(f"[INFO] Inferred llm_audio_dim={llm_audio_dim} from audio_proj weight shape")
        if not llm_name:
            raise ValueError(
                "Could not find semantic_head/config.json in the checkpoint. "
                "Please pass --llm_name explicitly."
            )

    print(f"Building SemanticLLMHead: llm={llm_name!r}, audio_dim={llm_audio_dim}")
    head = SemanticLLMHead(llm_name=llm_name, audio_dim=llm_audio_dim)
    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    head.load_state_dict(state)
    head = head.to(device).eval()
    print(f"Loaded SemanticLLMHead from {weights_path}")
    return head


def load_audio(path: str, target_sr: int, device: str) -> torch.Tensor:
    """Load audio to (1, 1, T) float32 tensor at target_sr."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)            # (C, T)
    except Exception:
        import torchaudio
        wav, sr = torchaudio.load(path)           # (C, T)

    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)           # mono

    if sr != target_sr:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    return wav.unsqueeze(0).to(device)            # (1, 1, T)


def save_audio(wav: torch.Tensor, path: str, sr: int):
    """Save (1, 1, T) or (1, T) tensor as a WAV file."""
    wav = wav.squeeze().detach().cpu().float()    # (T,)
    peak = wav.abs().max().item() if wav.numel() > 0 else 0.0
    if peak > 1.0:
        # Avoid hard clipping when writing WAV; keep relative dynamics.
        wav = wav / (peak + 1e-8)
        print(f"[WARN] Peak {peak:.4f} > 1.0, normalized before saving.")

    wav = wav.numpy()
    import soundfile as sf
    # Use float subtype to preserve model output fidelity.
    sf.write(path, wav, sr, subtype="FLOAT")
    print(f"Saved audio -> {path}")


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------

def encode(args):
    model = load_model(args.checkpoint, args.device)
    audio = load_audio(args.input, model.sample_rate, args.device)

    n_q = args.n_quantizers or model.n_codebooks
    print(f"Encoding with {n_q} codebooks …")

    # Process in chunks to avoid OOM on long audio
    chunk_samples = int(args.chunk_duration * model.sample_rate)
    # Round up to nearest downsample_rate multiple
    chunk_samples = math.ceil(chunk_samples / model.downsample_rate) * model.downsample_rate

    T = audio.shape[-1]
    all_codes = []

    with torch.no_grad():
        for start in range(0, T, chunk_samples):
            chunk = audio[:, :, start : start + chunk_samples]
            chunk_padded = model.preprocess(chunk, model.sample_rate)
            z, codes, _, _, _ = model.encode(chunk_padded, n_quantizers=n_q)
            all_codes.append(codes[0].cpu())      # (n_q, T_tok)

    codes_np = torch.cat(all_codes, dim=-1).numpy()   # (n_q, T_total)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {"sample_rate": model.sample_rate,
            "downsample_rate": model.downsample_rate,
            "n_quantizers": n_q,
            "original_length": T}
    np.save(str(out_path), {"codes": codes_np, "meta": meta})
    print(f"Saved codes {codes_np.shape} -> {out_path}")
    return codes_np


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------

def decode(args):
    model = load_model(args.checkpoint, args.device)

    data = np.load(args.input, allow_pickle=True)[()]
    codes_np = data["codes"]                     # (n_q, T_tok)
    meta = data.get("meta", {})
    orig_len = meta.get("original_length", None)

    print(f"Decoding codes {codes_np.shape} …")
    codes = torch.from_numpy(codes_np).long().unsqueeze(0).to(args.device)
    # codes: (1, n_q, T_tok) — standard (B, N, T) format

    with torch.no_grad():
        z = model.quantizer.from_codes(codes)    # (1, D, T_tok)
        audio = model.decode(z)                  # (1, 1, T)

    if orig_len is not None:
        audio = audio[:, :, :orig_len]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(audio, str(out_path), model.sample_rate)


# ---------------------------------------------------------------------------
# reconstruct (encode + decode in one step)
# ---------------------------------------------------------------------------

def reconstruct(args):
    model = load_model(args.checkpoint, args.device)
    audio = load_audio(args.input, model.sample_rate, args.device)

    n_q = args.n_quantizers or model.n_codebooks
    print(f"Reconstructing with {n_q} codebooks …")

    chunk_samples = int(args.chunk_duration * model.sample_rate)
    chunk_samples = math.ceil(chunk_samples / model.downsample_rate) * model.downsample_rate

    T = audio.shape[-1]
    recon_chunks = []

    with torch.no_grad():
        for start in range(0, T, chunk_samples):
            chunk = audio[:, :, start : start + chunk_samples]
            out = model(chunk, model.sample_rate, n_quantizers=n_q)
            recon_chunks.append(out["audio"].cpu())

    recon = torch.cat(recon_chunks, dim=-1)[:, :, :T]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(recon, str(out_path), model.sample_rate)

    # Compute quick SNR
    ref = audio.cpu().squeeze()
    rec = recon.squeeze()
    min_len = min(ref.shape[-1], rec.shape[-1])
    noise_power = ((ref[:min_len] - rec[:min_len]) ** 2).mean()
    signal_power = (ref[:min_len] ** 2).mean()
    snr = 10 * torch.log10(signal_power / (noise_power + 1e-8))
    print(f"SNR: {snr.item():.2f} dB  (higher is better)")


# ---------------------------------------------------------------------------
# transcribe  (CAT encoder -> SemanticLLMHead -> text)
# ---------------------------------------------------------------------------

def transcribe(args):
    """Transcribe / caption audio using the jointly trained SemanticLLMHead.

    The pipeline avoids running the CAT *decoder* (saves ~50 % compute):
      audio  ->  CAT.preprocess + CAT.encode  ->  encoder_hidden_states
             ->  SemanticLLMHead.transcribe   ->  text
    """
    model = load_model(args.checkpoint, args.device)
    head = load_semantic_head(
        args.checkpoint,
        args.device,
        llm_name=args.llm_name or None,
        llm_audio_dim=args.llm_audio_dim or None,
    )

    audio = load_audio(args.input, model.sample_rate, args.device)

    # Chunk to avoid exceeding the LLM's max_audio_tokens (default 1500 frames
    # = ~120 s at 12.5 Hz), and to mirror the training segment length.
    chunk_samples = int(args.chunk_duration * model.sample_rate)
    chunk_samples = math.ceil(chunk_samples / model.downsample_rate) * model.downsample_rate

    T = audio.shape[-1]
    chunk_texts = []

    print(
        f"Transcribing {T / model.sample_rate:.1f}s audio in "
        f"{math.ceil(T / chunk_samples)} chunk(s) "
        f"(task={args.task!r}, chunk={args.chunk_duration}s) …"
    )

    with torch.no_grad():
        for start in range(0, T, chunk_samples):
            chunk = audio[:, :, start : start + chunk_samples]
            chunk_padded = model.preprocess(chunk, model.sample_rate)
            # encode() returns (z, codes, latents, commitment, codebook)
            # z is the quantized continuous representation == encoder_hidden_states
            z, *_ = model.encode(chunk_padded)          # (1, D, T_tokens)
            texts = head.transcribe(
                z, task=args.task, max_new_tokens=args.max_new_tokens
            )
            chunk_texts.extend(texts)
            print(f"  chunk {start // chunk_samples + 1}: {texts[0]!r}")

    transcription = " ".join(chunk_texts)
    print(f"\n=== Transcription ===\n{transcription}\n")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(transcription, encoding="utf-8")
        print(f"Saved transcript -> {args.output}")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="CAT inference")
    sub = p.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint",   required=True, help="Path to checkpoint folder (e.g. runs/cat_arabic_s1/best)")
    common.add_argument("--input",        required=True, help="Input file")
    common.add_argument("--output",       required=True, help="Output file")
    common.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--n_quantizers", type=int, default=None, help="Number of RVQ layers (default: all)")
    common.add_argument("--chunk_duration", type=float, default=10.0, help="Processing chunk length in seconds")

    sub.add_parser("encode",      parents=[common])
    sub.add_parser("decode",      parents=[common])
    sub.add_parser("reconstruct", parents=[common])

    # ── transcribe sub-command ────────────────────────────────────────────
    trans_common = argparse.ArgumentParser(add_help=False)
    trans_common.add_argument(
        "--checkpoint", required=True,
        help="Path to checkpoint folder (e.g. runs/cat_base/best)",
    )
    trans_common.add_argument(
        "--input", required=True, help="Input audio file (.wav / .flac / .mp3 …)",
    )
    trans_common.add_argument(
        "--output", default=None,
        help="Output text file (.txt).  If omitted, transcript is only printed.",
    )
    trans_common.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    trans_common.add_argument(
        "--task",
        choices=["asr", "multi_speaker_asr", "captioning"],
        default="asr",
        help="Semantic task type (default: asr).",
    )
    trans_common.add_argument(
        "--chunk_duration", type=float, default=3.0,
        help=(
            "Audio is split into non-overlapping chunks of this length (seconds) "
            "before being fed to the LLM.  Match your training segment_duration "
            "for best results (default: 3.0)."
        ),
    )
    trans_common.add_argument(
        "--max_new_tokens", type=int, default=200,
        help="Maximum number of tokens to generate per chunk (default: 200).",
    )
    trans_common.add_argument(
        "--llm_name", default=None,
        help=(
            "HuggingFace model name for the LLM backbone.  Loaded automatically "
            "from semantic_head/config.json when available; required otherwise."
        ),
    )
    trans_common.add_argument(
        "--llm_audio_dim", type=int, default=None,
        help=(
            "CAT encoder output dimension fed to the semantic head.  Inferred "
            "from checkpoint weights when omitted."
        ),
    )
    sub.add_parser("transcribe", parents=[trans_common])

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.mode == "encode":
        encode(args)
    elif args.mode == "decode":
        decode(args)
    elif args.mode == "reconstruct":
        reconstruct(args)
    elif args.mode == "transcribe":
        transcribe(args)
