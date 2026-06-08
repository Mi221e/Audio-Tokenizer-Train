"""
Causal Transformer components for CAT (Causal Audio Tokenizer with Transformer).

Architecture reference: MOSS-Audio-Tokenizer (arXiv:2602.10934)
  - Encoder: 4 stages of (PatchedPretransform + ProjectedTransformer)
  - Patch sizes: [240, 2, 2, 2] giving 12.5 Hz token rate from 24 kHz audio
  - All Transformer blocks are strictly causal with RoPE positional embedding
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------

def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    offset: torch.Tensor,
    max_period: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding to q and k.

    Args:
        q: (B, H, T, D)
        k: (B, H, T, D)
        offset: (B,) starting position index for each batch element
        max_period: RoPE base period
    Returns:
        Rotated q, k with same shapes.
    """
    B, H, T, D = q.shape
    assert D % 2 == 0, f"RoPE requires even head_dim, got D={D}"

    half = D // 2
    ds = torch.arange(half, device=q.device, dtype=torch.float32)
    freqs = torch.exp(ds * (-math.log(max_period) * 2.0 / D))  # (half,)

    # positions: (B, T)
    pos = offset.float().unsqueeze(1) + torch.arange(T, device=q.device, dtype=torch.float32).unsqueeze(0)
    # angles: (B, T, half)
    angles = pos.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)
    cos_ = torch.cos(angles)  # (B, T, half)
    sin_ = torch.sin(angles)

    # broadcast to (B, H, T, half)
    cos_ = cos_.unsqueeze(1)
    sin_ = sin_.unsqueeze(1)

    def rotate(x):
        # Official MOSS rotates adjacent even/odd dimension pairs, not
        # first-half/second-half pairs.
        x_dtype = x.dtype
        dims = x.shape[:-1]
        x = x.view(*dims, half, 2)
        x_real = x[..., 0].float()
        x_imag = x[..., 1].float()
        out_real = x_real * cos_ - x_imag * sin_
        out_imag = x_real * sin_ + x_imag * cos_
        return torch.stack(
            [out_real.to(x_dtype), out_imag.to(x_dtype)],
            dim=-1,
        ).view(*dims, D)

    return rotate(q), rotate(k)


# ---------------------------------------------------------------------------
# Layer Scale
# ---------------------------------------------------------------------------

class LayerScale(nn.Module):
    """Learnable per-channel scale initialised to a small value."""

    def __init__(self, channels: int, init: float = 1e-2):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        return x * self.scale


# ---------------------------------------------------------------------------
# Causal Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional sliding-window context.

    Args:
        d_model: Total embedding dimension.
        num_heads: Number of attention heads.
        context: If not None, limits attention to the last `context` tokens
                 (sliding window). Used for streaming / long sequences.
        max_period: RoPE base period.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        context: Optional[int] = None,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.context = context
        self.max_period = max_period

        self.in_projs = nn.ModuleList([nn.Linear(d_model, 3 * d_model, bias=False)])
        self.out_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C)
        Returns:
            (B, T, C)
        """
        B, T, C = x.shape
        qkv = self.in_projs[0](x)  # (B, T, 3C)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, C)

        # Reshape to (B, H, T, D)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE (positions start at 0 for full-sequence training)
        offset = torch.zeros(B, device=x.device, dtype=torch.long)
        q, k = apply_rope(q, k, offset, max_period=self.max_period)

        # Build causal attention bias
        if self.context is not None:
            # Sliding-window causal mask: attend only to last `context` tokens
            # positions: query pos i can attend to key pos j if 0 <= i-j < context
            q_pos = torch.arange(T, device=x.device).unsqueeze(1)  # (T, 1)
            k_pos = torch.arange(T, device=x.device).unsqueeze(0)  # (1, T)
            delta = q_pos - k_pos  # (T, T)
            mask = (delta >= 0) & (delta < self.context)           # (T, T)
        else:
            mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()

        # Convert bool mask to float bias for scaled_dot_product_attention
        attn_bias = torch.zeros(T, T, device=x.device, dtype=q.dtype)
        attn_bias.masked_fill_(~mask, float("-inf"))
        attn_bias = attn_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
        x = x.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_projs[0](x)


# ---------------------------------------------------------------------------
# Single Transformer Block
# ---------------------------------------------------------------------------

class CausalTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with layer scale.

    Pre-norm formula:
        x = x + LayerScale(Attn(LayerNorm(x)))
        x = x + LayerScale(FFN(LayerNorm(x)))
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        context: Optional[int] = None,
        layer_scale: float = 1e-2,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.self_attn = CausalSelfAttention(d_model, num_heads, context, max_period)
        self.layer_scale_1 = LayerScale(d_model, init=layer_scale)

        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False)
        self.activation = F.gelu
        self.layer_scale_2 = LayerScale(d_model, init=layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale_1(self.self_attn(self.norm1(x)))
        x = x + self.layer_scale_2(self.linear2(self.activation(self.linear1(self.norm2(x)))))
        return x


# ---------------------------------------------------------------------------
# Causal Transformer (stack of blocks)
# ---------------------------------------------------------------------------

class CausalTransformer(nn.Module):
    """Stack of `num_layers` CausalTransformerBlocks.

    Args:
        d_model: Model hidden dimension.
        num_heads: Number of attention heads.
        num_layers: Number of transformer blocks.
        dim_feedforward: FFN expansion dimension.
        context: Optional sliding-window context length (tokens).
        layer_scale: Initial value for LayerScale parameters.
        max_period: RoPE base period.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        context: Optional[int] = None,
        layer_scale: float = 1e-2,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            CausalTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                context=context,
                layer_scale=layer_scale,
                max_period=max_period,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x: (B, T, d_model)  Returns: (B, T, d_model)"""
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Projected Transformer (with channel-first I/O)
# ---------------------------------------------------------------------------

class ProjectedTransformer(nn.Module):
    """Transformer stage with linear input/output projections.

    Bridges the channel-first (B, C, T) layout used by the encoder/decoder
    and the sequence-first (B, T, D) layout expected by the Transformer.

    Args:
        input_dimension: Input channel count.
        output_dimension: Output channel count.
        d_model: Internal transformer hidden dimension.
        num_heads: Number of attention heads.
        num_layers: Number of transformer blocks.
        dim_feedforward: FFN hidden dimension.
        context: Sliding-window context length (tokens).
        layer_scale: LayerScale init value.
        max_period: RoPE base period.
    """

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        context: Optional[int] = None,
        layer_scale: float = 1e-2,
        max_period: float = 10_000.0,
        # Accept extra kwargs from config (module_type, causal, norm, etc.)
        **kwargs,
    ):
        super().__init__()
        self.downsample_ratio: int = 1  # no temporal change in this module

        self.input_proj = (
            nn.Linear(input_dimension, d_model, bias=False)
            if d_model != input_dimension
            else nn.Identity()
        )
        self.transformer = CausalTransformer(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            context=context,
            layer_scale=layer_scale,
            max_period=max_period,
        )
        self.output_proj = (
            nn.Linear(d_model, output_dimension, bias=False)
            if d_model != output_dimension
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x: (B, C, T)  Returns: (B, C', T)"""
        x = x.transpose(1, 2)       # (B, T, C)
        x = self.input_proj(x)      # (B, T, d_model)
        x = self.transformer(x)     # (B, T, d_model)
        x = self.output_proj(x)     # (B, T, C')
        return x.transpose(1, 2)    # (B, C', T)


# ---------------------------------------------------------------------------
# Patched Pretransform (no learnable parameters)
# ---------------------------------------------------------------------------

class PatchedPretransform(nn.Module):
    """Patch-based downsampling (encoder) or upsampling (decoder).

    Downsampling (is_downsample=True):
        (B, C, T) -> (B, C * patch_size, T // patch_size)

    Upsampling (is_downsample=False):
        (B, C, T) -> (B, C // patch_size, T * patch_size)

    No learnable parameters. Equivalent to a reshape + permute.
    """

    def __init__(self, patch_size: int, is_downsample: bool, **kwargs):
        super().__init__()
        self.patch_size = patch_size
        self.is_downsample = is_downsample
        self.downsample_ratio: int = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_downsample:
            return self._encode(x)
        else:
            return self._decode(x)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C*h, T//h)"""
        B, C, T = x.shape
        h = self.patch_size
        assert T % h == 0, (
            f"PatchedPretransform(downsample): T={T} must be divisible by patch_size={h}"
        )
        # Reshape: group h consecutive time steps, merge into channel dim
        x = x.reshape(B, C, T // h, h)          # (B, C, T/h, h)
        x = x.permute(0, 1, 3, 2)               # (B, C, h, T/h)
        x = x.reshape(B, C * h, T // h)         # (B, C*h, T/h)
        return x

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C*h, T) -> (B, C, T*h)"""
        B, Ch, T = x.shape
        h = self.patch_size
        assert Ch % h == 0, (
            f"PatchedPretransform(upsample): channels={Ch} must be divisible by patch_size={h}"
        )
        C = Ch // h
        x = x.reshape(B, C, h, T)               # (B, C, h, T)
        x = x.permute(0, 1, 3, 2)               # (B, C, T, h)
        x = x.reshape(B, C, T * h)              # (B, C, T*h)
        return x


# ---------------------------------------------------------------------------
# Factory helpers used by CAT model builder
# ---------------------------------------------------------------------------

def build_encoder_stage(kwargs: dict, context: int) -> nn.Module:
    """Build one encoder stage from a config dict."""
    kwargs = dict(kwargs)
    module_type = kwargs.pop("module_type")
    if module_type == "PatchedPretransform":
        return PatchedPretransform(is_downsample=True, **kwargs)
    elif module_type == "Transformer":
        return ProjectedTransformer(context=context, **kwargs)
    else:
        raise ValueError(f"Unknown encoder module_type: {module_type}")


def build_decoder_stage(kwargs: dict, context: int) -> nn.Module:
    """Build one decoder stage from a config dict."""
    kwargs = dict(kwargs)
    module_type = kwargs.pop("module_type")
    if module_type == "PatchedPretransform":
        return PatchedPretransform(is_downsample=False, **kwargs)
    elif module_type == "Transformer":
        return ProjectedTransformer(context=context, **kwargs)
    else:
        raise ValueError(f"Unknown decoder module_type: {module_type}")
