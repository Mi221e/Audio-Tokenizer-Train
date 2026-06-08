"""
SemanticLLMHead — audio-to-text supervision head for CAT training.

Paper: MOSS-Audio-Tokenizer (arXiv:2602.10934), Section 3.2
  "We employ a 0.5B-parameter decoder-only LLM and condition it on the
   representations produced by CAT. … The audio-to-text tasks include
   automatic speech recognition (ASR), multi-speaker ASR, and audio captioning."

Architecture:
  audio_proj : Linear(audio_dim -> llm_hidden)
  llm        : Pre-trained decoder-only LM (default: Qwen2.5-0.5B)

Forward input sequence (per sample):
  [task_tag_tokens | audio_embeddings | text_tokens]

The LM is asked to predict text_tokens autoregressively; loss is computed only
over text positions.  For samples without text annotations (text_token_ids is
None), this module returns 0 loss.

All LLM parameters are kept trainable so that end-to-end joint optimisation
(encoder + quantizer + decoder + LLM) is possible as specified in the paper.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


# Task-type string constants (used as prompt prefixes)
TASK_ASR = "asr"
TASK_MULTI_SPEAKER_ASR = "multi_speaker_asr"
TASK_CAPTIONING = "captioning"

# Special tokens added to the LLM vocabulary for task tagging
TASK_SPECIAL_TOKENS = {
    TASK_ASR: "<|task_asr|>",
    TASK_MULTI_SPEAKER_ASR: "<|task_ms_asr|>",
    TASK_CAPTIONING: "<|task_caption|>",
}


class SemanticLLMHead(nn.Module):
    """Decoder-only LLM head for audio-to-text semantic alignment.

    Args:
        llm_name: HuggingFace model name/path for the LLM backbone.
            Defaults to "Qwen/Qwen2.5-0.5B".
        audio_dim: Dimension of the quantiser output fed as conditioning
            (i.e. CAT's ``encoder_hidden_states``).  Default: 768.
        max_audio_tokens: Hard upper bound on audio token length fed to the
            LLM (tokens are time-steps at 12.5 Hz).  Default: 1500 (= 2 min).
        freeze_llm: If True the LLM backbone weights are frozen; the paper
            keeps all parameters trainable for true end-to-end optimisation.
    """

    def __init__(
        self,
        llm_name: str = "Qwen/Qwen2.5-0.5B",
        audio_dim: int = 768,
        max_audio_tokens: int = 1500,
        freeze_llm: bool = False,
    ):
        super().__init__()

        if not HF_AVAILABLE:
            raise ImportError(
                "transformers is required for SemanticLLMHead. "
                "Install with: pip install transformers"
            )

        self.llm_name = llm_name
        self.audio_dim = audio_dim
        self.max_audio_tokens = max_audio_tokens

        # ---------------------------------------------------------------
        # Load LLM (lazy: only downloads weights on first call if not cached)
        # ---------------------------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)

        # Add task-specific special tokens
        new_tokens = list(TASK_SPECIAL_TOKENS.values())
        self.tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name, trust_remote_code=True
        )
        # Resize embeddings to account for newly added special tokens
        self.llm.resize_token_embeddings(len(self.tokenizer))

        if freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False

        llm_hidden = self.llm.config.hidden_size

        # ---------------------------------------------------------------
        # Linear projection: audio_dim -> llm_hidden
        # ---------------------------------------------------------------
        self.audio_proj = nn.Linear(audio_dim, llm_hidden, bias=False)

        # Task-tag token IDs (cached after first call)
        self._task_token_ids: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_task_token_id(self, task: str) -> int:
        if task not in self._task_token_ids:
            token_str = TASK_SPECIAL_TOKENS[task]
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            if tid == self.tokenizer.unk_token_id:
                raise ValueError(f"Task token {token_str!r} not found in tokenizer vocabulary.")
            self._task_token_ids[task] = tid
        return self._task_token_ids[task]

    def get_llm_embeddings(self) -> nn.Embedding:
        """Return the LLM input embedding table."""
        # Compatible with Qwen2 / GPT2 / LLaMA naming conventions
        model = self.llm
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            return model.model.embed_tokens
        if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
            return model.transformer.wte
        raise AttributeError(
            f"Cannot find embedding table in {type(model).__name__}. "
            "Please subclass SemanticLLMHead and override get_llm_embeddings()."
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        audio_hidden_states: torch.Tensor,
        text_token_ids: Optional[torch.Tensor],
        task: str = TASK_ASR,
        audio_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the cross-entropy semantic loss.

        Args:
            audio_hidden_states: (B, audio_dim, T_audio) — quantiser output
                from CAT's ``encoder_hidden_states``.  Shape is channel-first.
            text_token_ids: (B, L_text) long tensor of target text token IDs,
                or None if this batch has no text annotation (returns 0 loss).
            task: One of TASK_ASR, TASK_MULTI_SPEAKER_ASR, TASK_CAPTIONING.
            audio_lengths: (B,) number of valid audio time-steps per sample.
                If None, all T_audio frames are used.

        Returns:
            Scalar cross-entropy loss averaged over valid (text) positions.
        """
        if text_token_ids is None:
            return audio_hidden_states.new_zeros(1).squeeze()

        device = audio_hidden_states.device
        B = audio_hidden_states.shape[0]

        # ── 1. Project audio to LLM hidden size ──────────────────────
        # (B, audio_dim, T) -> (B, T, audio_dim) -> (B, T, llm_hidden)
        audio_emb = audio_hidden_states.transpose(1, 2)  # (B, T, audio_dim)

        # Clamp to max_audio_tokens
        T_audio = min(audio_emb.shape[1], self.max_audio_tokens)
        audio_emb = audio_emb[:, :T_audio, :]            # (B, T_audio, audio_dim)
        audio_emb = self.audio_proj(audio_emb)            # (B, T_audio, llm_hidden)

        # ── 2. Build task tag token embedding ────────────────────────
        tag_id = self._get_task_token_id(task)
        tag_ids = torch.full((B, 1), tag_id, dtype=torch.long, device=device)
        emb_table = self.get_llm_embeddings()
        tag_emb = emb_table(tag_ids)                      # (B, 1, llm_hidden)

        # ── 3. Build text embeddings ──────────────────────────────────
        # text_token_ids: (B, L_text), possibly left-padded
        text_emb = emb_table(text_token_ids)              # (B, L_text, llm_hidden)

        # ── 4. Concatenate: [tag | audio | text] ─────────────────────
        # Shape: (B, 1 + T_audio + L_text, llm_hidden)
        inputs_embeds = torch.cat([tag_emb, audio_emb, text_emb], dim=1)

        # ── 5. Build attention mask ───────────────────────────────────
        # All positions are attended to (no padding within this concat).
        # A more robust implementation should handle variable audio lengths.
        seq_len = inputs_embeds.shape[1]
        attention_mask = torch.ones(B, seq_len, dtype=torch.long, device=device)

        # For variable-length audio, mask out the padded frames
        if audio_lengths is not None:
            for b in range(B):
                valid = int(audio_lengths[b].item())
                valid = min(valid, T_audio)
                # tag(1) + audio(T_audio) positions; mask beyond valid
                attention_mask[b, 1 + valid : 1 + T_audio] = 0

        # ── 6. Run LLM forward ────────────────────────────────────────
        # Qwen2 (and most modern LLMs) are loaded in BFloat16 by default,
        # while the CAT encoder runs in Float32.  Cast to the LLM's dtype
        # before the forward pass to avoid a dtype mismatch error.
        llm_dtype = next(self.llm.parameters()).dtype
        inputs_embeds = inputs_embeds.to(llm_dtype)
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        logits = outputs.logits  # (B, seq_len, vocab_size)

        # ── 7. Compute cross-entropy over text positions only ─────────
        # The text predictions start at position (1 + T_audio):
        # position i predicts token at position i+1
        text_start = 1 + T_audio          # offset of first text token in logits
        L_text = text_token_ids.shape[1]

        # Logits for text positions: (B, L_text, vocab_size)
        # We use logits[text_start - 1 : text_start - 1 + L_text] to predict
        # text_token_ids[0 : L_text]
        pred_logits = logits[:, text_start - 1 : text_start - 1 + L_text, :]

        # Flatten for cross-entropy.  Cast logits back to float32 so the loss
        # computation is numerically stable regardless of LLM dtype (bf16/fp16).
        loss = F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.shape[-1]).float(),
            text_token_ids.reshape(-1),
            ignore_index=self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else -100,
        )
        return loss

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def transcribe(
        self,
        audio_hidden_states: torch.Tensor,
        task: str = TASK_ASR,
        max_new_tokens: int = 200,
    ) -> list[str]:
        """Greedy-decode text from audio hidden states.

        Args:
            audio_hidden_states: (1, audio_dim, T) or (B, audio_dim, T).
            task: Task type string.
            max_new_tokens: Maximum generation length.

        Returns:
            List of decoded strings, one per batch element.
        """
        device = audio_hidden_states.device
        B = audio_hidden_states.shape[0]
        T_audio = min(audio_hidden_states.shape[2], self.max_audio_tokens)

        audio_emb = audio_hidden_states.transpose(1, 2)[:, :T_audio]
        audio_emb = self.audio_proj(audio_emb)

        tag_id = self._get_task_token_id(task)
        tag_ids = torch.full((B, 1), tag_id, dtype=torch.long, device=device)
        emb_table = self.get_llm_embeddings()
        tag_emb = emb_table(tag_ids)

        inputs_embeds = torch.cat([tag_emb, audio_emb], dim=1)
        inputs_embeds = inputs_embeds.to(next(self.llm.parameters()).dtype)

        # Use the LLM's generate method with inputs_embeds
        eos_id = self.tokenizer.eos_token_id
        generated = self.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=eos_id,
        )
        # Decode only the newly generated part
        prefix_len = inputs_embeds.shape[1]
        results = []
        for b in range(B):
            tokens = generated[b][prefix_len:]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            results.append(text)
        return results
