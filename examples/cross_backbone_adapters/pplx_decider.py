"""Reference adapter for pplx-decider-flash-v1.3 (Qwen3.5-4B, non-causal full attention, 255-way readout).

Frozen reference implementation used in cross-backbone validation (Table 4 & Table 5).
Requires upstream ``pplx_decider`` (Apache-2.0) and a local checkpoint directory.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from attribution.backbones.base import ForwardCapture
from attribution.backbones.capture_utils import (
    aggregate_capture_to_units,
    build_token_mapping_from_offsets,
    group_memory,
    probs_rows,
)
from attribution.config import require_model_dir
from attribution.data.schema import AttributionRequest, default_line_units, normalize_request
from attribution.features.decision import assemble_decision_features
from attribution.features.two_block import A_POSITIONS


class _CaptureState:
    active: bool = False
    layer_outputs: dict[int, dict[str, Any]] = {}
    mem_start: int = 0
    mem_end: int = 0
    a_positions: list[int] = []
    q_positions: list[int] = []
    c_positions: list[list[int]] = []
    d_positions: list[int] = []

    @classmethod
    def reset(cls) -> None:
        cls.active = False
        cls.layer_outputs = {}
        cls.mem_start = 0
        cls.mem_end = 0
        cls.a_positions = []
        cls.q_positions = []
        cls.c_positions = []
        cls.d_positions = []


def _capture_full_layer_noncausal(layer_idx, attn, hidden_states, position_embeddings):
    if not _CaptureState.active:
        return
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

    head_dim = attn.head_dim
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, head_dim)
    with torch.no_grad():
        with torch.autocast(device_type=hidden_states.device.type, dtype=torch.bfloat16, enabled=True):
            query_full, _gate = torch.chunk(
                attn.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2), 2, dim=-1
            )
            query_states = attn.q_norm(query_full.view(hidden_shape)).transpose(1, 2)
            key_states = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        q = query_states[0].float()
        k = repeat_kv(key_states, attn.num_key_value_groups)[0].float()
        scaling = float(attn.scaling)
        ms, me = _CaptureState.mem_start, _CaptureState.mem_end

        # Global non-causal full attention (single unpadded sequence): allowed_mask = None (all True)
        a_probs = probs_rows(q, k, _CaptureState.a_positions, None, scaling)
        a_mem = a_probs[..., ms:me].contiguous()
        q_mem = group_memory(q, k, _CaptureState.q_positions, None, scaling, ms, me)
        c_mems = [
            group_memory(q, k, pos, None, scaling, ms, me)
            for pos in _CaptureState.c_positions
        ]
        d_mem = group_memory(q, k, _CaptureState.d_positions, None, scaling, ms, me)

        _CaptureState.layer_outputs[int(layer_idx)] = {
            "a_mem": a_mem.detach().cpu(),
            "q_mem": q_mem.detach().cpu(),
            "c_mems": [m.detach().cpu() for m in c_mems],
            "d_mem": d_mem.detach().cpu(),
        }


class PplxDeciderBackbone:
    """pplx-decider-flash-v1.3 wrapper implementing BackboneProtocol + locate-span helper."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str = "cuda:0",
        drop_visual: bool = True,
    ):
        from pplx_decider import Decider as PplxDecider
        from pplx_decider.protocol import DEFAULT_INSTRUCTIONS, options as pplx_options

        self._pplx_options = pplx_options
        self._default_instructions = DEFAULT_INSTRUCTIONS
        self.model_dir = require_model_dir(model_dir)
        self.device = str(device)
        self.decider = PplxDecider.from_pretrained(str(self.model_dir), device=self.device, mode="separate")
        if drop_visual and hasattr(self.decider.backbone, "visual"):
            self.decider.backbone.visual = None
        self.lm = self.decider.backbone.language_model
        self.tokenizer = self.decider.processor.tokenizer
        self.full_layers, self.heads_per_layer = self._install_capture()
        self.total_heads = int(len(self.full_layers) * self.heads_per_layer)

    def _install_capture(self) -> tuple[tuple[int, ...], int]:
        layer_types = list(self.lm.config.layer_types)
        full_layers = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
        heads_per_layer = int(self.lm.config.num_attention_heads)
        for idx in full_layers:
            attn = self.lm.layers[idx].self_attn
            if getattr(attn, "_attr_capture_installed", False):
                continue
            original = attn.forward

            def _make_wrapped(layer_i, attn_mod, orig_fn):
                def _wrapped(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
                    res = orig_fn(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                    if _CaptureState.active:
                        _capture_full_layer_noncausal(layer_i, attn_mod, hidden_states, position_embeddings)
                    return res

                return _wrapped

            attn.forward = _make_wrapped(idx, attn, original)
            attn._attr_capture_installed = True
        return full_layers, heads_per_layer

    def identity(self) -> dict[str, Any]:
        return {
            "resolved_model": "pplx-decider-flash-v1.3",
            "precision": "bf16",
            "template": "joint-chunked-readout-v1",
            "attention_mask": "noncausal_full",
            "config_sha256": hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((self.model_dir / "tokenizer.json").read_bytes()).hexdigest(),
        }

    def _to_pplx_request(self, req: AttributionRequest, state_override: str | None = None) -> tuple[dict[str, Any], list[str]]:
        keys = list(req.effective_option_keys)
        state = req.state if state_override is None else state_override
        payload = {
            "state": state,
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": req.question,
                    "criteria": {k: text for k, text in zip(keys, req.options)},
                }
            },
        }
        return payload, keys

    def _encode_and_spans(self, req: AttributionRequest, state_override: str | None = None):
        payload, keys = self._to_pplx_request(req, state_override=state_override)
        enc = self.decider.encoder
        encoded = enc.plan(payload, self.decider.max_length, mode="separate")[0]
        state_str = payload["state"]

        # Context offsets: context_text ends right after State:\n + escaped(state)
        ctx_text = enc.context_text(payload)
        ctx_enc = self.tokenizer(ctx_text, add_special_tokens=False, return_offsets_mapping=True)
        ctx_offsets = ctx_enc["offset_mapping"]
        marker_str = "State:\n"
        st_idx = ctx_text.index(marker_str)
        state_char_start = st_idx + len(marker_str)
        state_char_end = state_char_start + len(state_str)

        mem_toks = [i for i, (a, b) in enumerate(ctx_offsets) if b > state_char_start and a < state_char_end]
        if mem_toks:
            mem_start, mem_end = mem_toks[0], mem_toks[-1] + 1
        else:
            mem_start = mem_end = 0
        mapping = build_token_mapping_from_offsets(
            state_str,
            ctx_offsets[mem_start:mem_end],
            state_char_start=state_char_start,
            memory_start=mem_start,
            memory_length=mem_end - mem_start,
        )

        # Question chunk offsets
        q_dict = payload["questions"]["q"]
        q_text = enc.question_text(q_dict)
        q_enc = self.tokenizer(q_text, add_special_tokens=False, return_offsets_mapping=True)
        q_offsets = q_enc["offset_mapping"]
        q_offset_tok = int(encoded.context_length)

        instructions = enc._text(q_dict.get("instructions") or self._default_instructions)
        q_char_start = len("Question:\n")
        q_char_end = q_char_start + len(instructions)

        opt_marker = "\nOptions:\n"
        opt_cursor = q_text.index(opt_marker, q_char_end) + len(opt_marker)
        _, descriptions = self._pplx_options(q_dict)
        opt_char_spans = []
        for code, desc in zip(enc.codes, descriptions, strict=False):
            line = f"{code}: {enc._text(desc)}"
            pos = q_text.index(line, opt_cursor)
            opt_char_spans.append((pos, pos + len(line)))
            opt_cursor = pos + len(line)

        def _q_toks_in(ca: int, cb: int) -> list[int]:
            return [q_offset_tok + i for i, (a, b) in enumerate(q_offsets) if b > ca and a < cb]

        q_pos = _q_toks_in(q_char_start, q_char_end)
        c_pos = [_q_toks_in(ca, cb) for ca, cb in opt_char_spans]
        d_pos = int(encoded.markers[0].item())
        a_pos = [max(0, d_pos - off) for off in range(A_POSITIONS)]
        return encoded, keys, mapping, mem_start, mem_end, q_pos, c_pos, d_pos, a_pos

    @torch.no_grad()
    def predict_logits(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        state_override: str | None = None,
    ) -> dict[str, Any]:
        req = normalize_request(request)
        payload, keys = self._to_pplx_request(req, state_override=state_override)
        encoded = self.decider.encoder.plan(payload, self.decider.max_length, mode="separate")[0]
        rows = self.decider.reference_logits([encoded])[0]
        raw_logits = np.asarray(rows[0][: len(keys)], dtype=np.float64)
        scaled_logits = raw_logits / float(self.decider.temperature)
        m = float(np.max(scaled_logits))
        probs_prompt = np.exp(scaled_logits - m)
        probs_prompt = probs_prompt / float(np.sum(probs_prompt))
        cand_order = list(range(len(keys)))
        pred_prompt = int(np.argmax(probs_prompt))
        return {
            "logits": scaled_logits,
            "probs_prompt": probs_prompt,
            "p_final": probs_prompt.copy(),
            "candidate_order": cand_order,
            "predicted_prompt": pred_prompt,
            "predicted": pred_prompt,
        }

    forward_logits = predict_logits

    @torch.no_grad()
    def forward_capture(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        units: Sequence[tuple[int, int]] | None = None,
        with_units: bool = False,
    ) -> ForwardCapture:
        req = normalize_request(request)
        encoded, keys, mapping, mem_start, mem_end, q_pos, c_pos, d_pos, a_pos = self._encode_and_spans(req)
        if units is not None:
            raw_units = units
        elif with_units:
            raw_units = req.units if req.units is not None else default_line_units(req.state)
        else:
            raw_units = req.units or ()
        eff_units = tuple((int(a), int(b)) for a, b in raw_units)

        _CaptureState.reset()
        _CaptureState.active = True
        _CaptureState.mem_start = mem_start
        _CaptureState.mem_end = mem_end
        _CaptureState.a_positions = a_pos
        _CaptureState.q_positions = q_pos
        _CaptureState.c_positions = c_pos
        _CaptureState.d_positions = [d_pos]
        try:
            rows = self.decider.reference_logits([encoded])[0]
            captured = dict(_CaptureState.layer_outputs)
        finally:
            _CaptureState.reset()

        raw_logits = np.asarray(rows[0][: len(keys)], dtype=np.float64)
        scaled_logits = raw_logits / float(self.decider.temperature)
        m = float(np.max(scaled_logits))
        probs_prompt = np.exp(scaled_logits - m)
        probs_prompt = probs_prompt / float(np.sum(probs_prompt))
        cand_order = list(range(len(keys)))
        pred_prompt = int(np.argmax(probs_prompt))

        mem_len = mem_end - mem_start
        valid_mask = np.zeros(mem_len, dtype=bool)
        if mapping.tokens:
            valid_mask[np.asarray(mapping.tokens, dtype=np.int64)] = True

        a_tokens = np.zeros((A_POSITIONS, mem_len, self.total_heads), dtype=np.float32)
        q_parts, c_parts, d_parts = [], [], []
        for l_idx, li in enumerate(self.full_layers):
            cap = captured[li]
            a_arr = cap["a_mem"].permute(1, 2, 0).numpy()
            a_arr[:, ~valid_mask, :] = 0.0
            a_tokens[:, :, l_idx * self.heads_per_layer : (l_idx + 1) * self.heads_per_layer] = a_arr
            q_parts.append(cap["q_mem"].permute(1, 0).numpy())
            c_parts.append(np.stack([mm.permute(1, 0).numpy() for mm in cap["c_mems"]], axis=0))
            d_parts.append(cap["d_mem"].permute(1, 0).numpy())

        q_tok = np.concatenate(q_parts, axis=-1)
        c_tok = np.concatenate(c_parts, axis=-1)
        d_tok = np.concatenate(d_parts, axis=-1)
        c_tokens = assemble_decision_features(q_tok, c_tok, d_tok, pred_prompt)
        c_tokens[~valid_mask, :] = 0.0

        a_unit = c_unit = None
        if eff_units:
            a_unit, c_unit = aggregate_capture_to_units(mapping, a_tokens, c_tokens, eff_units)

        return ForwardCapture(
            predicted=pred_prompt,
            predicted_prompt=pred_prompt,
            candidate_order=cand_order,
            option_keys=keys,
            logits=scaled_logits,
            p_final=probs_prompt.copy(),
            mapping=mapping,
            a_tokens=a_tokens,
            c_tokens=c_tokens,
            a_unit=a_unit,
            c_unit=c_unit,
        )

    def ensure_locate_adapter(self) -> None:
        if getattr(self.decider, "locate", None) is None:
            from pplx_decider.locate import LocateAdapter

            self.decider.locate = LocateAdapter(
                self.decider,
                self.decider.checkpoint / "locate-span",
                verify_base=False,
            )

    @torch.no_grad()
    def locate_spans(self, state: str, instructions: str) -> list[dict[str, Any]]:
        """Run native locate-span adapter (separate forward pass, LoRA + SpanHead)."""
        self.ensure_locate_adapter()
        out = self.decider.decide(
            {
                "state": state,
                "questions": {
                    "loc": {
                        "type": "locate",
                        "instructions": instructions,
                    }
                },
            }
        )
        return list(out["answers"]["loc"]["spans"])
