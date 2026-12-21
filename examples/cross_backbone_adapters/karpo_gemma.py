"""Reference adapter for karpo-decision-12B (Gemma 4 12B, 40 sliding + 8 bidirectional full layers).

Frozen reference implementation used in cross-backbone validation (Table 4).
Requires ``karpo-decision`` (Apache-2.0) and a local checkpoint directory.
"""
from __future__ import annotations

import base64
import hashlib
import sys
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


class KarpoGemmaBackbone:
    """karpo-decision-12B wrapper implementing BackboneProtocol."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str = "cuda:0",
    ):
        sys.modules.setdefault("pybase64", base64)
        from karpo_decision.decider import Decider as KarpoDecider
        from karpo_decision.families.gemma import triton_attention
        from karpo_decision.protocol import options as karpo_options
        from karpo_decision.templates import DEFAULT_INSTRUCTIONS

        self._karpo_options = karpo_options
        self._default_instructions = DEFAULT_INSTRUCTIONS
        self.model_dir = require_model_dir(model_dir)
        self.device = str(device)
        self.decider = KarpoDecider.from_pretrained(str(self.model_dir), device=self.device)
        # Use Triton bidirectional global attention kernel (matches exact MATH SDPA to ~1e-9, linear memory)
        self.decider.model.global_attend = triton_attention.attend
        self.tokenizer = self.decider.ckpt.processor.tokenizer
        self.temperature = float(self.decider.config.temperatures["choice"])
        self.full_layers, self.heads_per_layer = self._install_capture()
        self.total_heads = int(len(self.full_layers) * self.heads_per_layer)

    def _install_capture(self) -> tuple[tuple[int, ...], int]:
        packed = self.decider.model
        full_layers = tuple(i for i, t in enumerate(packed.types) if t == "full_attention")
        first_attn = packed.lm.layers[full_layers[0]].self_attn
        heads_per_layer = int(first_attn.config.num_attention_heads)

        if not getattr(packed, "_attr_capture_installed", False):
            orig_attention = packed.attention

            def _wrapped_attention(attn, x, cos, sin, p):
                out = orig_attention(attn, x, cos, sin, p)
                if _CaptureState.active and not attn.is_sliding:
                    with torch.no_grad():
                        query = packed._q(attn, x, cos, sin)  # [1, T, Hq, D]
                        key, _ = packed._kv(attn, x, cos, sin)  # [1, T, Hkv, D]
                        hq = query.shape[2]
                        hkv = key.shape[2]
                        if hkv != hq:
                            key = key.repeat_interleave(hq // hkv, dim=2)
                        q = query[0].transpose(0, 1).float()  # [Hq, T, D]
                        k = key[0].transpose(0, 1).float()    # [Hq, T, D]
                        scaling = float(attn.scaling)
                        ms, me = _CaptureState.mem_start, _CaptureState.mem_end

                        a_probs = probs_rows(q, k, _CaptureState.a_positions, None, scaling)
                        a_mem = a_probs[..., ms:me].contiguous()
                        q_mem = group_memory(q, k, _CaptureState.q_positions, None, scaling, ms, me)
                        c_mems = [
                            group_memory(q, k, pos, None, scaling, ms, me)
                            for pos in _CaptureState.c_positions
                        ]
                        d_mem = group_memory(q, k, _CaptureState.d_positions, None, scaling, ms, me)
                        _CaptureState.layer_outputs[int(attn.layer_idx)] = {
                            "a_mem": a_mem.detach().cpu(),
                            "q_mem": q_mem.detach().cpu(),
                            "c_mems": [m.detach().cpu() for m in c_mems],
                            "d_mem": d_mem.detach().cpu(),
                        }
                return out

            orig_last = packed.last_layer_at_markers

            def _wrapped_last(layer, h, cos, sin, p):
                out = orig_last(layer, h, cos, sin, p)
                if _CaptureState.active:
                    attn = layer.self_attn
                    with torch.no_grad():
                        x = packed.norm_input(layer.input_layernorm, h)
                        query = packed._q(attn, x, cos, sin)
                        key, _ = packed._kv(attn, x, cos, sin)
                        hq, hkv = query.shape[2], key.shape[2]
                        if hkv != hq:
                            key = key.repeat_interleave(hq // hkv, dim=2)
                        q = query[0].transpose(0, 1).float()
                        k_t = key[0].transpose(0, 1).float()
                        scaling = float(attn.scaling)
                        ms, me = _CaptureState.mem_start, _CaptureState.mem_end
                        a_probs = probs_rows(q, k_t, _CaptureState.a_positions, None, scaling)
                        a_mem = a_probs[..., ms:me].contiguous()
                        q_mem = group_memory(q, k_t, _CaptureState.q_positions, None, scaling, ms, me)
                        c_mems = [
                            group_memory(q, k_t, pos, None, scaling, ms, me)
                            for pos in _CaptureState.c_positions
                        ]
                        d_mem = group_memory(q, k_t, _CaptureState.d_positions, None, scaling, ms, me)
                        _CaptureState.layer_outputs[int(attn.layer_idx)] = {
                            "a_mem": a_mem.detach().cpu(),
                            "q_mem": q_mem.detach().cpu(),
                            "c_mems": [m.detach().cpu() for m in c_mems],
                            "d_mem": d_mem.detach().cpu(),
                        }
                return out

            packed.attention = _wrapped_attention
            packed.last_layer_at_markers = _wrapped_last
            packed._attr_capture_installed = True
        return full_layers, heads_per_layer

    def identity(self) -> dict[str, Any]:
        return {
            "resolved_model": "karpo-decision-12B",
            "precision": "bf16",
            "template": "karpo-blocks-v1",
            "attention_mask": "bidirectional_global",
            "temperature": self.temperature,
            "config_sha256": hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((self.model_dir / "tokenizer.json").read_bytes()).hexdigest(),
        }

    def _to_karpo_request(self, req: AttributionRequest, state_override: str | None = None) -> tuple[dict[str, Any], list[str]]:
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
        payload, keys = self._to_karpo_request(req, state_override=state_override)
        encoded = self.decider.plan(payload)[0]
        layout = self.decider.encoder.blocks
        state_str = payload["state"]

        # Exact memory span from BlockLayout
        mem_start, mem_end = int(encoded.state_span[0]), int(encoded.state_span[1])
        # Build TokenMapping from tokenizer offsets on state_str alone
        st_enc = self.tokenizer(state_str, add_special_tokens=False, return_offsets_mapping=True)
        offsets = st_enc["offset_mapping"]
        if len(offsets) != (mem_end - mem_start):
            raise RuntimeError(
                f"karpo state offset length mismatch: {len(offsets)} vs {mem_end - mem_start}"
            )
        mapping = build_token_mapping_from_offsets(
            state_str,
            offsets,
            state_char_start=0,
            memory_start=mem_start,
            memory_length=mem_end - mem_start,
        )

        # Branch spans (strictly after Context: -> branch Question: and Options:)
        q_dict = payload["questions"]["q"]
        q_text = q_dict.get("instructions") or self._default_instructions
        _, opt_texts = self._karpo_options(q_dict)

        cursor = mem_end
        cursor += len(layout.question)
        q_toks = layout.text(q_text, None)
        q_pos = list(range(cursor, cursor + len(q_toks)))
        cursor += len(q_toks) + len(layout.options)

        c_pos: list[list[int]] = []
        for opt_t in opt_texts:
            opt_len = (
                len(layout.open)
                + 1
                + len(layout.close)
                + len(layout.text(opt_t, None))
                + len(layout.newline)
            )
            c_pos.append(list(range(cursor, cursor + opt_len)))
            cursor += opt_len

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
        payload, keys = self._to_karpo_request(req, state_override=state_override)
        encoded = self.decider.plan(payload)[0]
        self.decider.model.prune_last = True
        raw_t = self.decider.logits([encoded])[0][0]
        scaled_logits = (raw_t.float().numpy().astype(np.float64)) / self.temperature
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
        prev_prune = self.decider.model.prune_last
        self.decider.model.prune_last = True
        try:
            raw_t = self.decider.logits([encoded])[0][0]
            captured = dict(_CaptureState.layer_outputs)
        finally:
            self.decider.model.prune_last = prev_prune
            _CaptureState.reset()

        scaled_logits = (raw_t.float().numpy().astype(np.float64)) / self.temperature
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
