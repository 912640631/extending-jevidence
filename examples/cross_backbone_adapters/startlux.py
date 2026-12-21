"""Reference adapter for StartLux-Decision-v1-9B (Qwen3.5-9B, pure causal attention, letter readout).

Frozen reference implementation used in cross-backbone validation (Table 4).
Requires upstream ``startlux_decision`` (CC-BY-NC-4.0, non-commercial) and a
local checkpoint directory containing ``decision_config.json``.
"""
from __future__ import annotations

import hashlib
import json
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


def _capture_full_layer_causal(layer_idx, attn, hidden_states, position_embeddings):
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
        t_len = q.shape[1]
        # Standard lower-triangular causal mask: j <= i
        allowed_mask = torch.tril(torch.ones((t_len, t_len), dtype=torch.bool, device=q.device))
        scaling = float(attn.scaling)
        ms, me = _CaptureState.mem_start, _CaptureState.mem_end

        a_probs = probs_rows(q, k, _CaptureState.a_positions, allowed_mask, scaling)
        a_mem = a_probs[..., ms:me].contiguous()
        q_mem = group_memory(q, k, _CaptureState.q_positions, allowed_mask, scaling, ms, me)
        c_mems = [
            group_memory(q, k, pos, allowed_mask, scaling, ms, me)
            for pos in _CaptureState.c_positions
        ]
        d_mem = group_memory(q, k, _CaptureState.d_positions, allowed_mask, scaling, ms, me)

        _CaptureState.layer_outputs[int(layer_idx)] = {
            "a_mem": a_mem.detach().cpu(),
            "q_mem": q_mem.detach().cpu(),
            "c_mems": [m.detach().cpu() for m in c_mems],
            "d_mem": d_mem.detach().cpu(),
        }


class StartLuxBackbone:
    """StartLux-Decision-v1-9B wrapper implementing BackboneProtocol."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str = "cuda:0",
        drop_visual: bool = True,
        decision_config_path: str | Path | None = None,
    ):
        from startlux_decision import jevfmt as J
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        self._jevfmt = J
        self.model_dir = require_model_dir(model_dir)
        self.device = torch.device(device)
        cfg_path = Path(decision_config_path) if decision_config_path is not None else (self.model_dir / "decision_config.json")
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"StartLux decision_config.json not found at {cfg_path}. "
                "Place it inside model_dir or pass decision_config_path=..."
            )
        self.dec_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.letter_ids = [int(x) for x in self.dec_cfg["letter_token_ids"]]
        self.temperature = float(self.dec_cfg["temperature_by_type"]["choice"])

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(self.model_dir),
            dtype=torch.bfloat16,
            device_map={"": self.device},
        )
        if drop_visual and hasattr(self.model.model, "visual"):
            self.model.model.visual = None
        self.model.eval()
        self.lm = self.model.model.language_model
        # Pre-slice letter lm_head weights: [26, hidden] float32 on device
        self.letter_weight = self.model.lm_head.weight[self.letter_ids].detach().float()
        self.letter_bias = (
            self.model.lm_head.bias[self.letter_ids].detach().float()
            if getattr(self.model.lm_head, "bias", None) is not None
            else None
        )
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
                        _capture_full_layer_causal(layer_i, attn_mod, hidden_states, position_embeddings)
                    return res

                return _wrapped

            attn.forward = _make_wrapped(idx, attn, original)
            attn._attr_capture_installed = True
        return full_layers, heads_per_layer

    def identity(self) -> dict[str, Any]:
        return {
            "resolved_model": "StartLux-Decision-v1-9B",
            "precision": "bf16",
            "template": "jev_render_v3",
            "attention_mask": "causal",
            "temperature": self.temperature,
            "config_sha256": hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((self.model_dir / "tokenizer.json").read_bytes()).hexdigest(),
        }

    def _build_row(self, req: AttributionRequest, state_override: str | None = None) -> tuple[dict[str, Any], list[str]]:
        keys = list(req.effective_option_keys)
        state = req.state if state_override is None else state_override
        spec = {
            "type": "choice",
            "instructions": req.question,
            "criteria": {k: text for k, text in zip(keys, req.options)},
        }
        row = self._jevfmt.from_systemone(state, spec, qid="q")
        return row, keys

    def _render_prompt_and_spans(self, req: AttributionRequest, state_override: str | None = None):
        row, keys = self._build_row(req, state_override=state_override)
        msgs, order = self._jevfmt.messages(row)
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]

        # Exact char spans inside `text`
        state_raw = row["state"] if row["state"].strip() else "(none)"
        ev_marker = "Evidence:\n"
        ev_idx = text.index(ev_marker)
        state_char_start = ev_idx + len(ev_marker)
        state_char_end = state_char_start + len(state_raw)

        q_marker = "\n\nQuestion: "
        q_idx = text.index(q_marker, state_char_end)
        q_char_start = q_idx + len(q_marker)
        q_str = row["instructions"].strip()
        q_char_end = q_char_start + len(q_str)

        opt_marker = "\nOptions:\n"
        opt_idx = text.index(opt_marker, q_char_end)
        opt_cursor = opt_idx + len(opt_marker)
        opt_lines = J.option_lines(row, order)
        opt_char_spans = []
        for line in opt_lines:
            pos = text.index(line, opt_cursor)
            opt_char_spans.append((pos, pos + len(line)))
            opt_cursor = pos + len(line)

        def _toks_in(ca: int, cb: int) -> list[int]:
            return [i for i, (a, b) in enumerate(offsets) if b > ca and a < cb]

        mem_toks = _toks_in(state_char_start, state_char_end) if row["state"].strip() else []
        if mem_toks:
            mem_start, mem_end = mem_toks[0], mem_toks[-1] + 1
        else:
            mem_start = mem_end = 0
        mem_offsets = offsets[mem_start:mem_end]
        mapping = build_token_mapping_from_offsets(
            req.state if state_override is None else state_override,
            mem_offsets,
            state_char_start=state_char_start,
            memory_start=mem_start,
            memory_length=mem_end - mem_start,
        )
        q_pos = _toks_in(q_char_start, q_char_end)
        c_pos = [_toks_in(ca, cb) for ca, cb in opt_char_spans]
        d_pos = len(input_ids) - 1
        a_pos = [max(0, d_pos - off) for off in range(A_POSITIONS)]
        return input_ids, keys, order, mapping, mem_start, mem_end, q_pos, c_pos, d_pos, a_pos

    def _run_lm_logits(self, input_ids: list[int], n_opts: int) -> np.ndarray:
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=True):
            out = self.lm(input_ids=ids_t, use_cache=False)
            last_h = out.last_hidden_state[0, -1]
            w = self.model.lm_head.weight[self.letter_ids[:n_opts]]
            logits = torch.matmul(w, last_h).float()
            if getattr(self.model.lm_head, "bias", None) is not None:
                logits = logits + self.model.lm_head.bias[self.letter_ids[:n_opts]].float()
        logits = logits / self.temperature
        return logits.detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def predict_logits(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        state_override: str | None = None,
    ) -> dict[str, Any]:
        req = normalize_request(request)
        row, keys = self._build_row(req, state_override=state_override)
        msgs, order = self._jevfmt.messages(row)
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        raw_logits = self._run_lm_logits(input_ids, len(order))
        m = float(np.max(raw_logits))
        probs_prompt = np.exp(raw_logits - m)
        probs_prompt = probs_prompt / float(np.sum(probs_prompt))
        key_to_idx = {k: i for i, k in enumerate(keys)}
        cand_order = [key_to_idx[k] for k in order]
        p_orig = np.zeros(len(keys), dtype=np.float64)
        for p_idx, o_idx in enumerate(cand_order):
            p_orig[o_idx] = float(probs_prompt[p_idx])
        pred_prompt = int(np.argmax(probs_prompt))
        return {
            "logits": raw_logits,
            "probs_prompt": probs_prompt,
            "p_final": p_orig,
            "candidate_order": cand_order,
            "predicted_prompt": pred_prompt,
            "predicted": int(cand_order[pred_prompt]),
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
        (
            input_ids,
            keys,
            order,
            mapping,
            mem_start,
            mem_end,
            q_pos,
            c_pos,
            d_pos,
            a_pos,
        ) = self._render_prompt_and_spans(req)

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
            raw_logits = self._run_lm_logits(input_ids, len(order))
            captured = dict(_CaptureState.layer_outputs)
        finally:
            _CaptureState.reset()

        m = float(np.max(raw_logits))
        probs_prompt = np.exp(raw_logits - m)
        probs_prompt = probs_prompt / float(np.sum(probs_prompt))
        key_to_idx = {k: i for i, k in enumerate(keys)}
        cand_order = [key_to_idx[k] for k in order]
        pred_prompt = int(np.argmax(probs_prompt))
        pred_orig = int(cand_order[pred_prompt])
        p_orig = np.zeros(len(keys), dtype=np.float64)
        for p_idx, o_idx in enumerate(cand_order):
            p_orig[o_idx] = float(probs_prompt[p_idx])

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
            predicted=pred_orig,
            predicted_prompt=pred_prompt,
            candidate_order=cand_order,
            option_keys=keys,
            logits=raw_logits,
            p_final=p_orig,
            mapping=mapping,
            a_tokens=a_tokens,
            c_tokens=c_tokens,
            a_unit=a_unit,
            c_unit=c_unit,
        )
