"""Frozen GS1-9B backbone wrapper with single-forward attention capture."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ..config import require_model_dir
from ..data.schema import AttributionRequest, normalize_request
from ..data.spans import TokenMapping
from ..features.decision import assemble_decision_features
from ..features.two_block import A_POSITIONS, FULL_LAYERS, HEADS_PER_LAYER, TOTAL_HEADS

ROW_CHUNK = 48
MASK_FLOOR = -1e30


@dataclass
class ForwardCapture:
    predicted: int
    predicted_prompt: int
    candidate_order: list[int]
    option_keys: list[str]
    logits: np.ndarray
    p_final: np.ndarray
    mapping: TokenMapping
    a_tokens: np.ndarray  # [16, T_mem, 128] float32
    c_tokens: np.ndarray  # [T_mem, 512] float32
    a_unit: np.ndarray | None = None
    c_unit: np.ndarray | None = None


class _CaptureState:
    active: bool = False
    layer_outputs: dict[int, dict[str, Any]] = {}
    mapping: Any = None
    units: tuple[tuple[int, int], ...] | None = None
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
        cls.mapping = None
        cls.units = None
        cls.mem_start = 0
        cls.mem_end = 0
        cls.a_positions = []
        cls.q_positions = []
        cls.c_positions = []
        cls.d_positions = []


def _probs_rows(q, k, rows, allowed_mask, scaling):
    if not rows:
        return None
    pos = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    qs = q[:, pos, :]
    logits = torch.einsum("hnd,htd->hnt", qs, k) * scaling
    allowed = allowed_mask[pos, :]
    logits = logits.masked_fill(~allowed[None], float("-inf"))
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def _group_memory(q, k, rows, allowed_mask, scaling, mem_start, mem_end):
    h = q.shape[0]
    t_mem = int(mem_end - mem_start)
    if not rows:
        return torch.zeros(h, t_mem, dtype=torch.float32, device=q.device)
    acc = None
    for begin in range(0, len(rows), ROW_CHUNK):
        chunk = rows[begin : begin + ROW_CHUNK]
        probs = _probs_rows(q, k, chunk, allowed_mask, scaling)
        memory = probs[..., mem_start:mem_end].sum(dim=1)
        acc = memory if acc is None else acc + memory
    return acc / float(len(rows))


def _capture_full_layer(layer_idx, attn, hidden_states, position_embeddings, attention_mask):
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

        if query_states.shape[0] != 1 or query_states.shape[2] != key_states.shape[2]:
            raise RuntimeError("Single-forward attention capture expects one unpadded row")
        q = query_states[0].float()
        k = repeat_kv(key_states, attn.num_key_value_groups)[0].float()
        t_len = q.shape[1]
        if attention_mask is None:
            raise RuntimeError("Full-attention capture requires an explicit attention_mask")
        mask = attention_mask
        if mask.ndim == 4:
            mask = mask[0, 0]
        elif mask.ndim == 3:
            mask = mask[0]
        if mask.shape != (t_len, t_len):
            raise RuntimeError(f"Unexpected attention mask shape {tuple(mask.shape)} for T={t_len}")
        allowed_mask = mask if mask.dtype == torch.bool else (mask > MASK_FLOOR)
        scaling = float(attn.scaling)
        ms, me = _CaptureState.mem_start, _CaptureState.mem_end

        a_probs = _probs_rows(q, k, _CaptureState.a_positions, allowed_mask, scaling)
        a_mem = a_probs[..., ms:me].contiguous()
        q_mem = _group_memory(q, k, _CaptureState.q_positions, allowed_mask, scaling, ms, me)
        c_mems = [
            _group_memory(q, k, pos, allowed_mask, scaling, ms, me)
            for pos in _CaptureState.c_positions
        ]
        d_mem = _group_memory(q, k, _CaptureState.d_positions, allowed_mask, scaling, ms, me)

        out: dict[str, Any] = {
            "a_mem": a_mem.detach().cpu(),
            "q_mem": q_mem.detach().cpu(),
            "c_mems": [m.detach().cpu() for m in c_mems],
            "d_mem": d_mem.detach().cpu(),
        }
        if _CaptureState.units:
            with torch.autocast(device_type=q.device.type, enabled=False):
                a_agg = _CaptureState.mapping.aggregate(a_mem, _CaptureState.units).float().permute(1, 2, 0).cpu()
                q_agg = _CaptureState.mapping.aggregate(q_mem, _CaptureState.units).float().cpu()
                c_agg = torch.stack(
                    [_CaptureState.mapping.aggregate(m, _CaptureState.units).float() for m in c_mems], dim=0
                ).cpu()
                d_agg = _CaptureState.mapping.aggregate(d_mem, _CaptureState.units).float().cpu()
            out.update({"a_agg": a_agg, "q_agg": q_agg, "c_agg": c_agg, "d_agg": d_agg})
        _CaptureState.layer_outputs[int(layer_idx)] = out


class GS1Backbone:
    """Frozen GS1-9B model wrapper for single-forward prediction & attention capture."""

    def __init__(self, model_dir: str | Path | None = None, *, device: str = "cuda:0", drop_visual: bool = True):
        self.model_dir = require_model_dir(model_dir)
        self.device = str(device)
        from gs1.model.modular_gs1 import GS1Model

        self.model = GS1Model.from_pretrained(str(self.model_dir), device=self.device)
        if drop_visual and hasattr(self.model, "visual"):
            self.model.visual = None
        self.model.eval()
        self.compiler = self.model.decision_compiler()
        self.full_layers = self._install_capture()

    def _install_capture(self) -> tuple[int, ...]:
        text = self.model.language_model
        full_layers = tuple(int(i) for i in text.full_layers)
        if full_layers != tuple(FULL_LAYERS):
            raise RuntimeError(f"Expected GS1-9B full layers {FULL_LAYERS}, got {full_layers}")
        for idx in full_layers:
            attn = text.layers[idx].self_attn
            if getattr(attn, "_attr_capture_installed", False):
                continue
            original = attn.forward

            def _make_wrapped(layer_i, attn_mod, orig_fn):
                def _wrapped(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    res = orig_fn(
                        hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                    if _CaptureState.active:
                        _capture_full_layer(layer_i, attn_mod, hidden_states, position_embeddings, attention_mask)
                    return res

                return _wrapped

            attn.forward = _make_wrapped(idx, attn, original)
            attn._attr_capture_installed = True
        return full_layers

    def identity(self) -> dict[str, Any]:
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        files = sorted(p for p in self.model_dir.iterdir() if p.is_file())
        manifest = {p.name: {"size": p.stat().st_size} for p in files}
        return {
            "resolved_model": "GS1-9B",
            "precision": "bf16",
            "template": "xml_decision",
            "config_sha256": hashlib.sha256((self.model_dir / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256((self.model_dir / "tokenizer.json").read_bytes()).hexdigest(),
            "files_sha256": hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "head_compute_dtype": cfg.get("head_compute_dtype"),
        }

    def _compile_request(self, req: AttributionRequest, state_override: str | None = None, *, with_offsets: bool = True):
        from gs1.model.schema import DecisionRequest

        keys = req.effective_option_keys
        payload = {
            "state": req.state if state_override is None else state_override,
            "model": "GS1-9B",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": req.question,
                    "criteria": {k: text for k, text in zip(keys, req.options)},
                }
            },
        }
        parsed = DecisionRequest.model_validate(payload)
        compiled = self.compiler.compile(parsed, with_offsets=with_offsets)
        return compiled, keys

    @torch.no_grad()
    def forward_capture(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        units: Sequence[tuple[int, int]] | None = None,
    ) -> ForwardCapture:
        from gs1.model.compiler import branch_logits
        from gs1.model.evidence.mapping import state_mapping_from_compiled

        req = normalize_request(request)
        compiled, keys = self._compile_request(req, with_offsets=True)
        branch = compiled.branches[0]
        state_mapping = state_mapping_from_compiled(compiled, req.state)
        state_len = len(compiled.state)

        q_start, q_end = branch.question_span
        q_pos = list(range(state_len + int(q_start), state_len + int(q_end)))
        c_pos = [list(range(state_len + int(a), state_len + int(b))) for a, b in branch.option_spans]
        d_pos = state_len + int(branch.decision_position)
        a_pos = [max(0, d_pos - offset) for offset in range(A_POSITIONS)]
        mem_start = int(branch.state_evidence_start)
        mem_end = state_len

        eff_units = tuple((int(a), int(b)) for a, b in (units if units is not None else (req.units or ())))
        _CaptureState.reset()
        _CaptureState.active = True
        _CaptureState.mapping = state_mapping
        _CaptureState.units = eff_units if eff_units else None
        _CaptureState.mem_start = mem_start
        _CaptureState.mem_end = mem_end
        _CaptureState.a_positions = a_pos
        _CaptureState.q_positions = q_pos
        _CaptureState.c_positions = c_pos
        _CaptureState.d_positions = [d_pos]

        pad = self.compiler.tokenizer.pad_token_id or 0
        dev_type = next(self.model.parameters()).device.type
        try:
            with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                logits_t = branch_logits(self.model, [(compiled.state, branch)], pad_token_id=pad)[0]
            probs_prompt = self.model.probabilities(logits_t).p_final.float().reshape(-1).cpu().numpy()
            raw_logits = logits_t.float().reshape(-1).cpu().numpy()
            captured = dict(_CaptureState.layer_outputs)
        finally:
            _CaptureState.reset()

        key_to_idx = {k: i for i, k in enumerate(keys)}
        prompt_keys = list(compiled.candidate_order["q"])
        cand_order = [key_to_idx[k] for k in prompt_keys]
        pred_prompt = int(np.argmax(probs_prompt))
        pred_orig = int(cand_order[pred_prompt])
        p_orig = np.zeros(len(keys), dtype=np.float64)
        for p_idx, o_idx in enumerate(cand_order):
            p_orig[o_idx] = float(probs_prompt[p_idx])

        mapping = TokenMapping.from_obj(state_mapping, req.state)
        mem_len = mem_end - mem_start
        valid_mask = np.zeros(mem_len, dtype=bool)
        if mapping.tokens:
            valid_mask[np.asarray(mapping.tokens, dtype=np.int64)] = True

        a_tokens = np.zeros((A_POSITIONS, mem_len, TOTAL_HEADS), dtype=np.float32)
        q_tok_parts, c_tok_parts, d_tok_parts = [], [], []
        for l_idx, li in enumerate(self.full_layers):
            cap = captured[li]
            a_arr = cap["a_mem"].permute(1, 2, 0).numpy()
            a_arr[:, ~valid_mask, :] = 0.0
            a_tokens[:, :, l_idx * HEADS_PER_LAYER : (l_idx + 1) * HEADS_PER_LAYER] = a_arr
            q_tok_parts.append(cap["q_mem"].permute(1, 0).numpy())
            c_tok_parts.append(np.stack([m.permute(1, 0).numpy() for m in cap["c_mems"]], axis=0))
            d_tok_parts.append(cap["d_mem"].permute(1, 0).numpy())

        q_tok = np.concatenate(q_tok_parts, axis=-1)
        c_tok = np.concatenate(c_tok_parts, axis=-1)
        d_tok = np.concatenate(d_tok_parts, axis=-1)
        c_tokens = assemble_decision_features(q_tok, c_tok, d_tok, pred_prompt)
        c_tokens[~valid_mask, :] = 0.0

        a_unit = None
        c_unit = None
        if eff_units:
            a_unit = np.concatenate([captured[li]["a_agg"].numpy() for li in self.full_layers], axis=-1)
            q_u = np.concatenate([captured[li]["q_agg"].permute(1, 0).numpy() for li in self.full_layers], axis=-1)
            c_u = np.concatenate([captured[li]["c_agg"].permute(0, 2, 1).numpy() for li in self.full_layers], axis=-1)
            d_u = np.concatenate([captured[li]["d_agg"].permute(1, 0).numpy() for li in self.full_layers], axis=-1)
            c_unit = assemble_decision_features(q_u, c_u, d_u, pred_prompt)

        return ForwardCapture(
            predicted=pred_orig,
            predicted_prompt=pred_prompt,
            candidate_order=cand_order,
            option_keys=list(keys),
            logits=raw_logits,
            p_final=p_orig,
            mapping=mapping,
            a_tokens=a_tokens,
            c_tokens=c_tokens,
            a_unit=a_unit,
            c_unit=c_unit,
        )

    @torch.no_grad()
    def forward_logits(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        state_override: str | None = None,
    ) -> dict[str, Any]:
        from gs1.model.compiler import branch_logits

        req = normalize_request(request)
        compiled, keys = self._compile_request(req, state_override=state_override, with_offsets=False)
        branch = compiled.branches[0]
        pad = self.compiler.tokenizer.pad_token_id or 0
        dev_type = next(self.model.parameters()).device.type
        with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            logits_t = branch_logits(self.model, [(compiled.state, branch)], pad_token_id=pad)[0]
        probs_prompt = self.model.probabilities(logits_t).p_final.float().reshape(-1).cpu().numpy()
        raw_logits = logits_t.float().reshape(-1).cpu().numpy()
        key_to_idx = {k: i for i, k in enumerate(keys)}
        cand_order = [key_to_idx[k] for k in compiled.candidate_order["q"]]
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
