import numpy as np

from attribution.adaptation.empty_policy import apply_empty_and_confidence_policy
from attribution.data.schema import AllowedRegion, normalize_request
from attribution.data.spans import TokenMapping
from attribution.decoding.windows import decode_windows


def _make_mapping(n_toks: int) -> tuple[str, TokenMapping]:
    # Each token is 2 chars: "a " repeated
    state = "".join(f"{chr(97 + (i % 26))} " for i in range(n_toks))
    mapping = TokenMapping(
        state=state,
        memory_length=n_toks,
        tokens=tuple(range(n_toks)),
        char_starts=tuple(2 * i for i in range(n_toks)),
        char_ends=tuple(2 * i + 2 for i in range(n_toks)),
    )
    return state, mapping


def test_single_and_multi3_dp_exactness():
    state, mapping = _make_mapping(40)
    allowed = [AllowedRegion(source="doc", span=(0, len(state)))]
    scores = np.zeros(40, dtype=np.float64)
    # Three separated peaks of width 3 each -> total budget 9
    scores[3:6] = 5.0
    scores[15:18] = 6.0
    scores[30:33] = 7.0

    segs_s, k_s, used_s = decode_windows(scores, mapping, allowed, decoder="single", budget=9)
    assert k_s == 9 and used_s == 9 and len(segs_s) == 1
    assert state[segs_s[0].span[0] : segs_s[0].span[1]] == segs_s[0].text

    segs_m, k_m, used_m = decode_windows(scores, mapping, allowed, decoder="multi3", budget=9)
    assert k_m == 9 and used_m == 9 and len(segs_m) == 3
    assert [(s.tokens[0], s.tokens[1]) for s in segs_m] == [(3, 5), (15, 17), (30, 32)]
    assert sum(s.score for s in segs_m) > segs_s[0].score
    for s in segs_m:
        assert state[s.span[0] : s.span[1]] == s.text


def test_multi3_respects_multisource_allowed_boundaries():
    state, mapping = _make_mapping(30)
    # Disallow tokens 0..4 and 14..15; allow two sources [10, 28) and [32, 60)
    allowed = [
        AllowedRegion(source="docA", span=(10, 28)),
        AllowedRegion(source="docB", span=(32, 60)),
    ]
    scores = np.zeros(30, dtype=np.float64)
    scores[0:4] = 100.0  # disallowed header must NEVER be cited
    scores[7:10] = 10.0  # inside docA
    scores[20:23] = 12.0  # inside docB

    segs, _, used = decode_windows(scores, mapping, allowed, decoder="multi3", budget=6)
    assert used == 6
    assert {s.source for s in segs} == {"docA", "docB"}
    for s in segs:
        assert s.tokens[0] >= 5
        assert state[s.span[0] : s.span[1]] == s.text


def test_empty_evidence_policies():
    req = normalize_request(
        {"state": "Some text.", "question": "Q?", "options": ["Yes", "Not mentioned in text."]}
    )
    segs_dummy = []
    from attribution.data.schema import Segment

    segs_dummy = [Segment("doc", (0, 9), "Some text", (0, 1), 1.0)]
    s_flag, st_flag, is_e = apply_empty_and_confidence_policy(req, 1, 0.9, segs_dummy, empty_policy="flag")
    assert is_e and st_flag == "insufficient_evidence" and len(s_flag) == 1
    s_abs, st_abs, _ = apply_empty_and_confidence_policy(req, 1, 0.9, segs_dummy, empty_policy="abstain")
    assert st_abs == "no_direct_evidence" and len(s_abs) == 0
    s_alw, st_alw, _ = apply_empty_and_confidence_policy(req, 1, 0.9, segs_dummy, empty_policy="always")
    assert st_alw == "supported" and len(s_alw) == 1
