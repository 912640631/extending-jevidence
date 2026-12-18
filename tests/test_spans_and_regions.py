import numpy as np

from attribution.data.schema import AllowedRegion, default_line_units, normalize_request
from attribution.data.spans import StateSpans, TokenMapping
from attribution.decoding.regions import build_token_runs, is_restricted_scope, merge_token_ranges


def test_state_spans_xml_escaping_roundtrip():
    state = "a < b & c > d"
    # Escaped: "a &lt; b &amp; c &gt; d"
    widths = {"&": 5, "<": 4, ">": 4}
    body_start = 10
    offsets = []
    cur = body_start
    for ch in state:
        w = widths.get(ch, 1)
        offsets.append((cur, cur + w))
        cur += w
    sp = StateSpans(state, body_start, offsets)
    t0, t1 = sp.token_span(2, 7)  # "< b &"
    a, b = sp.char_span(t0, t1)
    assert state[a:b] == "< b &"


def test_token_mapping_overlap_aggregation():
    state = "abcd efgh"
    mapping = TokenMapping(
        state=state,
        memory_length=3,
        tokens=(0, 1, 2),
        char_starts=(0, 3, 6),
        char_ends=(3, 6, 9),
    )
    # Token 1 spans [3, 6) -> overlaps unit0 [0, 4) by 1/3 and unit1 [5, 9) by 1/3
    scores = np.array([1.0, 3.0, 2.0])
    agg = mapping.aggregate_overlap_sum(scores, [(0, 4), (5, 9)])
    assert np.allclose(agg, [2.0, 3.0])


def test_allowed_regions_never_merge_sources():
    state = "CTX: ignore. SourceA text. SourceB text."
    req = normalize_request(
        {
            "state": state,
            "question": "q?",
            "options": ["yes", "no"],
            "allowed": [
                {"source": "srcA", "span": [13, 26]},
                {"source": "srcB", "span": [27, 40]},
            ],
        }
    )
    assert is_restricted_scope(req.allowed, len(state))
    # 1 token per character for simple test
    mapping = TokenMapping(
        state=state,
        memory_length=len(state),
        tokens=tuple(range(len(state))),
        char_starts=tuple(range(len(state))),
        char_ends=tuple(range(1, len(state) + 1)),
    )
    runs = build_token_runs(mapping, req.allowed, scoped=True)
    assert [r.source for r in runs] == ["srcA", "srcB"]
    assert all(int(t) >= 13 for r in runs for t in r.tokens)
    assert merge_token_ranges([(5, 7), (1, 3), (4, 4)]) == [(1, 7)]
    assert len(default_line_units("line1\n\n  line2  \n")) == 2
