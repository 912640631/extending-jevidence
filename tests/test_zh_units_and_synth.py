"""Offline unit tests for Chinese unit splitting and synthetic needle evaluation builder."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import random

from attribution.data.zh_units import split_zh_units


def _load_synth_module():
    path = Path(__file__).resolve().parents[1] / "examples" / "build_synthetic_needle_eval.py"
    spec = importlib.util.spec_from_file_location("build_synthetic_needle_eval", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_zh_units_basic_and_delimiters():
    text = "第一段第一句内容足够长。第一段第二句也很完整！\n###\n短。\n第二段继续写一段较长的中文句子；最后一句结束。"
    units = split_zh_units(text, min_chars=6, max_chars=80)
    assert len(units) >= 4
    prev_end = 0
    for a, b in units:
        assert prev_end <= a < b <= len(text)
        assert text[a:b].strip() == text[a:b]
        assert "###" not in text[a:b]
        prev_end = b


def test_split_zh_units_long_unpunctuated_and_empty():
    assert split_zh_units("") == []
    assert split_zh_units("   \n\t  ") == []
    long_text = "测试长文本没有句号但是有逗号，" * 15
    units = split_zh_units(long_text, min_chars=8, max_chars=60)
    assert len(units) >= 3
    assert all(b - a <= 65 for a, b in units)


def test_synthetic_needle_single_and_multi():
    mod = _load_synth_module()
    bg = "\n".join(f"这是第{i}段正常业务背景文本，用于测试长文拼接定位功能，内容完全合规且长度充足。" for i in range(25))
    needle = "这是一条短小的异常测试片段，用于验证精确区间映射。"

    for bucket in ("head", "mid", "tail"):
        merged, (a, b) = mod.insert_single_needle(bg, needle, bucket=bucket)
        assert merged[a:b] == needle
        rel = a / len(merged)
        if bucket == "head":
            assert rel < 0.35
        elif bucket == "tail":
            assert rel > 0.65

    needles = ["异常片段甲内容测试。", "异常片段乙内容测试。", "异常片段丙内容测试。"]
    res = mod.insert_multi_needles(bg, needles, random.Random(7), min_gap=150)
    assert res is not None
    merged_m, spans = res
    assert len(spans) == 3
    for (a, b), n in zip(spans, needles):
        assert merged_m[a:b] == n
    assert spans[1][0] - spans[0][1] >= 100
    assert spans[2][0] - spans[1][1] >= 100


def test_build_synthetic_sets_respects_exclude_ids():
    mod = _load_synth_module()
    bg_text = "\n".join(f"正常背景段落{i}：包含足够的文字内容用于长文本测试，无任何违规信息。" for i in range(25))
    records = [
        {"id": f"bg-{i}", "text": bg_text, "label": "normal"} for i in range(6)
    ] + [
        {"id": f"fg-a-{i}", "text": f"违规短文本A类别样本{i}，长度适中用于嵌入测试。", "label": "catA"}
        for i in range(6)
    ] + [
        {"id": f"fg-b-{i}", "text": f"违规短文本B类别样本{i}，长度适中用于嵌入测试。", "label": "catB"}
        for i in range(6)
    ]
    excluded = {"bg-0", "fg-a-0"}
    single, multi = mod.build_synthetic_sets(
        records,
        normal_label="normal",
        exclude_ids=excluded,
        bg_min_chars=400,
        bg_max_chars=2000,
        fg_min_chars=10,
        fg_max_chars=100,
        single_per_label=3,
        multi_count=4,
        min_gap=150,
        seed=123,
    )
    assert len(single) == 6
    assert len(multi) >= 2
    for row in single + multi:
        assert row["bg_id"] not in excluded
        assert all(fid not in excluded for fid in row["fg_ids"])
        for a, b in row["gold_spans"]:
            assert 0 <= a < b <= len(row["text"])
