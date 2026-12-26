from decimal import Decimal

import numpy as np
import pytest

from proofcell.agents.trace_model import TRACE_FEATURES, TraceModel
from proofcell.core.config import get_settings
from proofcell.eval.replay import (
    REFUSAL,
    fit_temperature,
    fit_weights,
    is_correct,
    numeric_gold,
    summarise,
    take_shard,
)


@pytest.mark.parametrize(("answer", "gold", "ok"), [
    ("Revenue fell by 5.2%.", "5.2", True),
    ("The change was 21,234 thousand.", "21234", True),
    ("The total was $21.234 million.", "21234", True),       # 21,234 thousand written in millions
    ("The change was 21,243 thousand.", "21234", False),
    ("The share was 48.2%.", "48.18", True),                   # coarser rounding of the same figure
    ("The share was 48%.", "48.18", True),
    ("The share was 84.2%.", "48.18", False),
    ("It is not stated.", "5.2", False)])
def test_grading(answer, gold, ok):
    assert is_correct(answer, Decimal(gold), "What was the change between 2018 and 2019?") is ok


def test_a_year_from_the_question_earns_no_credit():
    assert not is_correct("In 2019 it was 10.", Decimal("7"), "What was it in 2019?")


@pytest.mark.parametrize(("answer", "kind", "gold"), [
    (["645,791"], "span", Decimal(645791)), (-48.18, "arithmetic", Decimal("48.18")), (["(2.3)"], "span", Decimal("2.3")),
    (["2019"], "span", None), (["Level 2"], "span", None), (["1", "2"], "multi-span", None)])
def test_only_figures_become_gold(answer, kind, gold):
    assert numeric_gold({"answer": answer, "answer_type": kind}) == gold


@pytest.mark.parametrize(("text", "refusal"), [
    ("The evidence does not contain the retention percentage.", True), ("The rate is not stated.", True),
    ("It cannot be determined.", True), ("Revenue did not change: 12.4 million.", False), ("The rate was INR 1,250.", False)])
def test_refusals_are_recognised(text, refusal):
    assert bool(REFUSAL.search(text)) is refusal


def test_weights_are_never_negative_and_temperature_softens_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300).astype(float)
    x = np.c_[y + rng.normal(0, 0.5, 300), -y]  # second feature points the wrong way
    w, _ = fit_weights(x, y)
    assert w[0] > 0 and w[1] == 0
    z = np.where(rng.random(300) < 0.7, 1, -1) * (2 * y - 1) * 8.0  # right in 70% of cases, but claims certainty
    assert fit_temperature(z, y) > 3


def test_trace_model_round_trip(tmp_path):
    good = np.random.default_rng(1).normal(size=(80, len(TRACE_FEATURES)))
    m = TraceModel().fit(good)
    m.save(tmp_path / "t.json")
    assert np.allclose(TraceModel.load(tmp_path / "t.json").score(good), m.score(good), atol=0.02)


def test_shards_cover_every_question_once():
    questions = [{"qid": str(i)} for i in range(10)]
    parts = [take_shard(questions, f"{i}/3") for i in (1, 2, 3)]
    assert sorted(q["qid"] for p in parts for q in p) == sorted(q["qid"] for q in questions)
    assert take_shard(questions, None) == questions
    with pytest.raises(ValueError):
        take_shard(questions, "0/3")


def test_summary_counts_and_pre_registered_rule():
    def row(i, answerable, single, replay):
        arm = {"released": True, "seconds": 1.0, "supported": 1.0, "causes": []}
        return {"qid": str(i), "kind": "tatdqa", "group": str(i), "answerable": answerable, "question": "What was it?", "gold": "10" if answerable
                else None, "single": arm | {"answer": single}, "math": arm | {"answer": single},
                "replay": arm | {"answer": replay, "released": bool(replay)}}

    data = [row(i, True, "It was 10.", "It was 10.") for i in range(10)] + [row(i, False, "It was 5.", "") for i in range(10, 20)]
    r = summarise(data, get_settings())
    assert r["overall"]["single"]["hallucination_rate"] == 0.5 and r["overall"]["replay"]["hallucination_rate"] == 0
    assert r["overall"]["replay"]["abstention_accuracy"] == 1 and r["h3_supported"]
    assert r["effect_of_verification"] == {"withdrawn, was wrong": 10}
