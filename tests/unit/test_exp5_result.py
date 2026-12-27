import json

import pytest

from proofcell.core.config import get_settings
from proofcell.eval import exp5_result as r
from proofcell.eval.exp5 import SAMPLE_NAMES


def row(i, gold="50", base="50", others="50", answerable=True, single="50"):
    """One question whose evidence states 50 (right) and 70 (a real figure from the wrong row)."""
    def attempt(v):
        return {"answer": f"The amount is {v}." if v else "The evidence does not state it.", "evidence_found": bool(v), "calculations": [], "cited": [0],
                "p_yes": 0.5, "seconds": 1.0, "figures": [v] if v else []}

    return {"qid": f"q{i}", "group": f"c{i % 12}", "kind": "tatdqa", "answerable": answerable, "gold": gold if answerable else None,
            "question": "What is the amount?", "features": [0.5, 1.0, 0.5], "evidence": ["Amount 50. Other 70."], "pages": ["Amount 50. Other 70."],
            "attempts": {"base": attempt(base)} | {n: attempt(others) for n in (*SAMPLE_NAMES, "page", "second")},
            "single": {"answer": f"It is {single}." if single else "It is not stated.", "released": True, "seconds": 1.0, "supported": None}}


ROWS = [row(i) for i in range(40)] + [row(40 + i, base="70", others="50" if i % 2 else None, single="70") for i in range(20)] \
    + [row(60 + i, answerable=False, base="70", others=None, single="70") for i in range(12)]


@pytest.fixture
def work(tmp_path):
    def write(rows):
        (tmp_path / "questions.json").write_text(json.dumps([{"qid": x["qid"]} for x in ROWS]), encoding="utf-8")
        (tmp_path / "rows-1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        (tmp_path / "second-1.jsonl").write_text("".join(json.dumps({"qid": x["qid"], "second": x["attempts"]["second"]}) + "\n" for x in rows), encoding="utf-8")
        return tmp_path
    return write


def test_the_cheapest_of_the_close_candidates_is_chosen():
    def c(model, answer, net):
        return {"model": model, "answer": answer, "net_benefit": net}

    assert r.choose([c("everything", "draft", 0.105), c("page", "draft", 0.10), c("samples", "draft", 0.104)])["model"] == "page"
    assert r.choose([c("everything", "draft", 0.12), c("page", "draft", 0.10)])["model"] == "everything"
    assert r.calls("page", "draft") == 2 and r.calls("page", "majority") == 8 and r.calls("samples", "draft") == 5


def test_confirmed_figures_are_released_and_lonely_ones_are_not():
    method = r.fit(ROWS, "samples", "draft")
    good, lonely, refused = (r.release(x, method) for x in (ROWS[0], ROWS[40], row(99, base=None)))
    assert good["released"] and good["would_be_correct"]
    assert not lonely["released"] and lonely["asserted_figure"] and not refused["released"] and refused["confidence"] == 0


def test_dev_freezes_a_method_and_test_grades_it(work, tmp_path):
    s = get_settings().model_copy(deep=True)
    s.paths.reports_dir, s.anomaly.bootstrap_resamples = tmp_path / "reports", 200
    (tmp_path / "reports" / "metrics").mkdir(parents=True)
    dev = r.analyse(s, work(ROWS))
    assert dev["method"]["model"] == dev["chosen"]["model"] and dev["baseline"].keys() == {"single", "math"}
    out = r.evaluate(s, work(ROWS))
    assert out["h3b_supported"] and out["overall"]["replay"]["hallucination_rate"] == 0
    assert out["net_benefit"]["confirmed"]["mean"] == pytest.approx(out["overall"]["replay"]["net_benefit"])


def test_gaps_in_the_collection_stop_the_analysis(work):
    with pytest.raises(SystemExit, match="1 of 72"):
        r.analyse(get_settings(), work(ROWS[:-1]))
