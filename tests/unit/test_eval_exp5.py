import json
from types import SimpleNamespace

import pytest

from proofcell.agents.rag_replay import Calibration, ReplayEngine
from proofcell.core.config import get_settings
from proofcell.eval import exp5
from proofcell.eval.exp5 import (
    SAMPLE_NAMES,
    TEST_COMPANIES,
    candidate_answer,
    company,
    figures,
    split_by_company,
    votes_of,
    whole_pages,
)
from proofcell.llm.clients import LLMError, Reply
from proofcell.llm.router import CallStore, LLMUnavailableError, Router
from proofcell.rag.chunker import Chunk


def test_dev_and_test_share_no_company():
    entries = [{"doc": {"uid": f"{c}-{r}", "source": f"company-{c}_{2018 + r}.pdf"}} for c in range(172) for r in range(3)]
    parts = split_by_company(entries)
    dev, test = ({company(e) for e in parts[k]} for k in ("dev", "test"))
    assert not dev & test and len(test) == TEST_COMPANIES and sum(map(len, parts.values())) == len(entries)
    assert parts == split_by_company(entries)


def test_figures_leave_out_what_the_question_names():
    assert figures("Revenue in 2019 was 1,250.5 against 900.", "What was the revenue in 2019?") == ["1250.5", "900"]


def test_whole_pages_keep_reading_order_and_the_token_budget():
    def chunk(i, page, tokens):
        return Chunk(chunk_id=str(i), doc_id="d", page_num=page, chunk_type="prose", text=f"part {i}", parent_id=f"p{page}", n_tokens=tokens)

    chunks = [chunk(0, 1, 40), chunk(1, 1, 40), chunk(2, 2, 15), chunk(3, 2, 40)]
    pages = whole_pages(SimpleNamespace(chunks=chunks), [chunks[1], chunks[0], chunks[2]], budget=100)
    assert [p.text for p in pages] == ["part 0\npart 1", "part 2"]


def test_samples_are_cached_apart_from_the_greedy_answer():
    settings, calls = get_settings().model_copy(deep=True), []

    class Client:
        external = False

        def complete(self, model, system, user, spec, limit, images, temperature=0, seed=42):
            calls.append((temperature, seed))
            return Reply(f"answer {len(calls)}", model, "ollama")

    settings.llm.roles["reason"] = ["ollama:m"]
    router = Router(settings, {"ollama": Client()}, CallStore(":memory:"))
    texts = [router.ask("reason", "s", "u", temperature=t, seed=k).text for t, k in ((0.0, 42), (0.7, 1), (0.7, 2), (0.7, 1), (0.0, 42))]
    assert texts == ["answer 1", "answer 2", "answer 3", "answer 2", "answer 1"] and calls == [(0, 42), (0.7, 1), (0.7, 2)]


def test_a_model_without_a_usable_reply_has_no_answer(monkeypatch):
    """Every derivation fails, the row is still complete, and it counts as a question that nobody answered."""
    def fails(bad_reply):
        def call(*a, **k):
            raise LLMUnavailableError("x", bad_reply)
        return call

    question = {"qid": "q", "question": "What is the amount?", "answerable": True, "gold": "5"}
    graph = SimpleNamespace(router=SimpleNamespace(clients={"ollama": None}), replay_engine=ReplayEngine(Calibration()))
    for name in ("derive", "answer_single"):
        monkeypatch.setattr(exp5, name, fails(True))
    row = exp5.derive_all(graph, SimpleNamespace(chunks=[]), None, question, [])
    row["attempts"]["second"] = exp5._attempt(exp5.attempt(fails(True)), "")
    assert row["attempts"].keys() == {"base", *SAMPLE_NAMES, "page", "second"} and json.dumps(row)
    assert all(v.key is None for v in votes_of(row)) and candidate_answer(row, True) is None
    with pytest.raises(LLMUnavailableError):
        exp5.attempt(fails(False))


@pytest.fixture
def collector(tmp_path, monkeypatch):
    """`collect` with a scripted model: question ids in `crashes` fail that many times, the ids asked are recorded."""
    settings = get_settings().model_copy(deep=True)
    work, asked, crashes = tmp_path / "dev", {"first": [], "second": []}, {}
    work.mkdir()
    (work / "questions.json").write_text(json.dumps([{"qid": f"q{i}", "question": f"q{i}", "filters": None, "answerable": False, "gold": None}
                                                     for i in range(4)]), encoding="utf-8")

    def answer(kind, qid):
        if crashes.get(qid, 0) > 0:
            crashes[qid] -= 1
            raise LLMError("ollama: HTTP 500")
        asked[kind].append(qid)

    def first(graph, index, s, q, hits):
        answer("first", q["qid"])
        return q | {"seconds": 1, "attempts": {}}

    index = SimpleNamespace(search=lambda *a: SimpleNamespace(hits=[]), close=lambda: None)
    monkeypatch.setattr(exp5, "folder", lambda s, split: work)
    monkeypatch.setattr(exp5, "Router", lambda s: None)
    monkeypatch.setattr(exp5, "AuditGraph", lambda *a, **k: SimpleNamespace(router=None))
    monkeypatch.setattr(exp5, "HybridIndex", SimpleNamespace(open=lambda p: index))
    monkeypatch.setattr(exp5, "derive_all", first)
    monkeypatch.setattr(exp5, "_attempt", lambda d, question: {"answer": question})
    monkeypatch.setattr(exp5, "derive", lambda router, question, chunks, role: answer("second", question) or "draft")
    monkeypatch.setattr(exp5.time, "sleep", lambda seconds: None)
    return SimpleNamespace(run=lambda **k: exp5.collect(settings, "dev", **k), work=work, asked=asked, crashes=crashes)


def test_a_crashed_model_costs_no_question(collector):
    collector.crashes["q1"] = 2
    assert collector.run()["missing"] == 0
    assert collector.asked["first"] == ["q0", "q1", "q2", "q3"] == [r["qid"] for r in exp5.load_rows(collector.work)]


def test_a_missing_answer_is_reported(collector):
    collector.crashes["q1"] = 99
    assert collector.run()["missing"] == 1 and collector.asked["first"] == ["q0", "q2", "q3"]


def test_answers_of_an_earlier_run_are_kept(collector):
    old = collector.work / "earlier" / "rows-1" / "dev"
    old.mkdir(parents=True)
    (old / "rows-1.jsonl").write_text("".join(json.dumps({"qid": q, "attempts": {}}) + "\n" for q in ("q0", "q1")), encoding="utf-8")
    (old / "second-1.jsonl").write_text("".join(json.dumps({"qid": q, "second": {}}) + "\n" for q in ("q0", "q3")), encoding="utf-8")
    assert [collector.run(shard=f"{i}/2") for i in (1, 2)] == [
        {"split": "dev", "shard": "1/2", "questions": 2, "missing": 0}, {"split": "dev", "shard": "2/2", "questions": 1, "missing": 0}]
    assert collector.asked == {"first": ["q3", "q2"], "second": ["q1", "q2"]} and len(exp5.load_rows(collector.work)) == 4
