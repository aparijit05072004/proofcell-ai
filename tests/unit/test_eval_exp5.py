from types import SimpleNamespace

from proofcell.core.config import get_settings
from proofcell.eval.exp5 import TEST_COMPANIES, company, figures, split_by_company, whole_pages
from proofcell.llm.clients import Reply
from proofcell.llm.router import CallStore, Router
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
