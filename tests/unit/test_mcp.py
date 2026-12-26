import asyncio

import pytest

from proofcell.agents.mcp_server import build_erp_db, create_server, query_erp
from proofcell.core.config import get_settings
from proofcell.core.exceptions import EvidenceError


@pytest.fixture(scope="module")
def settings(tiny_suite, tmp_path_factory):
    s = get_settings().model_copy(deep=True)
    s.paths.synthetic_dir, s.paths.data_dir = tiny_suite, tmp_path_factory.mktemp("mcp")
    return s


@pytest.mark.parametrize("sql", [
    "DELETE FROM erp_history", "DROP TABLE erp_history", "UPDATE erp_history SET rate_inr=0",
    "INSERT INTO erp_history(vendor_code) VALUES ('x')", "ATTACH DATABASE 'other.db' AS o", "PRAGMA writable_schema=1",
    "SELECT * FROM sqlite_master", "SELECT load_extension('x')", "SELECT 1; DELETE FROM erp_history",
    "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM t) SELECT count(*) FROM t"])
def test_only_reads_of_the_erp_table_are_possible(settings, sql):
    db = build_erp_db(settings)
    before = db.read_bytes()
    with pytest.raises(EvidenceError):
        query_erp(db, sql, timeout_s=0.5)
    assert db.read_bytes() == before


def test_results_are_capped(settings):
    out = query_erp(build_erp_db(settings), "SELECT a.vendor_code FROM erp_history a, erp_history b")
    assert len(out["rows"]) == 200 and out["truncated"]


def test_server_over_the_protocol(settings):
    from mcp import Client

    async def run():
        async with Client(create_server(settings)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            files = await c.call_tool("list_case_documents", {"case_id": "PC-0001"})
            doc = await c.call_tool("read_case_document", {"case_id": "PC-0001", "filename": "invoice.pdf"})
            bad = []
            for args in ({"case_id": "../../etc", "filename": "x"}, {"case_id": "PC-0001", "filename": "../../../pyproject.toml"}):
                try:
                    bad.append((await c.call_tool("read_case_document", args)).is_error)
                except Exception:
                    bad.append(True)
            return names, files, doc, bad

    names, files, doc, bad = asyncio.run(run())
    assert names == {"erp_vendor_history", "erp_sql", "list_case_documents", "read_case_document"}
    assert "invoice.pdf" in str(files.content) and "untrusted" in str(doc.content).lower()
    assert bad == [True, True]


def test_a_refusal_tells_the_client_why(settings):
    from mcp import Client

    async def run():
        async with Client(create_server(settings)) as c:
            return await c.call_tool("erp_sql", {"query": "DELETE FROM erp_history"})

    out = asyncio.run(run())
    assert out.is_error and "Query rejected" in out.content[0].text
