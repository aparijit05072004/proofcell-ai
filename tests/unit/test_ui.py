"""Every workspace is rendered headlessly against the real API (no server, no mocks between UI and API)."""

import csv
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from proofcell import ui
from proofcell.ui.charts import three_way_table
from proofcell.ui.client import Api, ApiError
from tests.unit.conftest import PASSWORD


def page(view: str):
    def script(view):
        import importlib

        importlib.import_module(f"proofcell.ui.views.{view}").render()

    return AppTest.from_function(script, args=(view,), default_timeout=60)


@pytest.fixture
def signed_in(ctx):
    def build(view: str, name: str = "reviewer") -> AppTest:
        api = Api("", http=ctx[0])
        api.login(f"{name}@example.com", PASSWORD)
        at = page(view)
        at.session_state["api"], at.session_state["role"], at.session_state["email"] = api, name, f"{name}@example.com"
        return at

    return build


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def test_client_reports_the_servers_message(ctx):
    with pytest.raises(ApiError) as e:
        Api("", http=ctx[0]).get("/cases")
    assert e.value.status == 401


def test_sign_in_page_then_navigation(ctx):
    # Located through the package: importing the script would execute the page outside a session.
    at = AppTest.from_file(str(Path(ui.__file__).with_name("streamlit_app.py")), default_timeout=60)
    at.session_state["api"] = Api("", http=ctx[0])
    ok(at.run())
    at.text_input[0].input("auditor@example.com")
    at.text_input[1].input("not the password")
    assert click(at, "Sign in").error
    at.text_input[0].input("auditor@example.com")
    at.text_input[1].input(PASSWORD)
    ok(click(at, "Sign in"))
    assert at.title[0].value == "Overview and upload"


def test_auditor_workspace_runs_an_audit_and_a_reviewer_decides(ctx, signed_in):
    at = ok(signed_in("auditor", "auditor").run())
    at.selectbox[0].select("PC-0001").run()
    ok(click(at, "Ask"))
    audit = at.session_state["audit"]
    assert audit["classification"] == "CONFIRMED_CALCULATION_DISCREPANCY"
    assert any("200000.00" in t.value.replace(",", "") for t in at.text)
    assert any("Waiting for a reviewer" in i.value for i in at.info)  # an auditor gets no decision buttons

    api = signed_in("history").session_state["api"]
    history = signed_in("history")
    ok(history.run())
    assert len(history.dataframe[0].value) >= 1
    decided = api.decide(audit["audit_id"], "NEEDS_MORE_EVIDENCE", "Please attach the signed sheet")
    assert decided["hitl_status"] == "NEEDS_MORE_EVIDENCE"
    ok(click(signed_in("history").run(), "Verify the audit log"))


def test_discrepancy_board_shows_the_three_way_match(signed_in):
    at = ok(signed_in("discrepancy").run())
    at.selectbox[0].select("PC-0001")
    ok(at.run())
    assert at.metric[2].value.replace(",", "").endswith("200000.00")
    assert "Difference" in at.dataframe[0].value.columns
    ok(click(at, "Run a recorded audit of this case"))
    at.text_area[0].input("Compared with the measurement book")
    click(at, "Approve finding")
    assert any("four-eyes" in e.value for e in at.error)  # the same person cannot approve their own audit


def test_observatory_and_overview(signed_in):
    signed_in("auditor").session_state["api"].query("What is the penalty clause for late delivery?")
    ok(signed_in("observatory").run())
    at = ok(signed_in("overview").run())
    assert int(at.metric[0].value) >= 1


def test_anomaly_workspace_with_and_without_scores(ctx, signed_in):
    client = ctx[0]
    at = ok(signed_in("anomaly").run())
    assert any("No scores yet" in i.value for i in at.info)
    folder = client.app.state.service.s.paths.processed_dir
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "anomaly_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "vendor", "rule_status", "if_score", "xgb_prob", "split", "scenario"])
        w.writerow(["PC-0001", "SUP-001", "REVIEW", 0.4, 0.8, "test", "hidden label"])
    ok(signed_in("anomaly").run())
    rows = signed_in("anomaly").session_state["api"].get("/cases/anomaly-scores")
    assert rows and "scenario" not in rows[0]  # labels never reach a user


def test_three_way_table_leaves_unknown_values_empty():
    t = three_way_table([{"item_code": "EXC", "measured_qty": "10", "billed_qty": "12", "supported_rate": None,
                          "billed_rate": "5", "amount": "60"}])
    assert t["Difference"].isna().all() and t["Expected amount"].isna().all()
