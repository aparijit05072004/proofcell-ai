import io
import json

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from proofcell.api.auth import check_password, hash_password, jwt_secret
from proofcell.api.db import make_engine, record_event, session_factory, verify_chain
from proofcell.core.config import get_settings
from proofcell.core.exceptions import ConfigError
from proofcell.monitoring.drift import drift
from tests.unit.conftest import PASSWORD, auth


def test_password_hashing():
    h = hash_password(PASSWORD)
    assert check_password(PASSWORD, h) and not check_password("wrong", h) and PASSWORD not in h
    with pytest.raises(ValueError):
        hash_password("short")


@pytest.mark.parametrize(("env", "secret"), [("production", ""), ("production", "too short"), ("development", "too short")])
def test_production_needs_a_real_jwt_secret(monkeypatch, env, secret):
    s = get_settings().model_copy(deep=True)
    s.app_env, s.api.jwt_secret = env, SecretStr(secret)
    monkeypatch.setattr("proofcell.api.auth.get_settings", lambda: s)
    with pytest.raises(ConfigError):
        jwt_secret.__wrapped__()  # without the cache


def test_everything_but_health_needs_a_token(ctx):
    client, _, _ = ctx
    assert client.get("/health").status_code == 200
    for path in ("/documents", "/audit", "/cases", "/monitoring/summary", "/cases/PC-0001"):
        assert client.get(f"/api/v1{path}").status_code == 401
    bad = {"Authorization": "Bearer eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0."}
    assert client.get("/api/v1/audit", headers=bad).status_code == 401


def test_wrong_login_is_uniform_and_throttled(ctx):
    client, _, _ = ctx
    codes = [client.post("/api/v1/auth/token", data={"username": "ghost@example.com", "password": "x"}).status_code for _ in range(9)]
    assert codes[:8] == [401] * 8 and codes[8] == 429


def test_upload_ingest_audit_approve_export(ctx):
    client, suite, _sessions = ctx
    me, reviewer = auth(client, "auditor"), auth(client, "reviewer")
    folder = suite / "cases" / "PC-0001"
    files = [("files", (p.name, p.read_bytes())) for p in sorted(folder.iterdir())]
    up = client.post("/api/v1/documents/upload", files=files, headers=me)
    assert up.status_code == 202, up.text
    ids = [x["job_id"] for x in up.json()]
    jobs = [client.get(f"/api/v1/documents/jobs/{i}", headers=me).json() for i in ids]
    assert {j["status"] for j in jobs} == {"READY"}, jobs
    assert {j["doc_type"] for j in jobs} == {"invoice", "measurement_book", "work_order"}

    r = client.post("/api/v1/audit/query", json={"query": "Audit the claimed amount", "document_ids": ids}, headers=me)
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["classification"] == "CONFIRMED_CALCULATION_DISCREPANCY"
    assert a["discrepancy_amount"] == "200000.00"
    assert a["result"]["citations"] and {c["doc_id"] for c in a["result"]["citations"]} <= set(ids)
    assert a["hitl_status"] == "PENDING_HUMAN_REVIEW"

    cite = next(c for c in a["result"]["citations"] if c["bbox"])
    png = client.get(f"/api/v1/documents/{cite['doc_id']}/pages/{cite['page']}", params={"boxes": json.dumps([cite["bbox"]])}, headers=me)
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"

    url = f"/api/v1/audit/{a['audit_id']}/approve"
    body = {"decision": "APPROVED", "notes": "Checked against the measurement book"}
    assert client.post(url, json=body, headers=me).status_code == 403  # auditors cannot decide
    assert client.post(url, json=body, headers=reviewer).json()["hitl_status"] == "APPROVED"
    assert client.post(url, json=body | {"decision": "REJECTED"}, headers=reviewer).status_code == 409  # final

    for fmt, magic in (("pdf", b"%PDF"), ("xlsx", b"PK"), ("docx", b"PK")):
        out = client.get(f"/api/v1/reports/{a['audit_id']}/export", params={"format": fmt}, headers=me)
        assert out.status_code == 200 and out.content.startswith(magic)
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(client.get(f"/api/v1/reports/{a['audit_id']}/export?format=xlsx", headers=me).content))
    assert {"Summary", "Findings", "Three-way match", "Evidence", "Calculation trace"} <= set(wb.sheetnames)

    again = client.post("/api/v1/documents/upload", files=files, headers=me).json()  # the same invoice a second time
    assert all(x["duplicate_of"] for x in again)
    second = client.post("/api/v1/audit/query", json={"query": "Audit this claim", "document_ids": [x["job_id"] for x in again]}, headers=me)
    assert "duplicate_invoice_id" in {x["code"] for x in second.json()["result"]["finding"]["reasons"]}


def test_four_eyes_rule(ctx):
    client, _, _ = ctx
    boss = auth(client, "boss")
    a = client.post("/api/v1/audit/query", json={"query": "Audit this case", "case_id": "PC-0002"}, headers=boss).json()
    r = client.post(f"/api/v1/audit/{a['audit_id']}/approve", json={"decision": "APPROVED", "notes": "mine"}, headers=boss)
    assert r.status_code == 403 and "four-eyes" in r.json()["detail"]


def test_abstained_result_cannot_be_approved(ctx):
    client, _, _ = ctx
    a = client.post("/api/v1/audit/query", json={"query": "What is the penalty clause for late delivery?"}, headers=auth(client, "auditor")).json()
    assert a["status"] == "ABSTAINED" and a["result"]["missing"]
    r = client.post(f"/api/v1/audit/{a['audit_id']}/approve", json={"decision": "APPROVED", "notes": "looks ok"}, headers=auth(client, "reviewer"))
    assert r.status_code == 409


@pytest.mark.parametrize(("name", "data", "code"), [
    ("run.exe", b"MZ", 415), ("empty.pdf", b"", 400), ("big.pdf", b"%PDF" + b"0" * (2**20 + 5), 413)])
def test_bad_uploads_are_refused(ctx, name, data, code):
    client, _, _ = ctx
    assert client.post("/api/v1/documents/upload", files=[("files", (name, data))], headers=auth(client, "auditor")).status_code == code


def test_path_traversal_is_refused(ctx):
    client, _, _ = ctx
    me = auth(client, "auditor")
    assert client.get("/api/v1/cases/..%2f..%2fsecrets", headers=me).status_code == 404
    assert client.get("/api/v1/cases/PC-9999", headers=me).status_code == 404
    assert client.get("/api/v1/documents/unknown/pages/1", params={"case_id": "../../x"}, headers=me).status_code == 404


def test_audit_log_is_append_only_and_tamper_evident(ctx):
    client, _, sessions = ctx
    assert client.get("/api/v1/audit/log/verify", headers=auth(client, "auditor")).status_code == 403
    assert client.get("/api/v1/audit/log/verify", headers=auth(client, "reviewer")).json()["valid"]
    with sessions() as db:
        with pytest.raises(Exception, match="append-only"):
            db.execute(text("UPDATE audit_events SET actor='x'"))
        db.rollback()
    other = session_factory(engine=make_engine("sqlite:///:memory:"))
    with other() as db:
        for i in range(3):
            record_event(db, "u", "A", str(i))
        db.execute(text("DROP TRIGGER audit_events_no_update"))
        db.execute(text("UPDATE audit_events SET subject='changed' WHERE seq=2"))
        assert verify_chain(db) == {"valid": False, "events": 1, "broken_at": 2}


def test_drift_needs_two_windows_and_alerts_on_a_large_drop():
    assert drift([0.8] * 5, 5, 0.15)["status"] == "NOT_ENOUGH_DATA"
    assert drift([0.8] * 5 + [0.75] * 5, 5, 0.15)["status"] == "OK"
    assert drift([0.8] * 5 + [0.6] * 5, 5, 0.15)["status"] == "ALERT"


def test_migration_matches_the_models(tmp_path):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect

    engine = make_engine(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    cfg = Config(str(get_settings().root / "alembic.ini"))
    cfg.attributes["engine"] = engine
    command.upgrade(cfg, "head")
    command.check(cfg)  # raises if models and migrations differ
    assert "audit_events" in inspect(engine).get_table_names()
    with engine.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM sqlite_master WHERE type='trigger'")).scalar() == 2
