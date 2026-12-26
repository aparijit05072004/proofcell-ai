"""Run inside the demo container: sign in, audit PC-0001, search the index. Exits non-zero on any surprise."""

import httpx

api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=120)
login = api.post("/api/v1/auth/token", data={"username": "auditor@demo.example", "password": "demo-smoke-test-only"})
api.headers["Authorization"] = f"Bearer {login.raise_for_status().json()['access_token']}"
r = api.post("/api/v1/audit/query", json={"query": "Audit PC-0001: is the claimed amount supported?", "case_id": "PC-0001"})
audit = r.raise_for_status().json()
assert audit["classification"] == "CONFIRMED_CALCULATION_DISCREPANCY", audit["classification"]
assert audit["discrepancy_amount"] == "200000.00", audit["discrepancy_amount"]
assert audit["result"]["citations"] and audit["result"]["anomaly"].get("xgb_probability") is not None
steps = [t for t in audit["result"]["trace"] if t["node"] == "retrieve"]
assert steps[0]["retrieval"][0]["hits"], "the vector index returned nothing"
print("demo check passed")
