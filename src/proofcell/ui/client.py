"""HTTP client for the dashboard. The UI holds no business logic and no database access."""

from __future__ import annotations

import json

import httpx


class ApiError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class Api:
    def __init__(self, base_url: str, token: str | None = None, http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=base_url, timeout=600)
        self.token = token

    def _call(self, method: str, path: str, **kw) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = self.http.request(method, f"/api/v1{path}", headers=headers, **kw)
        except httpx.HTTPError as exc:
            raise ApiError("The ProofCell API cannot be reached. Start it with `proofcell serve`.") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(detail if isinstance(detail, str) else json.dumps(detail), r.status_code)
        return r

    def login(self, email: str, password: str) -> dict:
        out = self._call("POST", "/auth/token", data={"username": email, "password": password}).json()
        self.token = out["access_token"]
        return out

    def get(self, path: str, **params):
        return self._call("GET", path, params={k: v for k, v in params.items() if v not in (None, "")}).json()

    def upload(self, files: list[tuple[str, bytes]]) -> list[dict]:
        return self._call("POST", "/documents/upload", files=[("files", f) for f in files]).json()

    def query(self, query: str, case_id: str | None = None, document_ids: list[str] | None = None, use_scan: bool = False) -> dict:
        return self._call("POST", "/audit/query", json={"query": query, "case_id": case_id or None,
                                                        "document_ids": document_ids or [], "use_scan": use_scan}).json()

    def decide(self, audit_id: str, decision: str, notes: str) -> dict:
        return self._call("POST", f"/audit/{audit_id}/approve", json={"decision": decision, "notes": notes}).json()

    def feedback(self, audit_id: str, helpful: bool, comment: str = "") -> None:
        self._call("POST", f"/audit/{audit_id}/feedback", json={"helpful": helpful, "comment": comment})

    def page_png(self, doc_id: str, page: int, boxes: list, case_id: str | None = None) -> bytes:
        params = {"boxes": json.dumps(boxes)} | ({"case_id": case_id} if case_id else {})
        return self._call("GET", f"/documents/{doc_id}/pages/{page}", params=params).content

    def export(self, audit_id: str, fmt: str) -> bytes:
        return self._call("GET", f"/reports/{audit_id}/export", params={"format": fmt}).content
