"""An application instance on the tiny synthetic suite, with a scripted language model."""

import pytest
from fastapi.testclient import TestClient

from proofcell.api.auth import hash_password
from proofcell.api.db import User, make_engine, session_factory
from proofcell.api.main import create_app
from proofcell.core.config import get_settings
from proofcell.llm.router import CallStore, Router
from proofcell.rag.chunker import Chunk
from proofcell.rag.retriever import HybridIndex
from tests.unit.test_agents import ScriptedLLM, agree, reply
from tests.unit.test_rag import HashEmbedder

PASSWORD = "correct horse battery"


@pytest.fixture(scope="module")
def ctx(tiny_suite, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    s = get_settings().model_copy(deep=True)
    s.paths.synthetic_dir, s.paths.data_dir, s.paths.processed_dir = tiny_suite, tmp / "data", tmp / "processed"
    s.paths.derived_dir, s.paths.logs_dir = tmp / "derived", tmp / "logs"
    s.llm.roles = {"reason": ["ollama:qwen2.5:1.5b"]}
    s.api.max_upload_mb = 1
    sessions = session_factory(engine=make_engine(f"sqlite:///{(tmp / 'test.db').as_posix()}"))
    with sessions() as db:
        for name, role in (("auditor", "auditor"), ("reviewer", "reviewer"), ("boss", "admin")):
            db.add(User(email=f"{name}@example.com", password_hash=hash_password(PASSWORD), role=role))
        db.commit()
    seed = Chunk(chunk_id="c0", doc_id="d0", page_num=1, chunk_type="prose", text="General conditions of contract", parent_id="d0:p1")
    llm = ScriptedLLM(reply("The total payable is not stated.", found=False))
    app = create_app(s, sessions, index=HybridIndex.build([seed], None, HashEmbedder(), None),
                     router=Router(s, {"ollama": llm}, CallStore(":memory:")), nli=agree)
    with TestClient(app) as client:
        yield client, tiny_suite, sessions


def auth(client, name):
    r = client.post("/api/v1/auth/token", data={"username": f"{name}@example.com", "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
