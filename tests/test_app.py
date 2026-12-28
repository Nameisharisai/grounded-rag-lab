from fastapi.testclient import TestClient
from app import app, retrieve, DOCS, chunk_docs, evaluate, CASES

client = TestClient(app)

def test_health():
    assert client.get("/api/health").json()["ok"]

def test_retrieval_cites_expected_document():
    result = client.post("/api/search", json={"question": "Where are service credentials stored?", "k": 2}).json()
    assert result["hits"][0]["id"] == "security"
    assert result["citations"] == ["security"]
    assert not result["abstained"]

def test_abstain_without_overlap():
    result = client.post("/api/search", json={"question": "What is the office cafeteria menu?"}).json()
    assert result["abstained"] and result["citations"] == []

def test_document_validation():
    doc = {"id":"dupe","title":"Test","text":"hello"}
    assert client.post("/api/search", json={"question":"hello", "documents":[doc,doc]}).status_code == 422

def test_benchmark_reports_both_strategies():
    data = client.post("/api/evaluate", json={"k": 3}).json()["results"]
    assert [r["strategy"] for r in data] == ["bm25", "overlap"]
    assert all(0 <= r["recall_at_k"] <= 1 for r in data)
    assert all(len(r["rows"]) == len(CASES) for r in data)

def test_chunking_and_diversity():
    docs = [{"id":"long","title":"test","text":" ".join(["test"]*210)}]
    assert len(chunk_docs(docs)) == 3
    assert len(retrieve("test", docs, k=3)) == 1

def test_unknown_expected_doc():
    assert client.post("/api/evaluate", json={"cases":[{"question":"test","expected_ids":["missing"]}]}).status_code == 422

def test_llm_requires_configuration(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert client.post("/api/search", json={"question":"service credentials", "generator":"llm"}).status_code == 503

def test_dashboard_and_assets():
    assert client.get("/").status_code == 200
    assert "Grounded" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200

def test_llm_citation_contract(monkeypatch):
    import app as module
    import json
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            content = {"answer":"Secret manager","citations":["security"],"abstained":False}
            return json.dumps({"choices":[{"message":{"content":json.dumps(content)}}]}).encode()
    monkeypatch.setenv("LLM_BASE_URL", "http://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: Response())
    r = client.post("/api/search", json={"question":"Where are service credentials stored?", "generator":"llm", "k":1})
    assert r.status_code == 200 and r.json()["citations"] == ["security"]
    class BadResponse(Response):
        def read(self):
            content = {"answer":"unsupported","citations":["not-retrieved"],"abstained":False}
            return json.dumps({"choices":[{"message":{"content":json.dumps(content)}}]}).encode()
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: BadResponse())
    assert client.post("/api/search", json={"question":"Where are service credentials stored?", "generator":"llm", "k":1}).status_code == 502
