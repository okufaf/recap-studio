import asyncio
import io
import time

import pytest
from fastapi.testclient import TestClient
from docx import Document

from src.api import create_app
from src import jobs
from src.rag import graph


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "transcribe_job", lambda store, job, progress: [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Привет, команда"}
    ])

    async def analyze(turns, meeting_date, progress):
        return {"summary": "SPEAKER_00 приветствует команду", "report_md": "# Отчёт\n\nSPEAKER_00 принял решение.",
                "topics": [], "decisions": ["SPEAKER_00 принял решение"], "tasks": [], "open_questions": []}

    monkeypatch.setattr(graph, "analyze_transcript", analyze)
    with TestClient(create_app(tmp_path)) as instance:
        yield instance


def completed_job(client):
    response = client.post("/api/jobs", files={"file": ("встреча.wav", b"fake audio", "audio/wav")},
                           data={"meeting_date": "2026-11-29", "language": "ru"})
    assert response.status_code == 202
    job_id = response.json()["id"]
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(.02)
    assert job["status"] == "completed", job
    return job_id, job


def test_upload_lifecycle_rename_and_exports(client):
    job_id, job = completed_job(client)
    assert job["progress"] == 100
    assert job["transcript"][0]["text"] == "Привет, команда"
    assert client.get(f"/api/jobs/{job_id}/media").content == b"fake audio"
    renamed = client.patch(f"/api/jobs/{job_id}/speakers", json={"mapping": {"SPEAKER_00": "Анна"}})
    assert renamed.status_code == 200
    assert renamed.json()["transcript"][0]["speaker"] == "Анна"
    assert renamed.json()["transcript"][0]["speaker_id"] == "SPEAKER_00"
    assert "Анна" in renamed.json()["summary"]
    assert client.patch(f"/api/jobs/{job_id}/speakers", json={"mapping": {"SPEAKER_99": "X"}}).status_code == 422
    md = client.get(f"/api/jobs/{job_id}/export/md")
    assert md.status_code == 200
    assert "Анна" in md.text and "Привет, команда" in md.text
    docx = client.get(f"/api/jobs/{job_id}/export/docx")
    assert docx.status_code == 200
    text = "\n".join(p.text for p in Document(io.BytesIO(docx.content)).paragraphs)
    assert "Анна" in text and "Привет, команда" in text
    pdf = client.get(f"/api/jobs/{job_id}/export/pdf")
    assert pdf.status_code == 200
    assert pdf.content.startswith(b"%PDF-")


@pytest.mark.parametrize("filename,content,status", [("x.txt", b"text", 415), ("x.wav", b"", 422)])
def test_invalid_uploads_leave_no_jobs(client, filename, content, status):
    result = client.post("/api/jobs", files={"file": (filename, content, "application/octet-stream")})
    assert result.status_code == status
    with client.app.state.store.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0


def test_long_transcript_chunks_and_evidence_validation():
    turns = [{"speaker": "SPEAKER_00", "text": f"Реплика {i}: " + "проверка " * 100,
              "start": i * 2, "end": i * 2 + 1} for i in range(30)]
    chunks = graph._chunk_turns(turns)
    assert len(chunks) > 1
    assert {item["id"] for chunk in chunks for item in chunk} == set(range(1, 31))
    calls = []

    async def invoke(schema, prompt, content):
        if schema is graph.Overview:
            return graph.Overview(title="Встреча", summary="Обсуждение")
        import json
        chunk = json.loads(content)
        calls.append(chunk)
        first = chunk[0]
        return graph.ChunkAnalysis(decisions=[
            graph.CitedDecision(turn=first["id"], quote=first["text"][:30], decision=f"Решение {first['id']}"),
            graph.CitedDecision(turn=first["id"], quote="несуществующая цитата", decision="Выдумка"),
        ])

    state = asyncio.run(graph.build_graph(invoke, lambda *args: None).ainvoke({"transcript": turns, "meeting_date": ""}))
    assert len(calls) == len(chunks)
    assert state["result"]["decisions"]
    assert "Выдумка" not in state["result"]["decisions"]


def test_repeated_tasks_and_topics_keep_distinct_turns():
    actions = [
        graph.CitedAction(turn=2, quote="Подготовить отчёт", task="Подготовить отчёт", assignee="Анна", deadline="понедельник"),
        graph.CitedAction(turn=8, quote="Подготовить отчёт", task="Подготовить отчёт", assignee="Борис", deadline="пятница"),
    ]
    merged_actions = graph._merge_unique(actions + [actions[0].model_copy()], "task")
    assert [(item.turn, item.assignee, item.deadline) for item in merged_actions] == [
        (2, "Анна", "понедельник"), (8, "Борис", "пятница")
    ]
    topics = [
        graph.CitedTopic(turn=1, end_turn=3, quote="Бюджет проекта", title="Бюджет"),
        graph.CitedTopic(turn=9, end_turn=11, quote="Бюджет проекта", title="Бюджет"),
    ]
    merged_topics = graph._merge_unique(topics + [topics[0].model_copy()], "title")
    assert [(item.turn, item.end_turn) for item in merged_topics] == [(1, 3), (9, 11)]
