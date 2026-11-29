import asyncio
import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from src.speaker_turns import speaker_turns

log = logging.getLogger(__name__)


class JobError(RuntimeError):
    """A processing failure whose message can be shown to the user."""


class JobStore:
    def __init__(self, directory: Path):
        self.root = directory.resolve()
        self.db_path = self.root / "jobs.sqlite3"

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=15)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")

    def insert(self, job: dict):
        with self.connect() as db:
            db.execute("INSERT INTO jobs (id, data) VALUES (?, ?)", (job["id"], json.dumps(job)))

    def get(self, job_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def update(self, job_id: str, **changes) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                raise KeyError(job_id)
            job = json.loads(row[0])
            job.update(changes)
            db.execute("UPDATE jobs SET data = ? WHERE id = ?", (json.dumps(job), job_id))
        return job

    def recover(self) -> list[str]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, json_extract(data, '$.status') FROM jobs "
                "WHERE json_extract(data, '$.status') IN ('queued', 'processing') ORDER BY rowid"
            ).fetchall()
        queued = []
        for job_id, status in rows:
            if status == "queued":
                queued.append(job_id)
            else:
                self.update(
                    job_id, status="failed", stage="failed",
                    error="Сервер перезапустился во время обработки. Загрузите запись снова.",
                )
        return queued

    def media_path(self, job: dict) -> Path:
        return self.root / job["id"] / ("source" + job["suffix"])


def new_job(
    filename: str, suffix: str, media_type: str, meeting_date: str,
    language: str | None, reduce_noise: bool,
) -> dict:
    return {
        "id": uuid4().hex,
        "filename": filename,
        "suffix": suffix,
        "media_type": media_type,
        "meeting_date": meeting_date,
        "language": language,
        "reduce_noise": reduce_noise,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "error": None,
        "transcript": [],
        "speaker_mapping": {},
        "report_md": "",
        "summary": "",
        "topics": [],
        "decisions": [],
        "tasks": [],
        "open_questions": [],
    }


def transcribe_job(store: JobStore, job: dict, progress):
    from src.transcription import TranscriptionPipeline
    from src.utils import process_media

    audio = store.media_path(job)
    temporary = audio.parent / "processed.wav"
    progress("preparing", 7)
    try:
        try:
            process_media(str(audio), str(temporary), job["reduce_noise"])
        except RuntimeError as exc:
            log.warning("Media conversion failed for job %s", job["id"], exc_info=True)
            message = "FFmpeg не найден на сервере." if "FFmpeg не найден" in str(exc) else (
                "Не удалось прочитать файл. Проверьте, что запись содержит звуковую дорожку."
            )
            raise JobError(message) from exc

        pipeline = TranscriptionPipeline()
        pipeline.language = job["language"]
        _, _, result = pipeline.run(str(temporary), progress=progress)
    finally:
        temporary.unlink(missing_ok=True)

    turns = speaker_turns(result["segments"])
    if not turns:
        raise JobError("В записи не удалось распознать речь.")
    return turns


async def run_job(store: JobStore, job_id: str):
    def progress(stage: str, percentage: int):
        store.update(job_id, stage=stage, progress=percentage)

    job = store.update(job_id, status="processing", stage="preparing", progress=3)
    try:
        turns = await asyncio.to_thread(transcribe_job, store, job, progress)
        store.update(job_id, transcript=turns, stage="analyzing", progress=58)

        from src.rag.graph import analyze_transcript

        result = await analyze_transcript(turns, job["meeting_date"], progress)
        store.update(job_id, **result, status="completed", stage="completed", progress=100)
    except Exception as exc:
        log.exception("Job %s failed", job_id)
        cause = exc
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        if isinstance(cause, JobError) or (
            isinstance(cause, RuntimeError) and str(cause).startswith(("OpenRouter", "OPENROUTER_API_KEY"))
        ):
            error = str(cause)
        else:
            error = "Не удалось обработать запись. Подробности доступны в журнале сервера."
        store.update(job_id, status="failed", stage="failed", error=error)


async def work_queue(store: JobStore, queue: asyncio.Queue):
    while True:
        job_id = await queue.get()
        try:
            await run_job(store, job_id)
        except Exception:
            log.exception("Could not save job %s", job_id)
        finally:
            queue.task_done()
