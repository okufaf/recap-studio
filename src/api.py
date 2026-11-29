import asyncio
import os
import re
from contextlib import asynccontextmanager, suppress
from datetime import date
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.export import EXPORT_TYPES, export_job
from src.jobs import JobStore, new_job, work_queue

load_dotenv()

MEDIA_TYPES = {
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".avi": "video/x-msvideo",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mka": "audio/x-matroska",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".webm": "video/webm",
    ".wma": "audio/x-ms-wma",
    ".wmv": "video/x-ms-wmv",
}

SPEAKER_ID = re.compile(r"(?<!\w)SPEAKER_(?:[0-9]+|UNKNOWN)(?!\w)")
DOWNLOAD_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}


class SpeakerMapping(BaseModel):
    mapping: dict[str, str]


def create_app(jobs_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = jobs_dir or Path(os.getenv("JOBS_DIR", "data/jobs"))
        store = app.state.store = JobStore(directory)
        store.initialize()
        queue = app.state.queue = asyncio.Queue()
        for job_id in store.recover():
            queue.put_nowait(job_id)
        worker = asyncio.create_task(work_queue(store, queue))
        try:
            yield
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    app = FastAPI(title="Recap Studio", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        request: Request,
        file: UploadFile = File(...),
        meeting_date: str = Form(""),
        language: str = Form(""),
        reduce_noise: bool = Form(False),
    ):
        filename = re.sub(r"[\x00-\x1f\x7f]", "", (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1])
        suffix = Path(filename).suffix.lower()
        if suffix not in MEDIA_TYPES:
            raise HTTPException(415, "Выберите поддерживаемый аудио- или видеофайл.")
        if meeting_date:
            try:
                meeting_date = date.fromisoformat(meeting_date).isoformat()
            except ValueError as exc:
                raise HTTPException(422, "Дата встречи должна быть указана в формате ГГГГ-ММ-ДД.") from exc
        language = language.strip().lower()
        if language not in {"", "auto"} and not re.fullmatch(r"[a-z]{2,3}", language):
            raise HTTPException(422, "Укажите язык кодом из двух или трёх букв.")
        language = None if language in {"", "auto"} else language

        limit = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024**3)))
        if file.size is not None and file.size > limit:
            raise HTTPException(413, "Запись превышает допустимый размер.")

        store = request.app.state.store
        media_type = MEDIA_TYPES[suffix]
        if suffix == ".webm" and (file.content_type or "").split(";", 1)[0] == "audio/webm":
            media_type = "audio/webm"
        job = new_job(filename[:250], suffix, media_type, meeting_date, language, reduce_noise)
        path = store.media_path(job)

        def save_upload():
            path.parent.mkdir()
            try:
                total = 0
                with path.open("xb") as target:
                    while block := file.file.read(1024**2):
                        total += len(block)
                        if total > limit:
                            raise HTTPException(413, "Запись превышает допустимый размер.")
                        target.write(block)
                if not total:
                    raise HTTPException(422, "Загруженный файл пуст.")
                store.insert(job)
            except Exception:
                path.unlink(missing_ok=True)
                path.parent.rmdir()
                raise

        await asyncio.to_thread(save_upload)
        request.app.state.queue.put_nowait(job["id"])
        return {"id": job["id"]}

    @app.get("/api/jobs/{job_id}")
    def read_job(job_id: UUID, request: Request):
        return _present(_get_job(request, job_id))

    @app.patch("/api/jobs/{job_id}/speakers")
    def rename_speakers(job_id: UUID, body: SpeakerMapping, request: Request):
        job = _get_job(request, job_id)
        _require_complete(job)
        speakers = {turn["speaker"] for turn in job["transcript"]}
        mapping = {}
        for speaker, name in body.mapping.items():
            name = name.strip()
            if speaker not in speakers or len(name) > 100 or re.search(r"[\x00-\x1f\x7f]", name):
                raise HTTPException(422, "Проверьте идентификаторы спикеров и длину имён.")
            if name and name != speaker:
                mapping[speaker] = name
        updated = request.app.state.store.update(job_id.hex, speaker_mapping=mapping)
        return _present(updated)

    @app.get("/api/jobs/{job_id}/media")
    def media(job_id: UUID, request: Request):
        job = _get_job(request, job_id)
        path = request.app.state.store.media_path(job)
        if not path.is_file():
            raise HTTPException(404, "Запись не найдена.")
        return FileResponse(path, media_type=job.get("media_type") or MEDIA_TYPES[job["suffix"]], headers=DOWNLOAD_HEADERS)

    @app.get("/api/jobs/{job_id}/export/{fmt}")
    def download(job_id: UUID, fmt: str, request: Request):
        if fmt not in EXPORT_TYPES:
            raise HTTPException(404, "Формат экспорта недоступен.")
        job = _get_job(request, job_id)
        _require_complete(job)
        filename = f"{Path(job['filename']).stem}-recap.{fmt}"
        return Response(
            export_job(_present(job), fmt),
            media_type=EXPORT_TYPES[fmt],
            headers={
                **DOWNLOAD_HEADERS,
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
            },
        )

    frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    index = frontend / "index.html"
    if index.is_file():
        assets = frontend / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="frontend_assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend_page(path: str):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "Маршрут API не найден.")
            return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


def _get_job(request: Request, job_id: UUID) -> dict:
    job = request.app.state.store.get(job_id.hex)
    if job is None:
        raise HTTPException(404, "Задание не найдено.")
    return job


def _require_complete(job: dict):
    if job["status"] != "completed":
        raise HTTPException(409, "Отчёт ещё не готов.")


def _present(job: dict) -> dict:
    mapping = job["speaker_mapping"]

    def mapped(text: str) -> str:
        return SPEAKER_ID.sub(lambda match: mapping.get(match[0], match[0]), text)

    def markdown_names(text: str) -> str:
        return SPEAKER_ID.sub(
            lambda match: re.sub(r"([\\`*_{}\[\]()<>#+.!|])", r"\\\1", mapping[match[0]])
            if match[0] in mapping else match[0],
            text,
        )

    return {
        **{key: value for key, value in job.items() if key != "suffix"},
        "media_type": job.get("media_type") or MEDIA_TYPES[job["suffix"]],
        "summary": mapped(job["summary"]),
        "report_md": markdown_names(job["report_md"]),
        "topics": [{**topic, "title": mapped(topic["title"])} for topic in job["topics"]],
        "decisions": [mapped(item) for item in job["decisions"]],
        "tasks": [mapped(item) for item in job["tasks"]],
        "open_questions": [mapped(item) for item in job["open_questions"]],
        "transcript": [
            {**turn, "speaker_id": turn["speaker"], "speaker": mapping.get(turn["speaker"], turn["speaker"])}
            for turn in job["transcript"]
        ],
    }


app = create_app()
