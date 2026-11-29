"""Run with ``python -m scripts.verify_audio PATH`` from the repository root."""

import argparse
import io
import re
import shutil
import subprocess
import time
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

from docx import Document
from fastapi.testclient import TestClient

from src.api import create_app


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/test_runs"))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--min-last-end", type=float, default=0)
    parser.add_argument("--min-turns", type=int, default=1)
    parser.add_argument("--require-diarization", action="store_true")
    args = parser.parse_args()

    source = args.audio.resolve()
    if not source.is_file():
        parser.error(f"Audio file not found: {source}")
    output = (args.output / uuid4().hex).resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"output={output}", flush=True)

    with TestClient(create_app(output)) as client:
        with source.open("rb") as recording:
            response = client.post(
                "/api/jobs",
                files={"file": (source.name, recording, "audio/ogg")},
                data={"language": "ru"},
            )
        response.raise_for_status()
        job_id = response.json()["id"]
        print(f"job={job_id}", flush=True)

        deadline = time.monotonic() + args.timeout
        last_state = None
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{job_id}")
            response.raise_for_status()
            job = response.json()
            state = (job["status"], job["stage"], job["progress"])
            if state != last_state:
                print(f"status={state}", flush=True)
                last_state = state
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(3)
        else:
            raise TimeoutError(f"Job {job_id} did not finish in {args.timeout} seconds")

        if job["status"] != "completed":
            raise RuntimeError(f"Job failed: {job.get('error')}")
        turns = job["transcript"]
        if not turns or not job["report_md"]:
            raise AssertionError("Completed job has no transcript or report")
        last_end = max(turn["end"] for turn in turns)
        if len(turns) < args.min_turns or last_end < args.min_last_end:
            raise AssertionError(f"Transcript is truncated: {len(turns)} turns, last_end={last_end:.1f}s")
        speakers = {turn["speaker"] for turn in turns}
        if args.require_diarization and speakers <= {"SPEAKER_UNKNOWN"}:
            raise AssertionError("Diarization did not assign a speaker")
        print(
            f"turns={len(turns)} last_end={last_end:.1f}s speakers={sorted(speakers)} "
            f"topics={len(job['topics'])} decisions={len(job['decisions'])} "
            f"tasks={len(job['tasks'])}",
            flush=True,
        )

        signatures = {"md": b"#", "docx": b"PK", "pdf": b"%PDF"}
        probe = " ".join(_normalized(turns[0]["text"]).split()[:4])
        for fmt, signature in signatures.items():
            response = client.get(f"/api/jobs/{job_id}/export/{fmt}")
            response.raise_for_status()
            if not response.content.startswith(signature):
                raise AssertionError(f"Invalid {fmt} export")
            destination = output / f"{job_id}.{fmt}"
            destination.write_bytes(response.content)
            if fmt == "md":
                contents = response.content.decode("utf-8")
            elif fmt == "docx":
                contents = "\n".join(p.text for p in Document(io.BytesIO(response.content)).paragraphs)
            elif find_spec("pypdf"):
                from pypdf import PdfReader

                contents = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(response.content)).pages)
            elif shutil.which("pdftotext"):
                contents = subprocess.run(
                    ["pdftotext", "-enc", "UTF-8", str(destination), "-"],
                    capture_output=True, text=True, encoding="utf-8", check=True,
                ).stdout
            else:
                print("pdf_text_check=skipped (pdftotext unavailable)", flush=True)
                contents = ""
            if contents and ("Транскрипт" not in contents or (probe and probe not in _normalized(contents))):
                raise AssertionError(f"{fmt.upper()} export lacks transcript content")
            print(f"export={destination} bytes={len(response.content)}", flush=True)


if __name__ == "__main__":
    main()
