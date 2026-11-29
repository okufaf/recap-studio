import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

_EMPTY_META_VALUES = {
    "",
    "не указана",
    "не указано",
    "не указан",
    "none",
    "n/a",
    "null",
    "-",
}

_DATE_LINE_RE = re.compile(
    r"(?P<prefix>^|\n)(?P<bullet>[-*]\s*)?(?P<label>\*\*Дата:\*\*)\s*(?P<value>[^\n]*)",
    re.IGNORECASE,
)


def is_empty_meta_value(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in _EMPTY_META_VALUES


def apply_meeting_date_to_markdown(
    markdown_text: str,
    meeting_date: str,
    *,
    overwrite: bool = True,
) -> str:
    """Подставляет дату созвона в Markdown-отчёт.

    Если overwrite=False, существующая непустая дата модели не перезаписывается.
    """
    date = (meeting_date or "").strip()
    if not date:
        return markdown_text or ""

    text = markdown_text or ""

    match = _DATE_LINE_RE.search(text)
    if match:
        current = (match.group("value") or "").strip()
        if current == date:
            return text
        if not overwrite and not is_empty_meta_value(current):
            return text

        def _replace(m: re.Match) -> str:
            bullet = m.group("bullet") or ""
            return f"{m.group('prefix')}{bullet}{m.group('label')} {date}"

        return _DATE_LINE_RE.sub(_replace, text, count=1)

    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("# "):
            insertion = ["", f"- **Дата:** {date}"]
            return "\n".join(lines[: i + 1] + insertion + lines[i + 1 :]).strip()
    return f"- **Дата:** {date}\n\n{text}".strip()


def extract_meeting_date_from_markdown(markdown_text: str) -> str:
    match = _DATE_LINE_RE.search(markdown_text or "")
    if not match:
        return ""
    value = (match.group("value") or "").strip()
    return "" if is_empty_meta_value(value) else value


def save_transcript_with_summary(
    segments: List[Dict[str, Any]],
    summary: str,
    output_file: str
):
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=== SUMMARY ===\n")
        f.write(summary + "\n\n")
        f.write("=== FULL TRANSCRIPT ===\n")
        for seg in segments:
            speaker = seg.get("speaker", "UNKNOWN")
            text = seg["text"]
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            f.write(f"{speaker} [{start:.1f}-{end:.1f}]: {text}\n")


def process_media(input_path: str, output_path: str, reduce_noise: bool = False):
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Файл не найден: {input_path}")

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(output_dir)) as tmp_file:
        temp_wav = tmp_file.name

    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file,pipe",
        "-format_whitelist", "aac,aiff,asf,avi,flac,matroska,webm,mov,mp3,ogg,wav",
        "-i", str(input_file),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1", temp_wav
    ]
    try:
        ffmpeg_proc = subprocess.run(
            command,
            capture_output=True,
            text=False,
            check=False,
        )
    except FileNotFoundError as exc:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        raise RuntimeError(
            "FFmpeg не найден в PATH. Установите FFmpeg и проверьте команду `ffmpeg -version`."
        ) from exc

    if ffmpeg_proc.returncode != 0:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)
        stderr = ffmpeg_proc.stderr.strip() or b"Unknown ffmpeg error"
        try:
            stderr_text = stderr.decode("utf-8", errors="ignore")
        except Exception:
            stderr_text = str(stderr)
        raise RuntimeError(f"Ошибка обработки медиа через ffmpeg: {stderr_text}")

    try:
        if reduce_noise:
            import librosa
            import noisereduce as nr
            import soundfile as sf

            y, sr = librosa.load(temp_wav, sr=16000)
            reduced_noise = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.8, chunk_size=160_000)
            sf.write(output_path, reduced_noise, sr)
        else:
            os.replace(temp_wav, output_path)
    finally:
        Path(temp_wav).unlink(missing_ok=True)

    return output_path


def format_final_report_to_md(report: Any, final_sections: Any = None) -> str:
    """Преобразует отчет в Markdown для UI и экспорта."""

    if isinstance(report, str):
        lines: list[str] = []
        lines.append("# 📊 Встреча")
        lines.append("")
        lines.append("## 📋 Краткое содержание")
        lines.append("")
        lines.append(report or "")
        lines.append("")

        if final_sections:
            lines.append("---")
            lines.append("")
            lines.append("## 🧾 Детализация")
            lines.append("")
            for item in final_sections:
                if isinstance(item, dict):
                    title = (
                        item.get("title")
                        or item.get("section_name")
                        or item.get("heading")
                        or "Раздел"
                    )
                    text = (
                        item.get("text")
                        or item.get("summary")
                        or item.get("content")
                        or item.get("section")
                        or ""
                    )
                    lines.append(f"### {title}")
                    lines.append("")
                    if text:
                        lines.append(str(text))
                        lines.append("")
                else:
                    title = (
                        getattr(item, "title", None)
                        or getattr(item, "section_name", None)
                        or getattr(item, "heading", None)
                        or "Раздел"
                    )
                    text = (
                        getattr(item, "text", None)
                        or getattr(item, "summary", None)
                        or getattr(item, "content", None)
                        or getattr(item, "section", None)
                        or ""
                    )
                    lines.append(f"### {title}")
                    lines.append("")
                    if text:
                        lines.append(str(text))
                        lines.append("")

        return "\n".join(lines)

    if hasattr(report, "model_dump"):
        return str(report)

    return str(report or "")
