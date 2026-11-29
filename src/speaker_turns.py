import math
from collections import Counter


def _time(value, fallback: float = 0.0) -> float:
    if isinstance(value, (float, int)) and math.isfinite(value):
        return max(0.0, float(value))
    return fallback


def speaker_turns(segments: list[dict]) -> list[dict]:
    """Preserve diarization labels and use word boundaries for speaker changes."""
    turns = []
    for segment in segments:
        words = segment.get("words") or []
        speaker_counts = Counter(word["speaker"] for word in words if word.get("speaker"))
        fallback = segment.get("speaker")
        if not fallback:
            fallback = speaker_counts.most_common(1)[0][0] if speaker_counts else "SPEAKER_UNKNOWN"

        start = _time(segment.get("start"))
        end = max(start, _time(segment.get("end"), start))
        text = (segment.get("text") or "").strip()
        if len(speaker_counts) <= 1:
            if text:
                turns.append({"speaker": fallback, "start": start, "end": end, "text": text})
            continue

        current = None
        cursor = start
        for word in words:
            token = (word.get("word") or "").strip()
            if not token:
                continue
            speaker = word.get("speaker") or (current["speaker"] if current else fallback)
            word_start = _time(word.get("start"), cursor)
            word_end = max(word_start, _time(word.get("end"), word_start))
            cursor = word_end
            if current is not None and current["speaker"] == speaker:
                current["end"] = max(current["end"], word_end)
                current["text"] += " " + token
            else:
                current = {"speaker": speaker, "start": word_start, "end": word_end, "text": token}
                turns.append(current)

    return sorted(turns, key=lambda turn: turn["start"])
