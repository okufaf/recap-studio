import gc
import logging
import os
import ssl
import warnings
from pathlib import Path

import pandas as pd
import requests
import torch
import whisperx
from dotenv import load_dotenv
from pyannote.audio import Pipeline

from src.config import Config

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s — %(message)s"
)
log = logging.getLogger(__name__)

config = Config()

_INSECURE_SSL_ENABLED = False


def _is_ssl_error(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = current.__class__.__name__
        message = str(current).lower()
        if "ssl" in name.lower() or "certificate" in message or "certverify" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _enable_insecure_hf_ssl() -> None:
    """Отключает проверку SSL для Hugging Face / requests.

    Нужно в корпоративных сетях, где прокси подменяет сертификат на self-signed.
    Если задан REQUESTS_CA_BUNDLE или SSL_CERT_FILE — используется корпоративный CA.
    """
    global _INSECURE_SSL_ENABLED
    if _INSECURE_SSL_ENABLED:
        return

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    ca_bundle = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
    verify_setting: bool | str = False
    if ca_bundle and Path(ca_bundle).exists():
        verify_setting = ca_bundle
        log.warning("Hugging Face: используется корпоративный CA-бандл %s", ca_bundle)
    else:
        log.warning(
            "Hugging Face: проверка SSL отключена из-за self-signed сертификата в цепочке. "
            "Чтобы использовать свой CA, задайте REQUESTS_CA_BUNDLE."
        )
        os.environ["PYTHONHTTPSVERIFY"] = "0"
        ssl._create_default_https_context = ssl._create_unverified_context  # noqa: SLF001
        try:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass
        warnings.filterwarnings("ignore", message="Unverified HTTPS request")

    try:
        from huggingface_hub.utils._http import UniqueRequestIdAdapter, configure_http_backend

        def _backend_factory() -> requests.Session:
            session = requests.Session()
            session.verify = verify_setting
            session.mount("http://", UniqueRequestIdAdapter())
            session.mount("https://", UniqueRequestIdAdapter())
            return session

        configure_http_backend(backend_factory=_backend_factory)
    except Exception as exc:
        log.warning("Не удалось перенастроить HTTP-клиент Hugging Face: %s", exc)

    _INSECURE_SSL_ENABLED = True


_ssl_flag = os.getenv("HF_HUB_DISABLE_SSL_VERIFY", "").strip().lower()
if _ssl_flag in {"1", "true", "yes"}:
    _enable_insecure_hf_ssl()
else:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _call_with_ssl_fallback(action, *, description: str):
    try:
        return action()
    except Exception as exc:
        if _INSECURE_SSL_ENABLED or not _is_ssl_error(exc) or _ssl_flag not in {"1", "true", "yes"}:
            raise
        log.warning("%s: ошибка SSL, повтор без проверки сертификата: %s", description, exc)
        _enable_insecure_hf_ssl()
        return action()


class TranscriptionPipeline:
    def __init__(self, whisper_model: str | None = None, device: str | None = None):
        self.device = device or os.getenv("WHISPER_DEVICE") or config["device"]
        if not self.device or self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "WHISPER_DEVICE=cuda, но CUDA недоступна в PyTorch. "
                "Установите CUDA-сборку PyTorch и проверьте драйвер NVIDIA."
            )

        self.model_name = whisper_model or os.getenv("WHISPER_MODEL") or config["models"]["whisper"]
        self.batch_size = config["batch_size"]
        self.language = config["language"]

        self.compute_type = config["compute_type"]
        if self.device == "cpu" and self.compute_type not in ["int8", "int8_float32"]:
            self.compute_type = "int8"
        log.info("WhisperX device=%s, compute_type=%s, model=%s", self.device, self.compute_type, self.model_name)

        diarization_cfg = config.get("diarization", {}) or {}
        self.num_speakers = diarization_cfg.get("num_speakers")
        self.min_speakers = diarization_cfg.get("min_speakers")
        self.max_speakers = diarization_cfg.get("max_speakers")

        self.whisper_model = None
        self.diarize_model = None
        self.align_model = None
        self.align_metadata = None

    def _load_whisper_model(self, *, local_files_only: bool):
        return whisperx.load_model(
            self.model_name,
            self.device,
            language=self.language,
            compute_type=self.compute_type,
            local_files_only=local_files_only,
        )

    def load_whisper(self):
        if self.whisper_model is None:
            log.info("Loading Whisper model...")
            self.free_memory()

            try:
                self.whisper_model = self._load_whisper_model(local_files_only=True)
                log.info("Whisper загружен из локального кэша Hugging Face.")
            except Exception as local_err:
                log.info(
                    "Локальный кэш Whisper недоступен (%s). Пробуем загрузку с huggingface.co...",
                    local_err,
                )
                self.whisper_model = _call_with_ssl_fallback(
                    lambda: self._load_whisper_model(local_files_only=False),
                    description="Загрузка Whisper",
                )

    def load_alignment(self, language_code: str):
        """Загрузка модели выравнивания (alignment)."""
        if self.align_model is None:
            log.info("Loading alignment model for: %s...", language_code)

            def _load(cache_only: bool):
                return whisperx.load_align_model(
                    language_code=language_code,
                    device=self.device,
                    model_cache_only=cache_only,
                )

            try:
                self.align_model, self.align_metadata = _load(True)
                log.info("Модель alignment загружена из локального кэша.")
            except Exception as local_err:
                log.info("Локальный кэш alignment недоступен (%s). Пробуем Hugging Face...", local_err)
                self.align_model, self.align_metadata = _call_with_ssl_fallback(
                    lambda: _load(False),
                    description="Загрузка alignment-модели",
                )

    def diarize(self, waveform, sample_rate, aligned):
        """
        waveform: torch.Tensor shape (channels, time)
        sample_rate: int
        aligned: результат whisperx.align
        """
        try:
            hf_token = os.environ.get("HF_TOKEN")
            if not hf_token:
                log.warning("HF_TOKEN не найден — пропускаем диаризацию")
                return aligned

            if self.diarize_model is None:
                log.info("Loading diarization pipeline...")

                def _load_diarization():
                    return Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        token=hf_token,
                    )

                try:
                    self.diarize_model = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-3.1",
                        token=hf_token,
                        local_files_only=True,
                    )
                    log.info("Diarization pipeline загружен из локального кэша.")
                except TypeError:
                    self.diarize_model = _call_with_ssl_fallback(
                        _load_diarization,
                        description="Загрузка diarization pipeline",
                    )
                except Exception as local_err:
                    log.info("Локальный кэш diarization недоступен (%s). Пробуем Hugging Face...", local_err)
                    self.diarize_model = _call_with_ssl_fallback(
                        _load_diarization,
                        description="Загрузка diarization pipeline",
                    )
                self.diarize_model.to(torch.device(self.device))

            audio_input = {
                "waveform": waveform,  # torch.Tensor (channels, time)
                "sample_rate": sample_rate  # int, обычно 16000
            }

            log.info("Running speaker diarization...")
            diarization_kwargs = {}
            if self.num_speakers is not None:
                diarization_kwargs["num_speakers"] = int(self.num_speakers)
            else:
                if self.min_speakers is not None:
                    diarization_kwargs["min_speakers"] = int(self.min_speakers)
                if self.max_speakers is not None:
                    diarization_kwargs["max_speakers"] = int(self.max_speakers)

            diarization = self.diarize_model(audio_input, **diarization_kwargs)

            # pyannote может вернуть либо Annotation, либо DiarizeOutput (с serialize()).
            if hasattr(diarization, "serialize"):
                serialized = diarization.serialize()
                # Для assign_word_speakers лучше использовать "exclusive" разметку без перекрытий.
                diarize_segments = pd.DataFrame(
                    serialized.get("exclusive_diarization") or serialized.get("diarization", [])
                )
            else:
                annotation = (
                    getattr(diarization, "exclusive_speaker_diarization", None)
                    or getattr(diarization, "speaker_diarization", None)
                    or diarization
                )
                diarize_segments_list: list[dict] = []
                
                for item in annotation.itertracks(yield_label=True):
                    if len(item) == 3:
                        turn, _, speaker = item
                    else:
                        turn, speaker = item

                    diarize_segments_list.append(
                        {
                            "start": float(turn.start),
                            "end": float(turn.end),
                            "speaker": str(speaker),
                        }
                    )
                diarize_segments = pd.DataFrame(diarize_segments_list)

            required_columns = {"start", "end", "speaker"}
            if diarize_segments.empty or not required_columns.issubset(diarize_segments.columns):
                log.warning("Diarization result has unexpected format; returning aligned transcript.")
                return aligned

            return whisperx.assign_word_speakers(
                diarize_segments,
                aligned,
                fill_nearest=False
            )

        except Exception as e:
            log.error(f"Diarization failed: {e}")
            return aligned

    @staticmethod
    def preprocess_audio(path: str, sample_rate: int = 16000):
        """
        Загружает и нормализует аудио, используя стабильный бэкенд WhisperX 
        (напрямую через системный FFmpeg).
        """
        import torch
        import whisperx

        # whisperx.load_audio сам делает ресемплинг в 16кГц, переводит в моно
        # и возвращает чистый numpy-массив float32.
        audio_np = whisperx.load_audio(path)
        if audio_np is None or getattr(audio_np, "size", 0) == 0:
            raise RuntimeError(
                "Аудиофайл пустой или не содержит звука."
            )

        waveform = torch.from_numpy(audio_np).unsqueeze(0)

        max_val = waveform.abs().max()
        if max_val > 0:
            waveform = waveform / max_val

        return waveform, sample_rate

    def transcribe(self, audio_path: str):
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        log.info(f"Preprocessing audio: {audio_path}")
        waveform, sample_rate = self.preprocess_audio(str(audio_path))

        self.load_whisper()

        log.info("Transcribing...")
        audio_np = waveform.squeeze(0).numpy()

        result = self.whisper_model.transcribe(
            audio_np,
            batch_size=self.batch_size,
            language=self.language
        )

        return waveform, sample_rate, result

    def align(self, waveform, sample_rate, result):
        self.load_alignment(result["language"])

        log.info("Aligning...")
        return whisperx.align(
            result["segments"],
            self.align_model,
            self.align_metadata,
            waveform,  # torch.Tensor
            self.device,
            return_char_alignments=False
        )

    @staticmethod
    def free_memory():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _cleanup_models(self):
        """Освобождает все тяжёлые модели после обработки файла."""
        self.whisper_model = None
        self.diarize_model = None
        self.align_model = None
        self.align_metadata = None
        self.free_memory()

    def run(self, audio_path: str, progress=None):
        try:
            if progress:
                progress("transcribing", 18)
            # 1. Получаем исходные waveform, sample_rate и промежуточный result
            waveform, sample_rate, result = self.transcribe(audio_path)
            if progress:
                progress("aligning", 38)
            if not result["segments"]:
                return waveform, sample_rate, result
            try:
                aligned = self.align(waveform, sample_rate, result)
            except ValueError as exc:
                if "align-model" not in str(exc) and "alignment model" not in str(exc).lower():
                    raise
                log.warning("No alignment model for %s, using segment timestamps", result["language"])
                aligned = result

            # Освобождаем память от Whisper перед diarization
            self.whisper_model = None
            self.align_model = None
            self.align_metadata = None

            if isinstance(waveform, torch.Tensor):
                waveform = waveform.cpu()

            del result
            self.free_memory()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # 3. Получаем финальную структуру с диаризацией спикеров
            if progress:
                progress("diarizing", 49)
            final = self.diarize(waveform, sample_rate, aligned)

            return waveform, sample_rate, final

        finally:
            self._cleanup_models()
