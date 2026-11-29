# Recap Studio

Веб-приложение для расшифровки совещаний, лекций, интервью и переговоров. React отвечает за загрузку файлов, запись с микрофона и просмотр результатов. Python API обрабатывает аудио через WhisperX, разделяет реплики по дикторам и передаёт транскрипт в LangGraph для анализа. Отчёт и полный транскрипт можно скачать в Markdown, DOCX и PDF.

[Полная техническая документация](docs/TECHNICAL_GUIDE.md): архитектура, нейросетевой конвейер, API, хранение и эксплуатация.

## Возможности

- Аудио- и видеофайлы распространённых форматов, запись микрофона в браузере.
- Транскрипт с временными метками и дикторами; переименование дикторов после обработки.
- Краткое содержание, темы с таймкодами, решения, поручения и открытые вопросы.
- Проверка извлечённых пунктов по цитатам из исходных реплик.
- Фоновые задания с прогрессом; результаты сохраняются в SQLite и доступны после обновления страницы.
- Анализ длинной записи частями с ограниченным параллелизмом и кратким финальным синтезом.

## Быстрый старт (Windows, PowerShell)

Нужны Python 3.11–3.13, Node.js 20.19+ или 22+, FFmpeg в `PATH`, ключ OpenRouter. Для разделения дикторов также нужен `HF_TOKEN` и доступ к моделям [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) и [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0). Первый запуск скачивает модели и может занять время. Версия WhisperX 3.8.5 пока [не поддерживает Python 3.14](https://pypi.org/project/whisperx/3.8.5/).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Заполните OPENROUTER_API_KEY и HF_TOKEN в .env
npm.cmd --prefix frontend ci
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Во втором терминале запустите `npm.cmd --prefix frontend run dev` и откройте адрес Vite, обычно `http://localhost:5173`. Vite передаёт `/api` на порт 8000. Для единого веб-сервера соберите фронтенд командой `npm.cmd --prefix frontend run build` и откройте `http://127.0.0.1:8000`.

Если `py -3.11` не находит уже установленный Python 3.11, создайте окружение его полным путём. На текущем компьютере: `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv`.

На этом компьютере используется NVIDIA RTX 3050 и CUDA-сборка PyTorch 2.8.0 для CUDA 12.8. Для нового окружения установите её из [официального индекса PyTorch](https://pytorch.org/get-started/previous-versions/):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

В `.env` установлено `WHISPER_DEVICE=cuda`: приложение выдаст ошибку, если CUDA недоступна, вместо незаметного перехода на CPU. Faster-Whisper также требует [cuBLAS для CUDA 12 и cuDNN 9](https://github.com/SYSTRAN/faster-whisper#gpu); в Windows каталоги их DLL должны быть доступны загрузчику. `WHISPER_MODEL` задаёт размер модели распознавания (по умолчанию `small`). Для среды без GPU явно задайте `WHISPER_DEVICE=cpu`; такая обработка займёт больше времени.

## Настройки

Шаблон параметров находится в [.env.example](.env.example). Ключ OpenRouter хранится только на сервере. По умолчанию анализ использует [Gemini 2.5 Flash Lite](https://openrouter.ai/google/gemini-2.5-flash-lite) и резервный [GPT-6 Luna](https://openrouter.ai/openai/gpt-6-luna). Основная модель поддерживает структурированный вывод и стоит $0.10/$0.40 за 1 млн входных/выходных токенов; резервная применяется при сбое. `LLM_CONCURRENCY` ограничивает число одновременных запросов для длинных записей. Итоговая стоимость зависит от длительности записи и объёма текста.

`HF_TOKEN` требуется для разделения дикторов. Если его нет, распознавание и отчёт возможны, но метки дикторов могут остаться неопределёнными. Чтобы не передавать встречи внешнему провайдеру, необходимо заменить облачную LLM на локальную реализацию; текущая конфигурация отправляет текст транскрипта в OpenRouter.

## API и хранение

- `POST /api/jobs` — файл и необязательные `meeting_date`, `language`, `reduce_noise`; возвращает ID задания.
- `GET /api/jobs/{id}` — статус, прогресс, транскрипт и отчёт.
- `PATCH /api/jobs/{id}/speakers` — переименование дикторов.
- `GET /api/jobs/{id}/media` — исходный файл для прослушивания.
- `GET /api/jobs/{id}/export/md|docx|pdf` — итоговый отчёт и транскрипт.

Задания и исходные медиа хранятся в `data/jobs` (настраивается через `JOBS_DIR`). Сервер запускается с одним worker-процессом: это предотвращает одновременную загрузку нескольких копий больших моделей в память. Docker-запуск описан в [DOCKER.md](DOCKER.md).

## Тестовая запись

Русская аудиозапись длительностью 20:57 находится в `data/test_audio/ru_russia_demographics_20m57s.ogg`. Это озвученный раздел статьи «Россия» с [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Ru-Russia_part_5_Demographics_and_Language.ogg) под лицензией CC BY-SA 3.0. Полная атрибуция и контрольная сумма записаны в `data/test_audio/SOURCE.md`. Каталог `data/` исключён из Git, поэтому запись нужно скачивать отдельно на другом компьютере.

Полный локальный прогон API, WhisperX, LangGraph и экспорта запускается из корня проекта. На CPU модель `tiny` ускоряет проверку, но распознаёт менее точно, чем штатная `small`. Каждый запуск создаёт отдельный каталог результатов в `data/test_runs/`.

```powershell
$env:WHISPER_MODEL = 'tiny'
.\.venv\Scripts\python.exe -m scripts.verify_audio data/test_audio/ru_russia_demographics_20m57s.ogg --min-last-end 1000 --min-turns 20 --require-diarization
```
