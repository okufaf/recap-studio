import logging
import os
from contextlib import asynccontextmanager
from ssl import create_default_context

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

log = logging.getLogger(__name__)
_DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
_DEFAULT_FALLBACK = "openai/gpt-6-luna"
_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def _options():
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY не задан. Укажите ключ в файле .env.")
    return {
        "api_key": key,
        "base_url": os.getenv("OPENROUTER_BASE_URL", "").strip() or _DEFAULT_BASE_URL,
        "timeout": 90,
        "max_retries": 1,
    }


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("LLM", "").strip() or _DEFAULT_MODEL,
        temperature=temperature,
        **_options(),
    )


@asynccontextmanager
async def llm_session():
    options = _options()
    primary = os.getenv("LLM", "").strip() or _DEFAULT_MODEL
    fallback = os.getenv("LLM_FALLBACK", _DEFAULT_FALLBACK).strip()
    bundle = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
    verify = create_default_context(cafile=bundle) if bundle else True
    if os.getenv("SSL_VERIFY", "true").strip().lower() in {"0", "false", "no"}:
        verify = False
    timeout = httpx.Timeout(options["timeout"], connect=20)
    with httpx.Client(timeout=timeout, verify=verify) as sync_client:
        async with httpx.AsyncClient(timeout=timeout, verify=verify) as async_client:
            models = [
                ChatOpenAI(
                    model=name, http_client=sync_client,
                    http_async_client=async_client, **options,
                )
                for name in dict.fromkeys(name for name in (primary, fallback) if name)
            ]
            chains = {}

            async def invoke(schema, system: str, content: str):
                from langchain_core.messages import HumanMessage, SystemMessage

                for index, model in enumerate(models):
                    try:
                        key = (index, schema)
                        if key not in chains:
                            chains[key] = model.with_structured_output(schema, method="json_schema")
                        parsed = await chains[key].ainvoke([
                            SystemMessage(content=system + "\nВерни строго JSON-объект по указанной схеме."),
                            HumanMessage(content=content),
                        ])
                        if parsed is None:
                            raise ValueError("OpenRouter returned no structured output")
                        return parsed
                    except Exception as exc:
                        if index == len(models) - 1:
                            raise RuntimeError("OpenRouter не удалось обработать транскрипт.") from exc
                        log.warning("OpenRouter model %s failed (%s), trying fallback", primary, type(exc).__name__)

            yield invoke
