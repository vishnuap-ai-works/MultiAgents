"""Environment, CLI, and OpenAI / Ollama provider configuration helper."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

SUPPORTED_PROVIDERS = ("openai", "ollama")

_PLACEHOLDER_KEYS = {
    "",
    "your-openai-api-key-here",
    "sk-...",
    "changeme",
}

_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
_DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
_DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
_DEFAULT_OLLAMA_API_KEY = "ollama"


@dataclass(frozen=True)
class DemoConfig:
    """Resolved runtime configuration for a multi-agent demo script."""

    mock_mode: bool
    provider: str
    prompt: str
    api_key: str | None
    base_url: str | None
    model: str
    ollama_host: str | None = None

    def client_kwargs(self) -> dict[str, str]:
        """Return api_key and optional base_url kwargs for OpenAI-compatible clients."""
        kwargs: dict[str, str] = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return kwargs

    def chat_kwargs(self) -> dict[str, object]:
        """Return model, api_key, and optional base_url kwargs for chat clients."""
        return {"model": self.model, **self.client_kwargs()}


def _clean_secret(value: str | None) -> str | None:
    raw = (value or "").strip()
    return None if raw in _PLACEHOLDER_KEYS else raw


def _normalize_ollama_urls(raw_url: str) -> tuple[str, str]:
    """Normalize an Ollama URL into (host_url, openai_compat_v1_url)."""
    candidate = raw_url.strip() or _DEFAULT_OLLAMA_BASE_URL
    if "://" not in candidate:
        candidate = f"http://{candidate}"

    parts = urlsplit(candidate)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        host_path = path[:-3].rstrip("/")
        v1_path = path
    else:
        host_path = path
        v1_path = f"{path}/v1"

    host_url = urlunsplit((parts.scheme, parts.netloc, host_path, parts.query, parts.fragment))
    v1_url = urlunsplit((parts.scheme, parts.netloc, v1_path, parts.query, parts.fragment))
    return host_url, v1_url


def _resolve_provider(
    cli_provider: str | None,
    raw_openai_key: str | None,
    raw_openai_base_url: str | None,
) -> str:
    raw_provider = (cli_provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    if not raw_provider:
        if (
            not raw_openai_key
            and raw_openai_base_url
            and ("11434" in raw_openai_base_url or "ollama" in raw_openai_base_url.lower())
        ):
            return "ollama"
        return "openai"

    if raw_provider not in SUPPORTED_PROVIDERS:
        print(
            f"\n[ERROR] Unsupported LLM_PROVIDER='{raw_provider}'. "
            f"Expected one of: {', '.join(SUPPORTED_PROVIDERS)}.\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return raw_provider


def load_demo_config(description: str, default_prompt: str) -> DemoConfig:
    """Load .env settings (OpenAI or Ollama) and parse CLI arguments."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path, override=False)

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run end-to-end through the real framework runtime using deterministic mock LLM responses (no API key required).",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Override LLM_PROVIDER from .env ('openai' or 'ollama').",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the provider model name from .env (OPENAI_MODEL or OLLAMA_MODEL).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=default_prompt,
        help="Custom user prompt for the multi-agent workflow.",
    )
    args = parser.parse_args()

    openai_key = _clean_secret(os.getenv("OPENAI_API_KEY"))
    openai_base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
    provider = _resolve_provider(args.provider, openai_key, openai_base_url)

    ollama_host: str | None = None
    if provider == "ollama":
        raw_ollama_url = (
            os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or openai_base_url
            or _DEFAULT_OLLAMA_BASE_URL
        )
        ollama_host, base_url = _normalize_ollama_urls(raw_ollama_url)
        api_key = _clean_secret(os.getenv("OLLAMA_API_KEY")) or _DEFAULT_OLLAMA_API_KEY
        raw_model = (args.model or os.getenv("OLLAMA_MODEL") or _DEFAULT_OLLAMA_MODEL).strip()
        if raw_model.lower().startswith("ollama/"):
            raw_model = raw_model[len("ollama/") :].strip()
        model = raw_model or _DEFAULT_OLLAMA_MODEL
    else:
        api_key = openai_key
        base_url = openai_base_url
        model = (
            args.model or os.getenv("OPENAI_MODEL") or _DEFAULT_OPENAI_MODEL
        ).strip() or _DEFAULT_OPENAI_MODEL

        if not args.mock and not api_key:
            print(
                "\n[ERROR] OPENAI_API_KEY is not set (or still uses a placeholder in .env).\n"
                "  - To run with OpenAI: set OPENAI_API_KEY (and optional OPENAI_BASE_URL) in .env\n"
                "  - To run with local Ollama: set LLM_PROVIDER=ollama (and OLLAMA_MODEL) in .env\n"
                "  - To run offline without a live LLM: pass --mock\n",
                file=sys.stderr,
            )
            sys.exit(1)

    if args.mock:
        mode_label = f"MOCK (offline deterministic LLM; .env provider={provider})"
    elif provider == "ollama":
        mode_label = f"LIVE (provider=ollama, model={model}, base_url={base_url})"
    else:
        mode_label = (
            f"LIVE (provider=openai, model={model}, "
            f"base_url={base_url or 'default OpenAI'})"
        )

    print(f"=== {description} ===")
    print(f"Mode: {mode_label}")
    print(f"Prompt: {args.prompt}\n")

    return DemoConfig(
        mock_mode=args.mock,
        provider=provider,
        prompt=args.prompt,
        api_key=api_key,
        base_url=base_url,
        model=model,
        ollama_host=ollama_host,
    )
