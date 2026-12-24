"""Каталог моделей. Новая модель или язык добавляются записью в MODELS и, если нужно, адаптером."""

from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..errors import PolitError
from ..transcript import Transcript


class Recognizer(Protocol):
    def transcribe(self, audio: Path, language: str, terms: list[str]) -> Transcript: ...


@dataclass(frozen=True, slots=True)
class Spec:
    key: str
    title: str
    adapter: str  # модуль внутри polit.asr
    model: str
    licence: str
    usd_per_hour: float | None = None  # None — модель работает на своём компьютере
    env: str | None = None
    package: str = ""
    accepts_terms: bool = False
    options: dict = field(default_factory=dict)

    @property
    def is_cloud(self) -> bool:
        return self.env is not None

    def problem(self) -> str | None:
        """Почему модель сейчас нельзя запустить; None, если можно."""
        if importlib.util.find_spec(self.package) is None:
            extra = "api" if self.is_cloud else "local"
            return f"не установлен пакет, выполните: uv sync --extra {extra}"
        if self.env and not os.environ.get(self.env):
            return f"нет ключа в переменной {self.env}"
        return None

    def load(self) -> Recognizer:
        if problem := self.problem():
            raise PolitError(f"{self.title}: {problem}")
        return importlib.import_module(f"polit.asr.{self.adapter}").create(self)


# Цены за час аудио — ориентир из сторонних обзоров (декабрь 2026), см. docs/research-asr.md.
MODELS: dict[str, Spec] = {
    spec.key: spec
    for spec in [
        Spec(
            key="scribe-v3",
            title="ElevenLabs Scribe v3",
            adapter="elevenlabs_scribe",
            model="scribe_v3",
            licence="закрытая, API",
            usd_per_hour=0.20,
            env="ELEVENLABS_API_KEY",
            package="elevenlabs",
            accepts_terms=True,
        ),
        Spec(
            key="gemini",
            title="Gemini Transcribe 1",
            adapter="gemini",
            model="gemini-transcribe-1",
            licence="закрытая, API",
            usd_per_hour=0.19,
            env="GEMINI_API_KEY",
            package="google.genai",
            accepts_terms=True,
        ),
        Spec(
            key="gpt-transcribe",
            title="OpenAI gpt-transcribe",
            adapter="openai_transcribe",
            model="gpt-transcribe",
            licence="закрытая, API",
            usd_per_hour=0.27,
            env="OPENAI_API_KEY",
            package="openai",
            accepts_terms=True,
        ),
        Spec(
            key="parakeet-v3",
            title="NVIDIA Parakeet TDT 0.6B v3",
            adapter="onnx",
            model="nemo-parakeet-tdt-0.6b-v3",
            licence="CC BY 4.0",
            package="onnx_asr",
        ),
        Spec(
            key="whisper-v3",
            title="Whisper large-v3",
            adapter="whisper",
            model="large-v3",
            licence="Apache 2.0",
            package="faster_whisper",
            accepts_terms=True,
        ),
        Spec(
            key="whisper-turbo",
            title="Whisper large-v3-turbo",
            adapter="whisper",
            model="large-v3-turbo",
            licence="MIT",
            package="faster_whisper",
            accepts_terms=True,
        ),
    ]
}


def get(key: str) -> Spec:
    if key not in MODELS:
        raise PolitError(f"Неизвестная модель «{key}». Доступны: {', '.join(MODELS)}")
    return MODELS[key]


def available() -> list[Spec]:
    return [spec for spec in MODELS.values() if spec.problem() is None]
