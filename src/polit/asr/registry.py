"""Каталог моделей. Новая модель или язык добавляются записью в MODELS и, если нужно, адаптером."""

from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass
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
    revision: str | None = None  # закреплённая версия весов: без неё результаты не повторить
    usd_per_hour: float | None = None  # None — модель работает на своём компьютере
    env: str | None = None
    package: str = ""
    accepts_terms: bool = False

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
            key="parakeet-uk",
            title="Parakeet UK v3",
            adapter="sherpa",
            model="mapinin/parakeet-tdt-0.6b-v3-uk-fp32-onnx",
            revision="1bed4fa2a1da951015cc1cbdf60f6ab9e5f32e29",
            licence="CC BY 4.0",
            package="sherpa_onnx",
        ),
        Spec(
            key="fastconformer-uk",
            title="NVIDIA FastConformer uk",
            adapter="onnx",
            model="OpenVoiceOS-Model-Exports/stt_ua_fastconformer_hybrid_large_pc_onnx",
            revision="d7ffacec32e95786d22f3c7417348fa6f5a02c98",
            licence="CC BY 4.0",
            package="onnx_asr",
        ),
        Spec(
            key="parakeet-v3",
            title="NVIDIA Parakeet TDT 0.6B v3",
            adapter="onnx",
            model="nemo-parakeet-tdt-0.6b-v3",
            revision="14bad591109f9512ad41f964d38c55b3c5d4a67e",
            licence="CC BY 4.0",
            package="onnx_asr",
        ),
        Spec(
            key="whisper-v3",
            title="Whisper large-v3",
            adapter="whisper",
            model="Systran/faster-whisper-large-v3",
            revision="edaa852ec7e145841d8ffdb056a99866b5f0a478",
            licence="Apache 2.0",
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
