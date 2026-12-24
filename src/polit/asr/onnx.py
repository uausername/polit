"""Открытые модели NVIDIA NeMo через onnx-asr: без PyTorch, хватает обычного процессора."""

from __future__ import annotations

import time
from pathlib import Path

import onnx_asr

from .. import audio
from ..transcript import Transcript, Word, words_from_text
from .chunks import chunked
from .registry import Spec

_CHUNK_SECONDS = 25


class OnnxModel:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.model = onnx_asr.load_model(spec.model, **spec.options)

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        started = time.monotonic()
        words: list[Word] = []
        with chunked(path, _CHUNK_SECONDS, ".wav") as parts:
            for part, span in parts:
                words += words_from_text(self.model.recognize(str(part)), span.start, span.end)
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
            meta={"timings": "estimated"},
        )


def create(spec: Spec) -> OnnxModel:
    return OnnxModel(spec)
