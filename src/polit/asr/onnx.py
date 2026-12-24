"""Открытые модели NVIDIA NeMo через onnx-asr: без PyTorch, хватает обычного процессора."""

from __future__ import annotations

import math
import time
from pathlib import Path

import onnx_asr

from .. import audio
from ..transcript import Transcript, Word, words_from_tokens
from .chunks import chunked
from .registry import Spec

_CHUNK_SECONDS = 25


class OnnxModel:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.model = onnx_asr.load_model(spec.model, revision=spec.revision).with_timestamps()

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        started = time.monotonic()
        words: list[Word] = []
        with chunked(path, _CHUNK_SECONDS, ".wav") as parts:
            for part, span in parts:
                answer = self.model.recognize(str(part))
                words += words_from_tokens(
                    list(answer.tokens or []),
                    [span.start + t for t in answer.timestamps or []],
                    span.end,
                    [math.exp(p) for p in answer.logprobs] if answer.logprobs else None,
                )
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
        )


def create(spec: Spec) -> OnnxModel:
    return OnnxModel(spec)
