"""Модели семейства Parakeet в сборке для sherpa-onnx."""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from huggingface_hub import snapshot_download

from .. import audio
from ..transcript import Transcript, Word, words_from_tokens
from .chunks import chunked
from .registry import Spec

_CHUNK_SECONDS = 25  # память растёт вместе с длиной куска


class Sherpa:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        folder = Path(snapshot_download(spec.model, revision=spec.revision))
        self.model = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(folder / "encoder.onnx"),
            decoder=str(folder / "decoder.onnx"),
            joiner=str(folder / "joiner.onnx"),
            tokens=str(folder / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=min(8, os.cpu_count() or 4),
        )

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        started = time.monotonic()
        words: list[Word] = []
        with chunked(path, _CHUNK_SECONDS, ".wav") as parts:
            for part, span in parts:
                stream = self.model.create_stream()
                stream.accept_waveform(audio.SAMPLE_RATE, _samples(part))
                self.model.decode_stream(stream)
                answer = stream.result
                words += words_from_tokens(
                    list(answer.tokens), [span.start + t for t in answer.timestamps], span.end
                )
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
        )


def _samples(path: Path) -> np.ndarray:
    with wave.open(str(path)) as handle:
        return (
            np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        )


def create(spec: Spec) -> Sherpa:
    return Sherpa(spec)
