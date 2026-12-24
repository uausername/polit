"""Калибровка: совпадают ли наши подсчёты ошибок с опубликованными для FLEURS uk.

    uv run python benchmark/fleurs.py --model parakeet-v3 --model whisper-v3 --clips 100

Для каждой фразы берётся одна запись. Ответы моделей сохраняются, повторный запуск их не пересчитывает.
"""

from __future__ import annotations

import csv
import os
import random
import tarfile
import time
from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import hf_hub_download
from rapidfuzz.distance import Levenshtein

from polit import asr
from polit.evaluation.metrics import evaluate
from polit.evaluation.normalize import words
from polit.transcript import Transcript

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
COLUMNS = ["id", "file", "raw", "normalized", "letters", "samples", "gender"]


def load(folder: Path, count: int, seed: int) -> list[tuple[Path, str]]:
    def get(name: str) -> str:
        return hf_hub_download("google/fleurs", f"data/uk_ua/{name}", repo_type="dataset", revision=REVISION)

    with open(get("test.tsv"), encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, COLUMNS, delimiter="\t", quoting=csv.QUOTE_NONE))
    rng = random.Random(seed)
    rng.shuffle(rows)
    chosen = list({row["id"]: row for row in rows}.values())[:count]
    wanted = {row["file"] for row in chosen if not (folder / row["file"]).is_file()}
    if wanted:
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(get("audio/test.tar.gz")) as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in wanted:
                    (folder / name).write_bytes(archive.extractfile(member).read())
    return [(folder / row["file"], row["raw"]) for row in chosen]


def main(
    model: Annotated[list[str], typer.Option("--model", "-m")],
    clips: int = 100,
    seed: int = 0,
) -> None:
    root = Path(os.environ.get("POLIT_HOME", "data")) / "fleurs-uk"
    samples = load(root / "audio", clips, seed)
    print("| Модель | Фраз | Слов | Ошибки в словах | Пунктуация F1 | Скорость |\n|---|---|---|---|---|---|")
    for key in model:
        recognizer = None
        errors = total = 0
        heard: list[Transcript] = []
        for path, reference in samples:
            saved = root / key / f"{path.stem}.json"
            if saved.is_file():
                answer = Transcript.load(saved)
            else:
                recognizer = recognizer or asr.get(key).load()
                for attempt in range(3):
                    try:
                        answer = recognizer.transcribe(path, "uk", [])
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(5 * 2**attempt)
                answer.save(saved)
            heard.append(answer)
            want = words(reference)
            errors += Levenshtein.distance(want, words(answer.text))
            total += len(want)
        marks = evaluate("\n".join(r for _, r in samples), "\n".join(t.text for t in heard)).punctuation_f1
        speed = sum(t.audio_seconds for t in heard) / sum(t.elapsed_seconds for t in heard)
        print(
            f"| {key} | {len(samples)} | {total} | {errors / total:.2%} | {marks:.1%} | ×{speed:.1f} |",
            flush=True,
        )


if __name__ == "__main__":
    typer.run(main)
