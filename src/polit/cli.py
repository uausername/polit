"""Команды polit."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Annotated

import typer

from . import asr, audio, trial
from .errors import PolitError
from .fetch import fetch

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Украинская аудиокнига по ссылке → выверенный текст → EPUB.",
)


def _home() -> Path:
    return Path(os.environ.get("POLIT_HOME", "data"))


def _config() -> dict:
    path = _home() / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _remember(**values) -> None:
    path = _home() / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_config(), **values}, ensure_ascii=False, indent=1), encoding="utf-8")


def _friendly[**P, R](command: Callable[P, R]) -> Callable[P, R]:
    @wraps(command)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return command(*args, **kwargs)
        except PolitError as exc:
            typer.secho(str(exc), fg="red", err=True)
            raise typer.Exit(1) from exc

    return wrapper


def _trial(folder: Path | None) -> trial.Trial:
    chosen = folder or (Path(last) if (last := _config().get("last_trial")) else None)
    if chosen is None:
        raise PolitError("Сначала запустите пробу: polit try <ссылка или файл>")
    return trial.Trial.load(chosen)


@app.command()
def models() -> None:
    """Показать модели распознавания и готовность каждой к запуску."""
    for spec in asr.MODELS.values():
        price = f"около ${spec.usd_per_hour:.2f} за час" if spec.usd_per_hour else "бесплатно, свой компьютер"
        typer.echo(f"{spec.key:16}{spec.title} · {price} · {spec.licence}")
        typer.echo(f"{'':16}{spec.problem() or 'готова'}")


@app.command("try")
@_friendly
def try_(
    source: Annotated[str, typer.Argument(help="Ссылка или путь к аудиофайлу")],
    model: Annotated[
        list[str] | None,
        typer.Option("--model", "-m", help="Какие модели сравнить; по умолчанию все готовые"),
    ] = None,
    clip: Annotated[
        list[str] | None, typer.Option(help="Отрывок «начало+длина», например 12:30+10:00; можно несколько")
    ] = None,
    terms: Annotated[
        Path | None,
        typer.Option(help="Файл со словами книги, по одному в строке: имена, места, редкие слова"),
    ] = None,
    language: Annotated[str, typer.Option(help="Код языка записи")] = "uk",
) -> None:
    """Распознать отрывки несколькими моделями и собрать страницу слепого сравнения."""
    keys = [asr.get(k).key for k in model] if model else [s.key for s in asr.available()]
    if not keys:
        raise PolitError("Ни одна модель не готова к запуску. Причины покажет команда: polit models")
    vocabulary = []
    if terms:
        if not terms.is_file():
            raise PolitError(f"Файл не найден: {terms}")
        lines = (line.strip() for line in terms.read_text(encoding="utf-8").splitlines())
        vocabulary = list(dict.fromkeys(filter(None, lines)))

    found = fetch(source, _home() / "audio")
    typer.echo(f"{found.title}, {audio.format_time(found.duration)}")
    clips = [trial.parse_clip(c, found.duration) for c in clip or []] or trial.default_clips(found.duration)
    variants = trial.plan_variants(keys, vocabulary)
    hours = sum(c.length for c in clips) / 3600
    cost = hours * sum(asr.get(v.removesuffix(trial.TERMS_SUFFIX)).usd_per_hour or 0 for v in variants)
    typer.echo(f"Отрывков: {len(clips)}, вариантов: {len(variants)}, платные модели — около ${cost:.2f}")

    session = trial.prepare(found, clips, language, _home() / "trials")
    if not trial.run(session, variants, vocabulary, typer.echo):
        raise PolitError("Ни одна модель не справилась, сравнивать нечего")
    from .evaluation import compare

    page = compare.build(session)
    _remember(last_trial=str(session.folder))
    typer.secho(f"Откройте в браузере: {page.resolve()}", fg="green")


@app.command()
@_friendly
def score(
    book: Annotated[Path, typer.Argument(help="Текст того же перевода: EPUB, FB2, HTML или TXT")],
    folder: Annotated[
        Path | None, typer.Option("--trial", help="Папка пробного запуска; по умолчанию последний")
    ] = None,
    errors: Annotated[bool, typer.Option(help="Показать частые ошибки каждой модели")] = False,
) -> None:
    """Посчитать ошибки моделей по точному тексту книги."""
    from .evaluation import scoring
    from .evaluation.reference import Book, read_book

    scores = scoring.score(_trial(folder), Book(read_book(book)))
    typer.echo(f"Слов в эталоне: {scores[0].report.words}\n")
    typer.echo(scoring.markdown(scores))
    if errors:
        for s in scores:
            listed = ", ".join(f"{want} → {got} ({n})" for want, got, n in s.report.top_errors)
            typer.echo(f"\n{s.variant}: {listed or 'замен нет'}")


@app.command()
@_friendly
def use(
    choice: Annotated[str, typer.Argument(help="Буква варианта со страницы сравнения или имя модели")],
    folder: Annotated[
        Path | None, typer.Option("--trial", help="Папка пробного запуска; по умолчанию последний")
    ] = None,
) -> None:
    """Закрепить модель, качество которой вас устроило."""
    if choice.removesuffix(trial.TERMS_SUFFIX) in asr.MODELS:
        variant = choice
    else:
        by_letter = {letter: v for v, letter in _trial(folder).letters.items()}
        if choice.upper() not in by_letter:
            raise PolitError(f"Нет варианта «{choice}». Есть: {', '.join(sorted(by_letter))}")
        variant = by_letter[choice.upper()]
    _remember(model=variant)
    title = asr.get(variant.removesuffix(trial.TERMS_SUFFIX)).title
    extra = " со словарём книги" if variant.endswith(trial.TERMS_SUFFIX) else ""
    typer.secho(f"Выбрана модель: {title}{extra}", fg="green")
