"""Получение звука: ссылка (YouTube и другие сайты через yt-dlp) или файл на диске."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import audio
from .errors import PolitError

_BLOCKED = re.compile(r"not a bot|confirm you|HTTP Error 403|HTTP Error 429", re.I)


@dataclass(slots=True)
class Source:
    id: str
    title: str
    path: Path
    duration: float
    origin: str
    chapters: list[dict] = field(default_factory=list)


def is_url(value: str) -> bool:
    return bool(re.match(r"https?://", value, re.I))


def fetch(origin: str, library: Path) -> Source:
    """Возвращает источник; уже скачанная ссылка второй раз не скачивается."""
    return _from_url(origin, library) if is_url(origin) else _from_file(Path(origin).expanduser())


def _from_file(path: Path) -> Source:
    if not path.is_file():
        raise PolitError(f"Файл не найден: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return Source(
        id=digest.hexdigest()[:12],
        title=path.stem,
        path=path.resolve(),
        duration=audio.duration(path),
        origin=str(path),
    )


def _from_url(url: str, library: Path) -> Source:
    key = hashlib.sha256(url.encode()).hexdigest()[:12]
    folder = library / key
    card = folder / "source.json"
    if card.is_file():
        raw = json.loads(card.read_text(encoding="utf-8"))
        if (folder / raw["path"]).is_file():
            return Source(**{**raw, "path": folder / raw["path"]})

    import yt_dlp

    folder.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(folder / "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # YouTube проверяет скачивающего кодом на JavaScript; без движка часть форматов недоступна.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    try:
        with yt_dlp.YoutubeDL(options) as loader:
            info = loader.extract_info(url, download=True)
            path = Path(loader.prepare_filename(info))
    except yt_dlp.utils.DownloadError as exc:
        reason = re.sub(r"\x1b\[[\d;]*m", "", str(exc))
        if _BLOCKED.search(reason):
            raise PolitError(
                "Сайт не отдал звук. Так бывает на серверах и в облаках: запустите polit на домашнем "
                "компьютере, обновите yt-dlp или передайте уже скачанный аудиофайл."
            ) from exc
        raise PolitError(f"Не удалось скачать звук: {reason}") from exc

    source = Source(
        id=key,
        title=info.get("title") or key,
        path=path,
        duration=audio.duration(path),
        origin=url,
        chapters=[
            {"title": c.get("title", ""), "start": c.get("start_time"), "end": c.get("end_time")}
            for c in info.get("chapters") or []
        ],
    )
    card.write_text(
        json.dumps({**asdict(source), "path": path.name}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return source
