import random
import zipfile

import pytest

from polit.errors import PolitError
from polit.evaluation.reference import Book, read_book

SYLLABLES = ["ба", "ве", "ги", "до", "жу", "зі", "ка", "ле", "мо", "ну", "по", "ра", "се", "ти", "хо"]


@pytest.fixture(scope="module")
def book():
    rng = random.Random(1)
    vocabulary = ["".join(rng.choices(SYLLABLES, k=rng.randint(1, 3))) for _ in range(900)]
    return Book(" ".join(rng.choices(vocabulary, k=20_000)))


def heard(book, start, end, every=12):
    """Отрывок, в котором каждое двенадцатое слово расслышано неверно."""
    return " ".join("щось" if i % every == 5 else book.tokens[i].norm for i in range(start, end))


@pytest.mark.parametrize("start", [0, 7_000, 18_500])
def test_finds_the_excerpt(book, start):
    assert book.locate([heard(book, start, start + 1500)]) == (start, start + 1500)


def test_one_lazy_model_does_not_shrink_the_reference(book):
    full = heard(book, 5_000, 6_000)
    lazy = heard(book, 5_200, 6_000)
    assert book.locate([full, lazy, full]) == (5_000, 6_000)


def test_unrelated_text_is_not_found(book):
    assert book.locate(["зовсім інший текст про щось далеке й невідоме"]) is None


def test_excerpt_keeps_punctuation_and_numbers():
    b = Book("— Ні, — сказав він. Минуло 25 років!")
    assert b.excerpt(0, len(b.tokens)) == "Ні, — сказав він. Минуло 25 років!"


def test_reads_epub_in_spine_order(tmp_path):
    path = tmp_path / "book.epub"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfile full-path="OPS/book.opf"/></container>')
        z.writestr(
            "OPS/book.opf",
            '<package><manifest><item id="b" href="two.xhtml"/><item href="%D0%BE.xhtml" id="a"/></manifest>'
            '<spine><itemref idref="a"/><itemref linear="yes" idref="b"/></spine></package>',
        )
        z.writestr(
            "OPS/о.xhtml", "<html><head><title>x</title></head><body><p>Пер<b>ший</b></p></body></html>"
        )
        z.writestr("OPS/two.xhtml", "<body><p>Другий &amp; третій</p><p>Кінець</p></body>")
    assert read_book(path) == "Перший\nДругий & третій\nКінець"


def test_reads_cp1251_fb2(tmp_path):
    path = tmp_path / "book.fb2"
    markup = '<?xml version="1.0" encoding="windows-1251"?><FictionBook><description>опис</description>'
    path.write_bytes((markup + "<body><p>Їжак і ґава</p></body></FictionBook>").encode("cp1251"))
    assert read_book(path) == "Їжак і ґава"


def test_unsupported_format(tmp_path):
    path = tmp_path / "book.pdf"
    path.write_bytes(b"%PDF")
    with pytest.raises(PolitError, match="EPUB, FB2"):
        read_book(path)
