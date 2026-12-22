"""check_encoding / change_encoding (stylo's check.encoding / change.encoding)."""
import pytest

from pystylo import EncodingReport, change_encoding, check_encoding


def _write(path, text, encoding):
    with open(path, "w", encoding=encoding) as fh:
        fh.write(text)


def test_check_encoding_reports_dominant_and_outliers(tmp_path):
    # three UTF-8 files (majority) + one Latin-1 file (outlier), all non-ASCII.
    for i in range(3):
        _write(tmp_path / f"utf{i}.txt", "café crème brûlée\n", "utf-8")
    _write(tmp_path / "latin.txt", "café crème brûlée\n", "iso-8859-1")

    rep = check_encoding(str(tmp_path))
    assert isinstance(rep, EncodingReport)
    assert len(rep.per_file) == 4
    # the Latin-1 file is detected as a different encoding from the UTF-8 files
    assert rep.per_file["latin.txt"] != rep.per_file["utf0.txt"]
    assert rep.dominant == rep.per_file["utf0.txt"]  # 3 vs 1
    assert not rep.consistent
    assert list(rep.outliers) == ["latin.txt"]


def test_check_encoding_no_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_encoding(str(tmp_path))


def test_change_encoding_roundtrip(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _write(src / "a.txt", "café crème\n", "iso-8859-1")
    out = tmp_path / "out"

    returned = change_encoding(str(src), str(out), to="utf-8", from_encoding="iso-8859-1")
    assert returned == str(out)
    # file is now valid UTF-8 with identical text (content + newline preserved)
    with open(out / "a.txt", encoding="utf-8") as fh:
        assert fh.read() == "café crème\n"


def test_change_encoding_autodetect(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _write(src / "a.txt", "naïve façade\n", "utf-8")
    out = tmp_path / "out"
    change_encoding(str(src), str(out), to="utf-8")  # from_encoding guessed
    with open(out / "a.txt", encoding="utf-8") as fh:
        assert fh.read() == "naïve façade\n"


def test_change_encoding_refuses_in_place(tmp_path):
    _write(tmp_path / "a.txt", "x\n", "utf-8")
    with pytest.raises(ValueError):
        change_encoding(str(tmp_path), str(tmp_path))
