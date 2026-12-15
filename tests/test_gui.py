import pytest

pytest.importorskip("ipywidgets")

from pystylo.gui import _stem, _uploaded_texts, build_gui


class _FakeUpload:
    def __init__(self, value):
        self.value = value


def test_build_gui_constructs():
    panel = build_gui()
    assert hasattr(panel, "children")
    assert len(panel.children) >= 5


def test_stem_strips_txt_and_paths():
    assert _stem("path/to/authorA_1.txt") == "authorA_1"
    assert _stem(r"C:\dir\B_2.TXT") == "B_2"
    assert _stem("noext") == "noext"


def test_uploaded_texts_ipywidgets_v8_tuple():
    value = ({"name": "alice_1.txt", "content": b"hello world"},)
    assert _uploaded_texts(_FakeUpload(value)) == {"alice_1": "hello world"}


def test_uploaded_texts_ipywidgets_v7_dict():
    value = {"bob_1.txt": {"content": b"foo bar"}}
    assert _uploaded_texts(_FakeUpload(value)) == {"bob_1": "foo bar"}
