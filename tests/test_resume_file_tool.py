import sys
import types
from io import BytesIO

from tools.resume_file_tool import extract_pdf_resume, extract_resume_file, extract_txt_resume, manual_resume_metadata


def test_extract_txt_resume_decodes_utf8():
    result = extract_txt_resume(BytesIO("中文 resume\nLangGraph".encode("utf-8")))

    assert result.text == "中文 resume\nLangGraph"
    assert result.metadata["input_type"] == "text"
    assert result.metadata["char_count"] == len(result.text)
    assert result.metadata["extraction_warning"] is None


def test_extract_txt_resume_empty_warns():
    result = extract_resume_file(BytesIO(b"   "), "resume.txt")

    assert result.text == "   "
    assert result.metadata["extraction_warning"] == "Uploaded TXT file is empty."


def test_extract_pdf_resume_with_mocked_pdfplumber(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakePdf:
        pages = [FakePage("Page one"), FakePage("Page two")]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_pdfplumber = types.SimpleNamespace(open=lambda stream: FakePdf())
    monkeypatch.setitem(sys.modules, "pdfplumber", fake_pdfplumber)

    result = extract_pdf_resume(BytesIO(b"%PDF fake"))

    assert result.text == "Page one\n\nPage two"
    assert result.metadata["input_type"] == "pdf"
    assert result.metadata["page_count"] == 2
    assert result.metadata["empty_pages"] == 0


def test_extract_pdf_resume_empty_pages_warns(monkeypatch):
    class FakePage:
        def extract_text(self):
            return ""

    class FakePdf:
        pages = [FakePage(), FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setitem(sys.modules, "pdfplumber", types.SimpleNamespace(open=lambda stream: FakePdf()))

    result = extract_pdf_resume(BytesIO(b"%PDF fake"))

    assert result.text == ""
    assert result.metadata["empty_pages"] == 2
    assert "No selectable text found" in result.metadata["extraction_warning"]


def test_manual_resume_metadata():
    metadata = manual_resume_metadata("abc")

    assert metadata["input_type"] == "manual"
    assert metadata["char_count"] == 3
