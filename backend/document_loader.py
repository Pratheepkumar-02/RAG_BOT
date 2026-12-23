
from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_document(file_path: str):

    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    # PDF processing
    if extension == ".pdf":
        reader = PdfReader(str(file_path))

        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    # DOCX processing
    elif extension == ".docx":
        document = Document(str(file_path))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

        return text

    # TXT processing
    elif extension == ".txt":
        return file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    else:
        raise ValueError("Unsupported document format")
