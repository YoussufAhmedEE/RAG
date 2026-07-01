from pathlib import Path

from pypdf import PdfReader


class PDFLoader:
    """Loads and extracts text from a PDF file."""

    def __init__(self, file_path: str):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if not path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"File is not a PDF: {file_path}")

        self.file_path = str(path)

    def extract_text(self) -> str:
        """
        Reads a PDF file and extracts all readable text from it.
        """

        reader = PdfReader(self.file_path)
        full_text = ""

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()

            if page_text:
                full_text += f"\n--- Page {page_number} ---\n"
                full_text += page_text

        return full_text

    def load(self) -> str:
        """Alias for extract_text for a more generic loader interface."""
        return self.extract_text()