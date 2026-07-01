class TextChunker:
    """Splits long text into smaller overlapping chunks."""

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_text(self, text: str) -> list[str]:
        """
        Splits the provided text into smaller overlapping chunks.
        """

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            # Remove unnecessary spaces
            chunk = chunk.strip()

            if chunk:
                chunks.append(chunk)

            # Move forward, but keep some overlap
            start = end - self.overlap

        return chunks

    def chunk(self, text: str) -> list[str]:
        """Alias for split_text for a more generic interface."""
        return self.split_text(text)