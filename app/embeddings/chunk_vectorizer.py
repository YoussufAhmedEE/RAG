import uuid

from app.embeddings.ollama_embedding_service import OllamaEmbeddingService
from app.models.vector_record import VectorRecord


class ChunkVectorizer:
    def __init__(
        self,
        embedding_service: OllamaEmbeddingService,
        vector_dimension: int = 768,
    ):
        self.embedding_service = embedding_service
        self.vector_dimension = vector_dimension

    def vectorize_chunks(
        self,
        chunks: list[str],
        source: str,
    ) -> list[VectorRecord]:
        """
        Converts chunks into VectorRecord objects.
        """

        vector_records = []

        print(f"Vectorizing {len(chunks)} chunks...", flush=True)

        for index, chunk in enumerate(chunks):
            print(
                f"Creating embedding for chunk {index + 1}/{len(chunks)}...",
                flush=True,
            )

            vector = self.embedding_service.create_embedding(chunk)

            if len(vector) != self.vector_dimension:
                raise ValueError(
                    f"Expected vector dimension {self.vector_dimension}, "
                    f"but got {len(vector)}"
                )

            record = VectorRecord(
                id=self._create_stable_id(source, index),
                vector=vector,
                text=chunk,
                source=source,
                chunk_index=index,
            )

            vector_records.append(record)

            print(
                f"Chunk {index + 1} vectorized. Vector length: {len(vector)}",
                flush=True,
            )

        return vector_records

    def _create_stable_id(self, source: str, chunk_index: int) -> str:
        """
        Creates stable UUID from source + chunk index.
        Same source and same chunk index always produce the same ID.
        """
        raw_id = f"{source}_chunk_{chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id))