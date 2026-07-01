'''
create point
add/upsert points
search points
count points
'''

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.models.vector_record import VectorRecord


class QdrantVectorRepository:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
    ):
        self.client = client
        self.collection_name = collection_name

    def create_point(self, record: VectorRecord) -> PointStruct:
        """
        Converts a VectorRecord into a Qdrant PointStruct.
        """
        return PointStruct(
            id=record.id,
            vector=record.vector,
            payload={
                "source": record.source,
                "chunk_index": record.chunk_index,
                "text": record.text,
            },
        )

    def add_vectors(self, records: list[VectorRecord]) -> None:
        """
        Stores vector records in Qdrant.
        """
        points = [self.create_point(record) for record in records]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

        print("Vectors stored successfully in Qdrant.", flush=True)

    def search(
        self,
        query_vector: list[float],
        limit: int = 3,
    ) -> list[dict]:
        """
        Searches Qdrant using a query vector.
        """
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        chunks = []

        for point in results.points:
            payload = point.payload or {}

            chunks.append(
                {
                    "score": point.score,
                    "source": payload.get("source"),
                    "chunk_index": payload.get("chunk_index"),
                    "text": payload.get("text"),
                }
            )

        return chunks
    
    def count(self) -> int:
        """
        Returns number of stored vectors.
        """
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )

        return result.count
    
    def has_vectors(self) -> bool:
        """
        Returns True if the collection already has stored vectors.
        """
        return self.count() > 0

    