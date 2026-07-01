"""
Responsibilities

create one Qdrant client
create collection
reset collection
close client
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


class QdrantClientManager:
    _instance = None
    _client = None

    def __new__(cls, *args, **kwargs):
        """
        Singleton pattern:
        Only one QdrantClientManager instance exists in the application.
        """
        if cls._instance is None:
            cls._instance = super(QdrantClientManager, cls).__new__(cls)

        return cls._instance

    def __init__(
        self,
        db_path: str = "qdrant_db",
        vector_dimension: int = 768,
        distance: Distance = Distance.COSINE,
    ):
        """
        Initialize only once.
        """
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.db_path = db_path
        self.vector_dimension = vector_dimension
        self.distance = distance

        self._client = QdrantClient(path=self.db_path)

        self._initialized = True

    @property
    def client(self) -> QdrantClient:
        return self._client

    def create_collection(self, collection_name: str) -> None:
        """
        Creates a collection if it does not already exist.
        """
        if self.client.collection_exists(collection_name=collection_name):
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.vector_dimension,
                distance=self.distance,
            ),
        )

    def reset_collection(self, collection_name: str) -> None:
        """
        Deletes and recreates the collection.
        Useful during development.
        """
        if self.client.collection_exists(collection_name=collection_name):
            self.client.delete_collection(collection_name=collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.vector_dimension,
                distance=self.distance,
            ),
        )

    def close(self) -> None:
        """
        Closes Qdrant client cleanly.
        """
        if self._client is not None:
            self._client.close()