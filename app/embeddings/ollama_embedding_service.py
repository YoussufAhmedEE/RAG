import requests


class OllamaEmbeddingService:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        embedding_url: str = "http://localhost:11434/api/embed",
    ):
        self.model = model
        self.embedding_url = embedding_url

    def create_embedding(self, text: str) -> list[float]:
        """
        Converts text into an embedding vector using Ollama.
        """
        response = requests.post(
            self.embedding_url,
            json={
                "model": self.model,
                "input": text,
            },
            timeout=60,
        )

        response.raise_for_status()

        data = response.json()

        return data["embeddings"][0]