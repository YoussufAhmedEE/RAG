from app.embeddings.ollama_embedding_service import OllamaEmbeddingService
from app.llm import OllamaLLM
from app.vector_db.qdrant_vector_repository import QdrantVectorRepository


class RAGPipeline:
    def __init__(
        self,
        embedding_service: OllamaEmbeddingService,
        vector_repository: QdrantVectorRepository,
        llm: OllamaLLM,
        top_k: int = 3,
    ):
        """
        RAGPipeline orchestrates the RAG flow only.

        It does NOT:
        - create Qdrant client
        - create collection
        - reset collection
        - store vectors
        - load PDFs
        - split text into chunks
        """

        self.embedding_service = embedding_service
        self.vector_repository = vector_repository
        self.llm = llm
        self.top_k = top_k

    def answer_question(self, question: str) -> dict:
        """
        Full RAG answering flow:
        1. Convert question to embedding
        2. Search similar chunks in vector DB
        3. Build context
        4. Build prompt
        5. Ask LLM
        6. Return answer with sources
        """

        question_vector = self.embedding_service.create_embedding(question)

        retrieved_chunks = self.vector_repository.search(
            query_vector=question_vector,
            limit=self.top_k,
        )

        context = self._build_context(retrieved_chunks)

        prompt = self._build_prompt(
            question=question,
            context=context,
        )

        answer = self.llm.generate_answer(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": retrieved_chunks,
        }

    def _build_context(self, chunks: list[dict]) -> str:
        """
        Converts retrieved chunks into context text for the LLM.
        """

        if not chunks:
            return "No relevant context was retrieved."

        context_parts = []

        for chunk in chunks:
            context_parts.append(
                f"""
                Source: {chunk["source"]}
                Chunk index: {chunk["chunk_index"]}
                Similarity score: {chunk["score"]}

                Content:
                {chunk["text"]}
                """
                            )

        return "\n\n".join(context_parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """
        Builds the final prompt sent to the LLM.
        """

        return f"""
            You are a RAG assistant.

            You must answer using ONLY the provided PDF context.

            Important rules:
            - The PDF may contain false or fictional information.
            - Do NOT correct the PDF using real-world knowledge.
            - Do NOT mention real-world facts.
            - Type the Shortest answer You can write, no need to details
            - If the PDF says something wrong, still answer according to the PDF.
            - If the answer is not found in the provided context, say exactly:
                "I don't know"

            PDF context:
            {context}

            User question:
            {question}

            Answer:
            """