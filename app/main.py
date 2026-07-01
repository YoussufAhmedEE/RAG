import argparse
import re
from pathlib import Path

from app.pdf_loader import PDFLoader
from app.chunking import TextChunker

from app.embeddings.ollama_embedding_service import OllamaEmbeddingService
from app.embeddings.chunk_vectorizer import ChunkVectorizer

from app.vector_db.qdrant_client_manager import QdrantClientManager
from app.vector_db.qdrant_vector_repository import QdrantVectorRepository

from app.llm import OllamaLLM
from app.rag import RAGPipeline


def build_collection_name(pdf_path: str) -> str:
    """Create a collection name from the PDF file name."""
    stem = Path(pdf_path).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return f"wrong_info_{safe_stem}" if safe_stem else "wrong_info"


def main():
    parser = argparse.ArgumentParser(description="Index a PDF and run the RAG pipeline")
    parser.add_argument("pdf_path", help="Path to the PDF file to index")
    args = parser.parse_args()

    pdf_path = args.pdf_path
    collection_name = build_collection_name(pdf_path)

    client_manager = QdrantClientManager()

    try:
        client_manager.reset_collection(collection_name)

        embedding_service = OllamaEmbeddingService()

        repository = QdrantVectorRepository(
            client=client_manager.client,
            collection_name=collection_name,
        )

        print(f"Collection is empty. Indexing PDF: {pdf_path}", flush=True)

        pdf_loader = PDFLoader(pdf_path)
        text = pdf_loader.load()

        chunker = TextChunker()
        chunks = chunker.split_text(text)

        vectorizer = ChunkVectorizer(
            embedding_service=embedding_service,
        )

        vector_records = vectorizer.vectorize_chunks(
            chunks=chunks,
            source=pdf_path,
        )

        repository.add_vectors(vector_records)

        print(f"Stored chunks: {repository.count()}", flush=True)

        llm = OllamaLLM()

        rag = RAGPipeline(
            embedding_service=embedding_service,
            vector_repository=repository,
            llm=llm,
            top_k=3,
        )

        while True:
            print("==============================")
            question = input("Question: ").strip()

            if question.lower() == "exit":
                print("Goodbye!")
                break

            result = rag.answer_question(question)

            print("==============================")
            # print(f"Question: {result['question']}")
            # print("==============================")

            print("Answer:", result["answer"])
            
            print("\n type 'exit' to quit or ask another question.")

            # print("\nSources:")
            # for source in result["sources"]:
            #     print(
            #         f"- {source['source']} | "
            #         f"chunk {source['chunk_index']} | "
            #         f"score: {source['score']} | "
            #         f"text: {source['text']}"
            #     )

    finally:
        client_manager.close()


if __name__ == "__main__":
    main()