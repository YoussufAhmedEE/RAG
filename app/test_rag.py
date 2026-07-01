from app.rag import RAGPipeline


rag = RAGPipeline()

try:
    question = "what is the capital of Egypt?"

    result = rag.answer_question(question)

    print(f"Question: {result['question']}")
    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(
            f"- {source['source']} | "
            f"chunk {source['chunk_index']} | "
            f"score: {source['score']}"
        )

finally:
    rag.close()