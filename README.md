# RAG PDF Question Answering App

This project is a Retrieval-Augmented Generation (RAG) application that reads PDF documents, splits them into meaningful chunks, stores them in a vector database, and answers questions based on the document content.

It demonstrates a practical end-to-end workflow for building AI-powered document search and Q&A systems using Python.

## Features

- Load and extract text from PDF files
- Chunk long documents into smaller sections
- Generate embeddings for chunks
- Store and retrieve vectors in Qdrant
- Ask questions and receive answers grounded in the PDF content
- Run the app interactively from the terminal

## Project Structure

- app/pdf_loader.py: Loads and extracts text from PDFs
- app/chunking.py: Splits text into manageable chunks
- app/embeddings/: Handles embedding generation
- app/vector_db/: Manages Qdrant connection and vector storage
- app/rag.py: Implements the RAG pipeline
- app/main.py: Entry point for indexing a PDF and chatting with the system

## Tech Stack

- Python
- PyPDF
- Qdrant
- Ollama / LLM integration
- Requests

## Installation

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application with a PDF file path:

```bash
python -m app.main path/to/your_file.pdf
```

After indexing, the program will prompt you to enter questions. Type `exit` to quit.

## Skills Demonstrated

This project highlights several important software engineering and AI development skills:

- Building a Python-based AI application from scratch
- Working with document parsing and preprocessing
- Implementing chunking strategies for LLM context windows
- Generating and storing embeddings for semantic search
- Using vector databases for retrieval
- Designing a simple RAG pipeline for question answering
- Structuring a project with modular components and clear separation of concerns
- Practicing command-line application development and interactive user flows

## Example

```bash
python -m app.main facts_rag.pdf
```

Then enter a question such as:

```text
What is the capital of Egypt?
```

## Notes
