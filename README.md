# RAG Knowledge Assistant

An intelligent document-based Question Answering system built using **Retrieval-Augmented Generation (RAG)**. Upload PDF documents and ask questions in natural language. The system retrieves relevant document passages, reranks them, and generates context-grounded answers with source and page-number citations.

## Overview

Large Language Models can sometimes generate answers that are not supported by the information available to them. This project addresses that limitation by retrieving relevant information from user-provided documents before generating an answer.

The assistant uses a retrieval pipeline to find relevant PDF content and generate answers based on the retrieved context.

## Key Features

- **PDF Upload:** Upload PDF documents through the Streamlit interface.
- **Text Extraction:** Extract text from PDF pages using PyPDF.
- **Text Chunking:** Split extracted text into overlapping chunks.
- **Embedding Generation:** Generate document and query embeddings using Cohere.
- **Vector Storage:** Store document chunks and embeddings in ChromaDB.
- **Semantic Retrieval:** Retrieve relevant document chunks based on query similarity.
- **Document Reranking:** Improve retrieval relevance using Cohere Rerank.
- **Answer Generation:** Generate context-grounded answers using Cohere Chat.
- **Source Citations:** Display source PDF filenames and page numbers.
- **Input Validation:** Handle empty queries and invalid retrieval parameters.

## System Architecture

```text
                 User
                  |
                  v
          Streamlit Interface
                  |
          +-------+-------+
          |               |
          v               v
       PDF Upload      User Query
          |               |
          v               v
     PyPDF Extraction  Query Embedding
          |
          v
      Text Chunking
          |
          v
    Cohere Embeddings
          |
          v
       ChromaDB
          |
          +-------+
                  |
                  v
          Semantic Retrieval
                  |
                  v
           Cohere Rerank
                  |
                  v
          Context Selection
                  |
                  v
           Cohere Chat
                  |
                  v
          Generated Answer
                  |
                  v
       Answer + Source Citations
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Embedding Model | Cohere `embed-v4.0` |
| Vector Database | ChromaDB |
| Reranking Model | Cohere `rerank-v5.0-pro` |
| Chat Model | Cohere `command-a-03-2025` |
| Environment Variables | python-dotenv |
| Testing | pytest |

## Project Structure

```text
RAG-Knowledge-Assistant/
|
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
|
├── data/
│   └── documents/
|
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── settings.py
│   ├── document_processor.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── generation.py
│   └── rag_pipeline.py
|
├── tests/
│   ├── test_embeddings.py
│   ├── test_generation.py
│   ├── test_ingestion.py
│   ├── test_rag_pipeline.py
│   ├── test_reranking.py
│   └── test_retrieval.py
|
└── vectorstore_live/
```

**Note:** Uploaded PDFs, local vector databases, virtual environments, and API secrets are excluded from Git through `.gitignore`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/KolisettiVyshnavi-2108/RAG-Knowledge-Assistant.git
cd RAG-Knowledge-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Cohere API key

Create a `.env` file in the project root directory.

Add:

```env
COHERE_API_KEY=your_cohere_api_key_here
```

Replace the placeholder with your own Cohere API key.

Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

```bash
streamlit run app.py
```

The Streamlit application will start, and you can open the local URL displayed in your terminal.

## How to Use

1. Start the Streamlit application.
2. Upload a PDF document.
3. Allow the application to process and index the document.
4. Enter a question related to the uploaded document.
5. Submit the question.
6. View the generated answer and supporting source citations.

If the answer is unavailable in the retrieved document context, the system returns:

`Answer not found in the provided documents.`

## Example

**Sample question:**

What is Retrieval Augmented Generation?

**Example answer:**

Retrieval Augmented Generation combines document retrieval with language model generation.

**Source:**

- `sample.pdf` — Page 1

The answer and citation above are based on the sample PDF used during project testing.

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -v
```

The project currently has **28 passing automated tests** covering embeddings, generation, ingestion, retrieval, reranking, and the RAG pipeline.

## Configuration

The main configuration values are maintained in `src/config.py`.

| Setting | Current value |
|---|---:|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Default retrieval count | 5 |
| Embedding model | `embed-v4.0` |
| Reranking model | `rerank-v5.0-pro` |
| Chat model | `command-a-03-2025` |

## Future Enhancements

- Support additional document formats.
- Improve chunking with semantic or sentence-aware strategies.
- Add conversation history and multi-turn question answering.
- Improve document management and deletion.
- Add authentication and user-specific document collections.
- Deploy the application to a cloud platform.

## Author

**K. Devi Vyshnavi Sunitha**

GitHub: [KolisettiVyshnavi-2108](https://github.com/KolisettiVyshnavi-2108)

---

*Built as a document-based Retrieval-Augmented Generation project using Python and Cohere.*