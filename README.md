# RAG Knowledge Assistant

An intelligent, document-based Question Answering system built using **Retrieval-Augmented Generation (RAG)**. Upload multiple PDF documents and ask questions in natural language. The system retrieves relevant passages, reranks them, and generates context-grounded answers with source and page-number citations.

## Key Features

- **Multiple PDF Upload:** Upload and process multiple PDF documents through the Streamlit interface.
- **PDF Text Extraction:** Extract text page by page using PyPDF.
- **Text Chunking:** Split extracted content into overlapping chunks for effective retrieval.
- **Duplicate Detection:** Identify duplicate PDFs using SHA-256 document hashing.
- **Embedding Generation:** Generate document and query embeddings using Cohere.
- **Vector Storage:** Store document chunks and embeddings in ChromaDB.
- **Semantic Retrieval:** Retrieve relevant passages based on query similarity.
- **Document Reranking:** Improve retrieval relevance using Cohere Rerank.
- **Document Management:** View uploaded documents and their processing details.
- **Individual Document Deletion:** Delete a selected PDF, its associated vector chunks, and its registry entry.
- **Active Document Filtering:** Retrieve information only from currently registered documents.
- **Context-Grounded Answers:** Generate answers using retrieved document context.
- **Source Citations:** Display source PDF filenames and page numbers.
- **Fallback Handling:** Return `Answer not found in the provided documents.` when the answer is unavailable in the provided document context.

## System Architecture

```text
                  User
                   |
                   v
            Streamlit Dashboard
                   |
          +--------+---------+
          |                  |
          v                  v
      PDF Upload         User Query
          |                  |
          v                  v
    Duplicate Check     Query Embedding
          |
          v
     PDF Extraction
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
          v
   Active Document Filtering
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
  Answer + Source Citations

Document Management:
  Upload -> Register -> List -> Delete
                         |
                         v
             Remove PDF + Vector Chunks
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Embedding Model | Cohere embed-v4.0 |
| Vector Database | ChromaDB |
| Reranking Model | Cohere rerank-v5.0-pro |
| Chat Model | Cohere command-a-03-2025 |
| Environment Variables | python-dotenv |
| Testing Framework | pytest |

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
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── settings.py
│   ├── document_processor.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── ingestion.py
│   ├── document_manager.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── generation.py
│   └── rag_pipeline.py
|
├── tests/
│   ├── test_embeddings.py
│   ├── test_generation.py
│   ├── test_ingestion.py
│   ├── test_document_manager.py
│   ├── test_retrieval.py
│   ├── test_vector_store_deletion.py
│   ├── test_rag_pipeline.py
│   └── test_reranking.py
|
├── data/
│   └── documents/
|
└── vectorstore_live/
```

**Note:** The `data/` and `vectorstore_live/` directories contain local runtime data. Uploaded PDFs, document registry files, vector databases, virtual environments, and API secrets are excluded from Git.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/KolisettiVyshnavi-2108/RAG-Knowledge-Assistant.git
cd RAG-Knowledge-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Cohere API Key

Create a `.env` file in the project root directory.

Add:

```env
COHERE_API_KEY=your_cohere_api_key_here
```

Replace the placeholder with your Cohere API key.

**Security:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
streamlit run app.py
```

The Streamlit application will start. Open the local URL displayed in your terminal.

## How to Use

1. Start the Streamlit application.
2. Upload one or more PDF documents.
3. Click the document processing button.
4. The system extracts text, creates chunks, generates embeddings, and stores them in ChromaDB.
5. View the uploaded documents and their processing details.
6. Ask questions related to the uploaded PDFs.
7. View answers with source filenames and page-number citations.
8. Delete individual documents when they are no longer required.

### Duplicate Document Handling

The system calculates a SHA-256 hash for each PDF. If the same document is uploaded again, duplicate ingestion is skipped.

### Document Deletion

When a document is deleted, the application removes its associated vector chunks, PDF file, and document registry entry.

### Retrieval Scope

The retrieval pipeline filters results using currently registered document IDs. Deleted or unregistered documents are excluded from retrieval.

## Example

**Sample question:**

What is Retrieval Augmented Generation?

**Example answer:**

Retrieval Augmented Generation combines document retrieval with language model generation.

**Source:**

`sample.pdf` — Page 1

The example above is based on the sample PDF used during project testing.

If the requested information is not available in the provided document context, the system returns:

```text
Answer not found in the provided documents.
```

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -v
```

**Latest verified test result:** 48 passed.

The test suite covers document processing, chunking, embeddings, ingestion, document management, retrieval, vector-store deletion, reranking, generation, and the RAG pipeline.

## Configuration

The main configuration values are maintained in `src/config.py`.

| Setting | Value |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Default Retrieval Count | 5 |
| Embedding Model | embed-v4.0 |
| Reranking Model | rerank-v5.0-pro |
| Chat Model | command-a-03-2025 |

## Future Enhancements

- Support for additional document formats.
- Semantic and sentence-aware chunking strategies.
- Conversation history and multi-turn question answering.
- Authentication and user-specific document collections.
- Cloud deployment and scalable document storage.

## Author

**K. Devi Vyshnavi Sunitha**

GitHub: [KolisettiVyshnavi-2108](https://github.com/KolisettiVyshnavi-2108)

Built using Python, Cohere, ChromaDB, and Streamlit.