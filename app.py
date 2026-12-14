
import hashlib

import streamlit as st

from src.config import DOCUMENTS_DIR
from src.ingestion import ingest_pdf
from src.document_manager import (
    get_document,
    list_documents,
    delete_document
)
from src.rag_pipeline import answer_question


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Knowledge Assistant")

st.caption(
    "Your intelligent document-based question answering system"
)


# --------------------------------------------------
# 2. Sidebar - PDF Upload
# --------------------------------------------------

st.sidebar.header("Document Management")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Process Documents",
    disabled=not uploaded_files,
    use_container_width=True
):

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for uploaded_file in uploaded_files:

        try:
            file_bytes = uploaded_file.getvalue()

            document_id = hashlib.sha256(
                file_bytes
            ).hexdigest()

            # Duplicate detection
            if get_document(document_id) is not None:

                st.sidebar.info(
                    f"{uploaded_file.name}: Already exists. Skipped."
                )

                continue

            # Store PDF using unique content-based filename
            file_path = DOCUMENTS_DIR / f"{document_id}.pdf"

            file_path.write_bytes(file_bytes)

            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):

                chunk_count = ingest_pdf(
                    file_path,
                    source_name=uploaded_file.name
                )

            if chunk_count > 0:

                st.sidebar.success(
                    f"{uploaded_file.name}: "
                    f"{chunk_count} chunks processed."
                )

            else:

                st.sidebar.info(
                    f"{uploaded_file.name}: Duplicate skipped."
                )

        except Exception as error:

            st.sidebar.error(
                f"{uploaded_file.name}: {error}"
            )


# --------------------------------------------------
# 3. Dashboard Metrics
# --------------------------------------------------

st.header("Knowledge Base Dashboard")

try:

    documents = list_documents()

    total_documents = len(documents)

    total_chunks = sum(
        document.get("chunk_count", 0)
        for document in documents
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Documents",
            total_documents
        )

    with col2:
        st.metric(
            "Total Chunks",
            total_chunks
        )

    with col3:
        st.metric(
            "Knowledge Base",
            "Active" if total_documents else "Empty"
        )

except Exception as error:

    st.error(f"Unable to load documents: {error}")

    documents = []


# --------------------------------------------------
# 4. Uploaded Document List
# --------------------------------------------------

st.divider()

st.header("Uploaded Documents")

if documents:

    for document in documents:

        document_id = document["document_id"]

        source_name = document["source"]

        uploaded_at = document.get(
            "uploaded_at",
            "Unknown"
        )

        chunk_count = document.get(
            "chunk_count",
            0
        )

        with st.container(border=True):

            col1, col2, col3 = st.columns(
                [3, 1, 1]
            )

            with col1:

                st.markdown(
                    f"**📄 {source_name}**"
                )

                st.caption(
                    f"Uploaded: {uploaded_at}"
                )

            with col2:

                st.metric(
                    "Chunks",
                    chunk_count
                )

            with col3:

                if st.button(
                    "Delete",
                    key=f"delete_{document_id}",
                    type="secondary"
                ):

                    st.session_state[
                        "confirm_delete"
                    ] = document_id

            # Confirm before deleting
            if st.session_state.get(
                "confirm_delete"
            ) == document_id:

                st.warning(
                    f"Are you sure you want to delete {source_name}?"
                )

                confirm_col, cancel_col = st.columns(2)

                with confirm_col:

                    if st.button(
                        "Confirm Delete",
                        key=f"confirm_{document_id}",
                        type="primary"
                    ):

                        try:

                            with st.spinner(
                                "Deleting document and its chunks..."
                            ):

                                result = delete_document(
                                    document_id
                                )

                            st.success(
                                f"Deleted {result['source']} "
                                f"and {result['deleted_chunks']} chunks."
                            )

                            del st.session_state["confirm_delete"]

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Deletion failed: {error}"
                            )

                with cancel_col:

                    if st.button(
                        "Cancel",
                        key=f"cancel_{document_id}"
                    ):

                        del st.session_state["confirm_delete"]

                        st.rerun()

else:

    st.info(
        "No documents uploaded yet. "
        "Upload PDF files using the sidebar."
    )


# --------------------------------------------------
# 5. Question Answering
# --------------------------------------------------

st.divider()

st.header("Ask Your Documents")

question = st.text_input(
    "Enter your question",
    placeholder="Ask something from your uploaded PDFs..."
)

if st.button(
    "Get Answer",
    disabled=not question.strip(),
    type="primary"
):

    if not documents:

        st.warning(
            "Please upload and process at least one PDF first."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = answer_question(question)

            st.subheader("Answer")

            st.write(result["answer"])

            st.subheader("Source Documents")

            if result["sources"]:

                for source in result["sources"]:

                    source_name = source["source"]

                    page_number = source.get(
                        "page_number"
                    )

                    if page_number is not None:

                        st.write(
                            f"- **{source_name}** — Page {page_number}"
                        )

                    else:

                        st.write(
                            f"- **{source_name}**"
                        )

            else:

                st.info(
                    "No supporting sources found."
                )

            with st.expander("Pipeline Details"):

                st.write(
                    "Retrieved chunks:",
                    result["retrieved_count"]
                )

                st.write(
                    "Reranked chunks:",
                    result["reranked_count"]
                )

        except Exception as error:

            st.error(
                f"Unable to generate answer: {error}"
            )


# --------------------------------------------------
# 6. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Knowledge Assistant | "
    "Python • Streamlit • ChromaDB • Cohere"
)
