
import hashlib
from pathlib import Path

import streamlit as st

from src.config import DOCUMENTS_DIR, BASE_DIR
from src.ingestion import ingest_pdf
from src.document_manager import (
    get_document,
    list_documents,
    delete_document
)
from src.rag_pipeline import answer_question


# --------------------------------------------------
# 1. Page Configuration and Styling
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

css_file = Path(__file__).parent / "assets" / "style.css"

if css_file.exists():
    st.markdown(
        f"<style>{css_file.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 2. Session State
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = None


# --------------------------------------------------
# 3. Sidebar - Document Management
# --------------------------------------------------

st.sidebar.markdown("# 📚 RAG Assistant")
st.sidebar.caption("YOUR DOCUMENT INTELLIGENCE WORKSPACE")

st.sidebar.divider()

st.sidebar.subheader("＋ New Document")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed"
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

            if get_document(document_id) is not None:
                st.sidebar.info(
                    f"{uploaded_file.name}: Already exists. Skipped."
                )
                continue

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
                    f"{uploaded_file.name}: {chunk_count} chunks processed."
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
# 4. Load Registered Documents
# --------------------------------------------------

try:
    documents = list_documents()
except Exception as error:
    st.error(f"Unable to load documents: {error}")
    documents = []

total_documents = len(documents)

total_chunks = sum(
    document.get("chunk_count", 0)
    for document in documents
)


# --------------------------------------------------
# 5. Sidebar - Document List
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.subheader("Your Documents")

if documents:

    for document in documents:

        document_id = document["document_id"]
        source_name = document["source"]

        with st.sidebar.expander(
            f"📄 {source_name}",
            expanded=False
        ):

            st.caption(
                f"Chunks: {document.get('chunk_count', 0)}"
            )

            st.caption(
                f"Uploaded: {document.get('uploaded_at', 'Unknown')}"
            )

            if st.button(
                "Delete Document",
                key=f"delete_{document_id}",
                use_container_width=True
            ):
                st.session_state.confirm_delete = document_id

            if st.session_state.confirm_delete == document_id:

                st.warning("Confirm document deletion?")

                if st.button(
                    "Confirm Delete",
                    key=f"confirm_{document_id}",
                    type="primary",
                    use_container_width=True
                ):

                    try:
                        with st.spinner("Deleting document..."):
                            result = delete_document(document_id)

                        st.session_state.confirm_delete = None

                        if st.session_state.get(
                            "selected_document_id"
                        ) == document_id:
                            st.session_state.pop(
                                "selected_document_id",
                                None
                            )

                        st.success(
                            f"Deleted {result['source']} "
                            f"and {result['deleted_chunks']} chunks."
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(f"Deletion failed: {error}")

                if st.button(
                    "Cancel",
                    key=f"cancel_{document_id}",
                    use_container_width=True
                ):
                    st.session_state.confirm_delete = None
                    st.rerun()

else:
    st.sidebar.info("No documents uploaded yet.")


# --------------------------------------------------
# 6. Workspace Header and Metrics
# --------------------------------------------------

st.title("Document Workspace")

st.caption(
    "Upload your PDFs, explore documents and chat with your knowledge base."
)

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric("Total Documents", total_documents)

with metric2:
    st.metric("Total Chunks", total_chunks)

with metric3:
    st.metric(
        "Knowledge Base",
        "Active" if total_documents else "Empty"
    )


st.divider()


# --------------------------------------------------
# 7. Three-Panel Workspace
# --------------------------------------------------

pdf_panel, chat_panel = st.columns(
    [1.1, 0.9],
    gap="large"
)


# --------------------------------------------------
# 8. Centre Panel - PDF Viewer
# --------------------------------------------------

with pdf_panel:

    st.subheader("📄 Document Viewer")

    if documents:

        selected_document_id = st.selectbox(
            "Select a document",
            options=[
                document["document_id"]
                for document in documents
            ],
            format_func=lambda document_id: next(
                (
                    document["source"]
                    for document in documents
                    if document["document_id"] == document_id
                ),
                "Unknown document"
            ),
            key="selected_document_id"
        )

        selected_document = get_document(
            selected_document_id
        )

        if selected_document:

            st.caption(
                f"File: {selected_document['source']}"
            )

            pdf_path = (
                BASE_DIR / selected_document["stored_path"]
            ).resolve()

            documents_directory = DOCUMENTS_DIR.resolve()

            try:
                pdf_path.relative_to(documents_directory)

                if pdf_path.is_file():

                    pdf_bytes = pdf_path.read_bytes()

                    st.pdf(
                        pdf_bytes,
                        height=650,
                        key=f"pdf_{selected_document_id}",
                        alt=selected_document["source"]
                    )

                else:
                    st.warning("PDF file not found.")

            except ValueError:
                st.error("Invalid PDF storage path.")

    else:

        st.info(
            "Upload a PDF document from the left sidebar "
            "to preview it here."
        )


# --------------------------------------------------
# 9. Right Panel - AI Chat
# --------------------------------------------------

with chat_panel:

    st.subheader("💬 Chat with your Documents")

    st.caption(
        "Ask questions and get answers grounded in your uploaded PDFs."
    )

    if st.button(
        "＋ New Chat",
        use_container_width=False
    ):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    # Display conversation history
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                if message.get("sources"):

                    with st.expander("📚 Source References"):

                        for source in message["sources"]:

                            source_name = source["source"]

                            page_number = source.get(
                                "page_number"
                            )

                            if page_number is not None:
                                st.markdown(
                                    f"- **{source_name}** "
                                    f"— Page {page_number}"
                                )
                            else:
                                st.markdown(
                                    f"- **{source_name}**"
                                )

                if message.get("pipeline"):

                    with st.expander("Pipeline Details"):

                        st.write(
                            "Retrieved chunks:",
                            message["pipeline"]["retrieved_count"]
                        )

                        st.write(
                            "Reranked chunks:",
                            message["pipeline"]["reranked_count"]
                        )

    # Chat input
    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        if not documents:

            st.warning(
                "Please upload and process at least one PDF first."
            )

        else:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    try:

                        result = answer_question(question)

                        answer = result["answer"]

                        st.markdown(answer)

                        if result["sources"]:

                            with st.expander(
                                "📚 Source References",
                                expanded=True
                            ):

                                for source in result["sources"]:

                                    source_name = source["source"]

                                    page_number = source.get(
                                        "page_number"
                                    )

                                    if page_number is not None:
                                        st.markdown(
                                            f"- **{source_name}** "
                                            f"— Page {page_number}"
                                        )
                                    else:
                                        st.markdown(
                                            f"- **{source_name}**"
                                        )

                        assistant_message = {
                            "role": "assistant",
                            "content": answer,
                            "sources": result["sources"],
                            "pipeline": {
                                "retrieved_count": result["retrieved_count"],
                                "reranked_count": result["reranked_count"]
                            }
                        }

                        st.session_state.chat_history.append(
                            assistant_message
                        )

                    except Exception as error:

                        error_message = (
                            f"Unable to generate answer: {error}"
                        )

                        st.error(error_message)

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_message,
                            "sources": []
                        })


# --------------------------------------------------
# 10. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Knowledge Assistant | "
    "Python • Streamlit • ChromaDB • Cohere"
)
