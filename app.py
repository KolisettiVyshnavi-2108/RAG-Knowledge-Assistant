
import streamlit as st

from src.config import DOCUMENTS_DIR
from src.ingestion import ingest_pdf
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

st.write(
    "Upload PDF documents and ask questions based on their content."
)


# --------------------------------------------------
# 2. Document Management - Sidebar
# --------------------------------------------------

st.sidebar.header("Document Management")

st.sidebar.write(
    "Upload your PDF documents to add them to the knowledge base."
)

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True
)


# --------------------------------------------------
# 3. Process Uploaded Documents
# --------------------------------------------------

if st.sidebar.button(
    "Process Documents",
    disabled=not uploaded_files
):

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for uploaded_file in uploaded_files:

        file_path = DOCUMENTS_DIR / uploaded_file.name

        try:
            # Save uploaded PDF
            with open(file_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            # Ingest PDF into vector database
            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):
                chunk_count = ingest_pdf(file_path)

            st.sidebar.success(
                f"{uploaded_file.name}: "
                f"{chunk_count} chunks processed."
            )

        except Exception as error:

            st.sidebar.error(
                f"Error processing {uploaded_file.name}: {error}"
            )


# --------------------------------------------------
# 4. Ask Questions
# --------------------------------------------------

st.header("Ask Questions")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What is Retrieval Augmented Generation?"
)


# --------------------------------------------------
# 5. Generate Answer
# --------------------------------------------------

if st.button(
    "Get Answer",
    disabled=not question.strip()
):

    try:

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            result = answer_question(question)

        # Display generated answer
        st.subheader("Answer")

        st.write(result["answer"])


        # --------------------------------------------------
        # 6. Display Source Documents with Page Numbers
        # --------------------------------------------------

        st.subheader("Sources")

        if result["sources"]:

            for source in result["sources"]:

                source_name = source["source"]

                page_number = source.get("page_number")

                if page_number is not None:

                    st.write(
                        f"- **{source_name}** — Page {page_number}"
                    )

                else:

                    st.write(
                        f"- **{source_name}**"
                    )

        else:

            st.info("No supporting sources found.")


        # --------------------------------------------------
        # 7. Pipeline Details
        # --------------------------------------------------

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
# 8. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "RAG Knowledge Assistant | "
    "Built with Python, Streamlit, ChromaDB and Cohere"
)
