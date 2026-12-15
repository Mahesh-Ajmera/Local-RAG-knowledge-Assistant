
"""Streamlit interface for the locally running RAG assistant."""

import streamlit as st

from rag_app.config import DOCUMENTS_DIR
from rag_app.ingestion import load_all_documents, split_documents
from rag_app.vector_store import index_documents, collection_count
from rag_app.graph import ask_question


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Local RAG Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Local RAG Knowledge Assistant")

st.caption(
    "Python • LangChain • LangGraph • ChromaDB • "
    "Hugging Face • Ollama"
)


# --------------------------------------------------
# 2. Sidebar: Document upload and ingestion
# --------------------------------------------------

with st.sidebar:

    st.subheader("1. Add knowledge documents")

    st.write("Supported formats: PDF, DOCX and TXT.")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Save uploaded files", use_container_width=True):

        if not uploaded_files:
            st.warning("Choose at least one file first.")

        else:
            saved = 0

            DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

            for uploaded in uploaded_files:

                destination = DOCUMENTS_DIR / uploaded.name

                destination.write_bytes(uploaded.getvalue())

                saved += 1

            st.success(
                f"Saved {saved} file(s) to {DOCUMENTS_DIR}"
            )

    st.divider()

    # --------------------------------------------------
    # 3. Build or update ChromaDB index
    # --------------------------------------------------

    st.subheader("2. Build / update the index")

    if st.button(
        "Ingest documents into ChromaDB",
        use_container_width=True,
    ):

        try:

            with st.spinner(
                "Loading, splitting, embedding and indexing documents..."
            ):

                docs = load_all_documents()

                if not docs:
                    st.warning(
                        "No documents found. Upload documents first."
                    )

                else:

                    chunks = split_documents(docs)

                    count = index_documents(chunks)

                    st.success(
                        f"Processed {len(docs)} document units "
                        f"and indexed {count} chunks."
                    )

        except Exception as exc:

            st.error(f"Document ingestion failed: {exc}")

    st.divider()

    # --------------------------------------------------
    # 4. Vector database information
    # --------------------------------------------------

    try:

        stored_chunks = collection_count()

        st.metric(
            "Stored chunks",
            stored_chunks,
        )

    except Exception as exc:

        st.warning(f"Could not read ChromaDB collection: {exc}")

    st.caption(
        "The vector database is stored locally in ./chroma_db."
    )


# --------------------------------------------------
# 5. Main interface: Ask a question
# --------------------------------------------------

st.subheader("Ask a question")

question = st.text_area(
    "Question",
    placeholder="Example: What is the annual leave entitlement?",
    height=100,
)


# --------------------------------------------------
# 6. Execute RAG pipeline
# --------------------------------------------------

if st.button("Get answer", type="primary"):

    if not question.strip():

        st.warning("Enter a question.")

    else:

        try:

            if collection_count() == 0:

                st.warning(
                    "No indexed chunks found. "
                    "Upload documents and ingest them first."
                )

            else:

                with st.spinner(
                    "Retrieving evidence and generating an answer locally..."
                ):

                    result = ask_question(question.strip())

                # --------------------------------------
                # 7. Display generated answer
                # --------------------------------------

                st.markdown("### Answer")

                answer = result.get(
                    "answer",
                    "No answer was generated.",
                )

                st.write(answer)

                # --------------------------------------
                # 8. Display retrieved sources
                # --------------------------------------

                st.markdown("### Retrieved sources")

                sources = result.get("sources", [])

                if sources:

                    for number, source in enumerate(
                        sources,
                        start=1,
                    ):

                        source_name = source.get(
                            "source",
                            "Unknown source",
                        )

                        page_number = source.get("page")

                        if page_number is not None:
                            page_label = f" · Page {page_number}"
                        else:
                            page_label = ""

                        with st.expander(
                            f"{number}. {source_name}{page_label}"
                        ):

                            # Source excerpt
                            excerpt = source.get(
                                "excerpt",
                                "No excerpt available.",
                            )

                            st.write(excerpt)

                            # Retrieval distance
                            distance = source.get("distance")

                            if distance is not None:

                                st.caption(
                                    f"Chroma distance score: {distance:.4f}"
                                )

                else:

                    st.info(
                        "No source chunks were retrieved."
                    )

                # --------------------------------------
                # 9. Pipeline diagnostics
                # --------------------------------------

                with st.expander("RAG pipeline diagnostics"):

                    if "is_relevant" in result:

                        st.write(
                            "Documents relevant:",
                            result["is_relevant"],
                        )

                    if "is_grounded" in result:

                        st.write(
                            "Answer grounded:",
                            result["is_grounded"],
                        )

                    if "generation_attempts" in result:

                        st.write(
                            "Generation attempts:",
                            result["generation_attempts"],
                        )

                    if "retrieval_scores" in result:

                        st.write(
                            "Retrieval scores:",
                            result["retrieval_scores"],
                        )

        except Exception as exc:

            st.error(
                f"RAG execution failed: {exc}"
            )

            st.info(
                "Please check the error above. "
                "If it relates to Ollama, verify that Ollama "
                "is running and the configured model is available."
            )
