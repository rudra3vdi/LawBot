import streamlit as st

from vector_database import (
    upload_pdf,
    load_pdf,
    create_chunks,
    create_vector_store,
)
from rag_pipeline import answer_query, retrieve_docs

st.set_page_config(page_title="LegalLens", layout="wide")
st.title("⚖️ LegalLens - RAG + LLM + AI Legal Aid")

# -----------------------------
# PDF upload
# -----------------------------
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file:
    # Streamlit reruns this whole script on every interaction, so only embed a
    # file once and keep its vector store for this session.
    file_key = f"{uploaded_file.name}-{uploaded_file.size}"
    if st.session_state.get("file_key") != file_key:
        st.session_state.pop("vector_store", None)
        try:
            with st.spinner("Processing PDF and creating embeddings..."):
                file_path = upload_pdf(uploaded_file)
                documents = load_pdf(file_path)
                chunks = create_chunks(documents)
                st.session_state.vector_store = create_vector_store(chunks)
            st.session_state.file_key = file_key
        except Exception as e:
            st.session_state.pop("file_key", None)
            st.error(f"⚠ Could not process this PDF: {e}")

    if "vector_store" in st.session_state:
        st.success(f"✅ {uploaded_file.name} processed successfully!")
else:
    # File removed: forget the old document.
    st.session_state.pop("file_key", None)
    st.session_state.pop("vector_store", None)

# -----------------------------
# User query input
# -----------------------------
user_query = st.text_area(
    "Enter your question:",
    height=150,
    placeholder="Ask anything from the uploaded PDF...",
)

ask_question = st.button("Ask LegalLens")

# -----------------------------
# Handle question submission
# -----------------------------
if ask_question:
    if "vector_store" in st.session_state and user_query.strip():
        # Display only the user question
        st.chat_message("user").write(user_query)

        try:
            with st.spinner("Thinking..."):
                # Retrieve relevant docs and generate response
                retrieved_docs = retrieve_docs(
                    user_query, vector_store=st.session_state.vector_store
                )
                response = answer_query(documents=retrieved_docs, query=user_query)
        except Exception as e:
            st.error(f"⚠ Could not generate an answer: {e}")
        else:
            # Display only the assistant's answer
            st.chat_message("assistant").write(response)

    else:
        st.error("⚠ Please upload a PDF and enter a question.")
