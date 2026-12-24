import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📄",
    layout="wide"
)


def extract_error_detail(response):
    try:
        data = response.json()
        return data.get("detail", response.text)
    except ValueError:
        return response.text or f"HTTP {response.status_code}"


def check_backend_health():
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            return True, response.json()
        return False, None
    except requests.exceptions.RequestException:
        return False, None


def fetch_documents():
    response = requests.get(f"{API_BASE_URL}/documents", timeout=10)
    response.raise_for_status()
    return response.json().get("documents", [])


def fetch_history(doc_id):
    response = requests.get(
        f"{API_BASE_URL}/documents/{doc_id}/history",
        timeout=10
    )
    response.raise_for_status()
    return response.json().get("history", [])


def upload_document(uploaded_file):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }
    response = requests.post(
        f"{API_BASE_URL}/upload",
        files=files,
        timeout=120
    )
    if response.status_code != 200:
        raise RuntimeError(extract_error_detail(response))
    return response.json()


def ask_question(doc_id, question):
    response = requests.post(
        f"{API_BASE_URL}/ask",
        json={"doc_id": doc_id, "question": question},
        timeout=180
    )
    if response.status_code != 200:
        raise RuntimeError(extract_error_detail(response))
    return response.json()


def render_assistant_metadata(sources, retrieved_chunks, latency_sec):
    if sources:
        pages = ", ".join(f"Page {s['page_number']}" for s in sources)
        source_text = f"**Sources:** {pages}"
    else:
        source_text = "**Sources:** None"

    st.caption(
        f"{source_text}  |  **Chunks used:** {retrieved_chunks}  |  **Latency:** {latency_sec:.2f}s"
    )


# --- Header ---
st.title("ResearchMate AI")
st.caption("Local RAG Document Assistant — FastAPI + FAISS + Qwen 2.5 (Ollama) + SQLite")

is_healthy, health_data = check_backend_health()

if not is_healthy:
    st.error(
        f"Cannot connect to the FastAPI backend at `{API_BASE_URL}`. "
        "Make sure Uvicorn is running in your first terminal."
    )
    st.stop()

# --- Sidebar: Upload & Document Selection ---
with st.sidebar:
    st.success(
        f"Backend Online ({health_data.get('indexed_documents', 0)} documents indexed)"
    )

    st.header("1. Upload a PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if st.button("Upload & Index PDF", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please select a PDF file first.")
        else:
            with st.spinner("Extracting text, generating embeddings, and building FAISS index..."):
                try:
                    new_doc = upload_document(uploaded_file)
                    st.session_state["selected_doc_id"] = new_doc["doc_id"]
                    st.success(
                        f"Indexed `{new_doc['filename']}` "
                        f"({new_doc['page_count']} pages, {new_doc['chunk_count']} chunks)."
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Upload failed: {error}")

    st.divider()
    st.header("2. Select Document")

    try:
        documents = fetch_documents()
    except requests.exceptions.RequestException as error:
        st.error(f"Could not load documents: {error}")
        documents = []

    selected_doc = None
    if not documents:
        st.info("No documents indexed yet. Upload a PDF above to get started.")
    else:
        doc_ids = [doc["doc_id"] for doc in documents]
        doc_map = {doc["doc_id"]: doc for doc in documents}

        default_index = 0
        saved_doc_id = st.session_state.get("selected_doc_id")
        if saved_doc_id in doc_ids:
            default_index = doc_ids.index(saved_doc_id)

        chosen_id = st.selectbox(
            "Active document",
            options=doc_ids,
            index=default_index,
            format_func=lambda d: f"{doc_map[d]['filename']} ({d})"
        )
        st.session_state["selected_doc_id"] = chosen_id
        selected_doc = doc_map[chosen_id]

        st.markdown(
            f"**Filename:** `{selected_doc['filename']}`  \n"
            f"**Document ID:** `{selected_doc['doc_id']}`  \n"
            f"**Pages:** {selected_doc['page_count']}  \n"
            f"**Chunks:** {selected_doc['chunk_count']}"
        )

# --- Main Area: Chat & Persistent SQLite History ---
if selected_doc is None:
    st.info("Upload or select a PDF document from the sidebar to start asking questions.")
    st.stop()

st.subheader(f"Chatting with: {selected_doc['filename']} (`{selected_doc['doc_id']}`)")

try:
    history = fetch_history(selected_doc["doc_id"])
except requests.exceptions.RequestException as error:
    st.error(f"Could not load query history: {error}")
    history = []

# Backend returns newest-first; reverse so chat displays oldest -> newest
if not history:
    st.info("No questions asked for this document yet. Ask your first question below!")
else:
    for item in reversed(history):
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            render_assistant_metadata(
                item["sources"],
                item["retrieved_chunks"],
                item["latency_sec"]
            )

# --- Chat Input ---
question = st.chat_input(f"Ask a question about {selected_doc['filename']}...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant chunks and generating grounded answer..."):
            try:
                result = ask_question(selected_doc["doc_id"], question)
                st.markdown(result["answer"])
                render_assistant_metadata(
                    result["sources"],
                    result["retrieved_chunks"],
                    result["latency_sec"]
                )
            except requests.exceptions.Timeout:
                st.error("Request timed out while waiting for the local LLM. Please try again.")
            except Exception as error:
                st.error(f"Error: {error}")