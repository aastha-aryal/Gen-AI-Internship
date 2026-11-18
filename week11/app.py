"""
Week 11 - Simple RAG App, ready for deployment (Streamlit)

Changes from Week 8:
1. Users can upload .txt files in the page itself (no notebook needed).
2. The API key is read from an environment variable / secrets, never hard coded.
3. Friendlier messages and layout for non-technical users.

Run it from a terminal:
    streamlit run app.py
"""

import os
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai.errors import APIError
from dotenv import load_dotenv

# ---------------------------------------------------------------
# Configuration (nothing secret is written in this file)
# ---------------------------------------------------------------
load_dotenv()  # reads the .env file when running locally

api_key = os.getenv("GEMINI_API_KEY")

# When deployed on Streamlit Cloud, the key is stored in "Secrets" instead.
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
DB_PATH = "./week11_rag_db"
DISTANCE_LIMIT = 1.1  # if the best chunk is further than this, treat it as "not relevant"

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.header("📄 Ask Questions About Your Documents")

if not api_key:
    st.error(
        "No GEMINI_API_KEY found. Add it to a .env file (local) "
        "or to the app Secrets (deployed). See the README."
    )
    st.stop()


# ---------------------------------------------------------------
# Load heavy things only once
# ---------------------------------------------------------------
@st.cache_resource
def load_resources():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    gemini_client = genai.Client(api_key=api_key)
    db_client = chromadb.PersistentClient(path=DB_PATH)
    collection = db_client.get_or_create_collection(name="week11_documents")
    return model, gemini_client, collection


embedding_model, gemini_client, collection = load_resources()


# ---------------------------------------------------------------
# Helper: add uploaded files to the database
# ---------------------------------------------------------------
def add_uploaded_files(files):
    total_added = 0
    for file in files:
        try:
            text = file.read().decode("utf-8")
        except Exception as error:
            st.sidebar.warning(f"Could not read {file.name}: {error}")
            continue

        # Same idea as Week 8: one chunk per paragraph
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            st.sidebar.warning(f"{file.name} is empty, skipping it.")
            continue

        ids = [f"{file.name}_{i}" for i in range(len(paragraphs))]
        embeddings = embedding_model.encode(paragraphs).tolist()
        collection.upsert(
            ids=ids,
            documents=paragraphs,
            embeddings=embeddings,
            metadatas=[{"source": file.name} for _ in paragraphs],
        )
        total_added += len(paragraphs)
    return total_added


# ---------------------------------------------------------------
# Sidebar: manage documents
# ---------------------------------------------------------------
st.sidebar.title("Your documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload .txt files", type=["txt"], accept_multiple_files=True
)

if st.sidebar.button("Add to database"):
    if not uploaded_files:
        st.sidebar.warning("Please choose at least one file first.")
    else:
        added = add_uploaded_files(uploaded_files)
        st.sidebar.success(f"Added {added} chunks.")

if st.sidebar.button("Clear all documents"):
    existing_ids = collection.get()["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)
    st.sidebar.info("All documents were removed.")

st.sidebar.write(f"Chunks stored: **{collection.count()}**")

# ---------------------------------------------------------------
# Main area: ask a question
# ---------------------------------------------------------------
if collection.count() == 0:
    st.info("No documents yet. Upload some .txt files in the sidebar to get started.")

question = st.text_input("Your question:")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        try:
            # --- Retrieval ---
            context = None
            sources = []

            if collection.count() > 0:
                question_embedding = embedding_model.encode(question).tolist()
                results = collection.query(
                    query_embeddings=[question_embedding], n_results=3
                )
                chunks = results["documents"][0]
                distances = results["distances"][0]
                metadatas = results["metadatas"][0]

                if chunks and min(distances) <= DISTANCE_LIMIT:
                    context = "\n".join(
                        f"Context {i}: {c}" for i, c in enumerate(chunks, start=1)
                    )
                    sources = sorted({m.get("source", "unknown") for m in metadatas})

            # --- Generation ---
            if context:
                prompt = f"""
Answer the question using the retrieved context when it is relevant.
If the context does not contain the answer, use your general knowledge.

Retrieved context:
{context}

Question:
{question}

Give a concise and accurate answer.
"""
            else:
                prompt = f"""
No relevant information was found in the user's documents for this question.
Answer using your general knowledge, and briefly mention that this answer is
not based on the user's own documents.

Question:
{question}
"""

            with st.spinner("Thinking..."):
                response = gemini_client.models.generate_content(
                    model=MODEL_NAME, contents=prompt
                )

            st.subheader("Answer")
            st.write(response.text if response.text else "The model returned an empty answer.")

            if context:
                st.caption("Sources: " + ", ".join(sources))
                with st.expander("Retrieved context (click to view)"):
                    st.write(context)
            else:
                st.caption("No matching text found in your documents.")

        except APIError as error:
            st.error(f"Gemini API error: {error}")
        except Exception as error:
            st.error(f"Something went wrong: {error}")