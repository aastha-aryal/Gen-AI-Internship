import os
import time
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai.errors import APIError
from dotenv import load_dotenv


st.set_page_config(page_title="Study Helper", page_icon="📚")
st.header("📚 Study Helper")
st.write("Upload your notes in the sidebar, then choose what you want to do.")

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# If deployed on Streamlit Cloud
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
DB_PATH = "./study_helper_db"
DISTANCE_LIMIT = 1.1      # if the best chunk is further than this, it is "not relevant"
NUM_QUESTIONS = 5
MAX_NOTES_CHARS = 10000
ALL_FILES = "All files"
MAX_TRIES = 2

# The three modes
MODE_ASK = "Ask a question"
MODE_SUMMARY = "Summarise"
MODE_QUIZ = "Make a quiz"
BUTTON_LABELS = {
    MODE_ASK: "Ask",
    MODE_SUMMARY: "Summarise my notes",
    MODE_QUIZ: "Make my quiz",
}

ASK_PROMPT = """You are a helpful study assistant.
Answer the question using the notes below.
If the notes do not contain the answer, say so first, then give a short answer
from general knowledge.

Notes:
{context}

Question:
{question}

Give a clear and concise answer."""

NO_NOTES_PROMPT = """You are a helpful study assistant.
No relevant information was found in the student's notes for this question.
Answer using general knowledge, and briefly mention that this answer is not
based on the student's notes.

Question:
{question}"""

SUMMARY_PROMPT = """You are a helpful study assistant.
Summarise the notes below in 5 short and simple language (words) bullet points that a student can revise quickly.
Use only the information in the notes.

Notes:
{notes}"""

QUIZ_PROMPT = """You are a helpful study assistant.
Write {n}  short and simple language (words) multiple-choice quiz questions based only on the notes below.
Each question needs 4 options (A, B, C, D) and exactly one correct option.

Format rules:
- Number the questions from 1 to {n}.
- Do NOT show the answers next to the questions.
- After the last question, write the word ANSWERS: on its own line, then the answer key, for example: 1. B - short reason.

Notes:
{notes}"""

if not api_key:
    st.error("No GEMINI_API_KEY found. Add it to a .env.")
    st.stop()

# ---------------------------------------------------------------
# Load heavy things only once
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the AI model... this can take a few minutes.")
def load_resources():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    gemini_client = genai.Client(api_key=api_key)
    db_client = chromadb.PersistentClient(path=DB_PATH)
    collection = db_client.get_or_create_collection(name="study_helper_notes")
    return model, gemini_client, collection

embedding_model, gemini_client, collection = load_resources()


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def add_uploaded_files(files):
    """Split each file into paragraphs and store them in the database."""
    total_added = 0
    for file in files:
        try:
            text = file.getvalue().decode("utf-8")
        except Exception as error:
            st.sidebar.warning(f"Could not read {file.name}: {error}")
            continue

        # One chunk per paragraph 
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            st.sidebar.warning(f"{file.name} is empty, skipping it.")
            continue

        # If the same file was added before, remove the old chunks first
        collection.delete(where={"source": file.name})

        ids = [f"{file.name}_{i}" for i in range(len(paragraphs))]
        embeddings = embedding_model.encode(paragraphs).tolist()
        collection.add(
            ids=ids,
            documents=paragraphs,
            embeddings=embeddings,
            metadatas=[{"source": file.name, "chunk": i} for i in range(len(paragraphs))],
        )
        total_added += len(paragraphs)
    return total_added


def get_file_names():
    """Names of all files that are stored in the database."""
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metadatas})


def get_all_notes(selected_file):
    """Join all stored chunks (in their original order) into one text."""
    where = None if selected_file == ALL_FILES else {"source": selected_file}
    data = collection.get(where=where)
    pairs = sorted(
        zip(data["metadatas"], data["documents"]),
        key=lambda pair: (pair[0]["source"], pair[0]["chunk"]),
    )
    text = "\n\n".join(doc for _, doc in pairs)
    sources = sorted({meta["source"] for meta, _ in pairs})
    was_cut = len(text) > MAX_NOTES_CHARS
    return text[:MAX_NOTES_CHARS], sources, was_cut


def ask_gemini(prompt):
    """Send a prompt to Gemini and return the text of the reply.
    If the main model is busy (error 500 or 503), try again, then use the backup model."""
    last_error = None
    for model_name in [MODEL_NAME, FALLBACK_MODEL]:
        for attempt in range(1, MAX_TRIES + 1):
            try:
                response = gemini_client.models.generate_content(
                    model=model_name, contents=prompt
                )
                return response.text if response.text else ""
            except APIError as error:
                last_error = error
                if error.code == 404:      # this model is not available -> try the next one
                    break
                if error.code not in (500, 503):
                    raise                  # a different problem (key, limit...) -> show it
                if attempt < MAX_TRIES:
                    time.sleep(attempt * 3)  # wait a few seconds, then try again
    raise last_error


# ---------------------------------------------------------------
# The three modes
# ---------------------------------------------------------------
def run_ask(question, selected_file):
    # --- Retrieval: find the 3 chunks closest in meaning to the question ---
    context = None
    sources = []

    where = None if selected_file == ALL_FILES else {"source": selected_file}
    available = len(collection.get(where=where, include=[])["ids"])

    if available > 0:
        question_embedding = embedding_model.encode(question).tolist()
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=min(3, available),
            where=where,
        )
        chunks = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        if chunks and min(distances) <= DISTANCE_LIMIT:
            context = "\n".join(f"Context {i}: {c}" for i, c in enumerate(chunks, start=1))
            sources = sorted({m["source"] for m in metadatas})

    # --- Generation ---
    if context:
        prompt = ASK_PROMPT.format(context=context, question=question)
    else:
        prompt = NO_NOTES_PROMPT.format(question=question)

    with st.spinner("Thinking..."):
        answer = ask_gemini(prompt)

    st.subheader("Answer")
    st.write(answer if answer else "The model returned an empty answer.")

    if context:
        st.caption("Sources: " + ", ".join(sources))
        with st.expander("Retrieved context (click to view)"):
            st.write(context)
    else:
        st.caption("No matching text found in your notes.")


def run_summary(selected_file):
    notes, sources, was_cut = get_all_notes(selected_file)

    with st.spinner("Writing your summary..."):
        summary = ask_gemini(SUMMARY_PROMPT.format(notes=notes))

    st.subheader("Summary")
    st.write(summary if summary else "The model returned an empty answer.")
    st.caption("Based on: " + ", ".join(sources))
    if was_cut:
        st.caption("Your notes were long, so only the first part was used.")


def run_quiz(selected_file):
    notes, sources, was_cut = get_all_notes(selected_file)

    with st.spinner("Making your quiz..."):
        quiz = ask_gemini(QUIZ_PROMPT.format(n=NUM_QUESTIONS, notes=notes))

    st.subheader("Quiz")
    if not quiz:
        st.write("The model returned an empty answer.")
        return

    # Can hide the answers until the student wants to see them.
    if "ANSWERS:" in quiz:
        questions, answers = quiz.split("ANSWERS:", 1)
        st.write(questions.strip())
        with st.expander("Show answers"):
            st.write(answers.strip())
    else:
        st.write(quiz)

    st.caption("Based on: " + ", ".join(sources))
    if was_cut:
        st.caption("Your notes were long, so only the first part was used.")


# ---------------------------------------------------------------
# Sidebar: manage notes
# ---------------------------------------------------------------
st.sidebar.title("Your notes")
uploaded_files = st.sidebar.file_uploader(
    "Upload .txt files", type=["txt"], accept_multiple_files=True
)

if st.sidebar.button("Add to database"):
    if not uploaded_files:
        st.sidebar.warning("Please choose at least one file first.")
    else:
        added = add_uploaded_files(uploaded_files)
        st.sidebar.success(f"Added {added} chunks.")

if st.sidebar.button("Clear all notes"):
    existing_ids = collection.get(include=[])["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)
    st.sidebar.info("All notes were removed.")

st.sidebar.write(f"Chunks stored: **{collection.count()}**")

selected_file = st.sidebar.selectbox("Use notes from:", [ALL_FILES] + get_file_names())

# ---------------------------------------------------------------
# Main area UI
# ---------------------------------------------------------------
if collection.count() == 0:
    st.info("No notes yet. Upload some .txt files in the sidebar to get started.")

mode = st.radio("What do you want to do?", [MODE_ASK, MODE_SUMMARY, MODE_QUIZ], horizontal=True)

question = ""
if mode == MODE_ASK:
    question = st.text_input("Your question:")

if st.button(BUTTON_LABELS[mode]):
    if mode == MODE_ASK and not question.strip():
        st.warning("Please type a question first.")
    elif mode != MODE_ASK and collection.count() == 0:
        st.warning("Please upload your notes and click 'Add to database' first.")
    else:
        try:
            if mode == MODE_ASK:
                run_ask(question, selected_file)
            elif mode == MODE_SUMMARY:
                run_summary(selected_file)
            else:
                run_quiz(selected_file)
        except APIError as error:
            if error.code == 503:
                st.warning("Gemini is very busy right now. Please wait a minute and try again.")
            elif error.code == 429:
                st.warning("The free usage limit was reached. Please wait a while and try again.")
            else:
                st.error(f"Gemini API error: {error}")
        except Exception as error:
            st.error(f"Something went wrong: {error}")
