# Study Helper (Capstone Project)

A small web app that turns your study notes into a study tool. Upload your
notes, then ask questions, get a short summary, or take a 5-question quiz.

Built with **Streamlit**, **ChromaDB** and **Google Gemini**.
It grew out of my Week 8 RAG app and Week 11 deployment work.

## Problem statement

Students often have long notes and no quick way to revise from them.
Reading everything again takes time, and it is hard to test yourself.

## My solution

The Study Helper reads the notes the student uploads and offers three things:

| Mode | What it does |
|------|--------------|
| **Ask a question** | Finds the most relevant parts of the notes and answers from them |
| **Summarise** | Writes 5 short bullet points covering the notes |
| **Make a quiz** | Writes 5 multiple-choice questions, with the answers hidden until you click "Show answers" |

## How it works

1. You upload `.txt` files. Each paragraph becomes a "chunk".
2. Each chunk is turned into an embedding (`all-MiniLM-L6-v2`) and stored in ChromaDB.
3. **Ask mode (retrieval):** the 3 chunks closest in meaning to your question are
   found and sent to Gemini together with the question.
   If nothing is close enough, Gemini answers from general knowledge and says so.
4. **Summarise and Quiz modes:** all chunks of the chosen notes are put back in
   their original order and sent to Gemini (long notes are cut at 12,000 characters).
5. Each mode has its own prompt (see the top of `chatbot.py`).

## Files

| File | Purpose |
|------|---------|
| `chatbot.py` | The Streamlit app |
| `requirements.txt` | Python packages needed |
| `.env.example` | Template for the API key |
| `.gitignore` | Keeps the key and the database out of GitHub |
| `sample_docs/sample_notes.txt` | Sample notes to try the app |
| `TEST_RESULTS.md` | Tests I ran and their results |

## Setup (run locally)

1. Install Python 3.10 or newer.
2. Open a terminal in this folder. Optionally create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # Mac / Linux
   ```
3. Install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
4. Get a free API key from Google AI Studio (https://aistudio.google.com).
5. Copy `.env.example` to a new file named `.env` and paste your key:
   ```
   GEMINI_API_KEY=your_real_key_here
   ```
6. Start the app:
   ```
   python -m streamlit run chatbot.py
   ```
   It opens at http://localhost:8501. The first start is slow because the
   embedding model downloads once (about 90 MB).

## How to use

1. In the sidebar, upload one or more `.txt` files (try `sample_docs/sample_notes.txt`).
2. Click **Add to database**.
3. If you uploaded several files, choose which one to use under **Use notes from**.
4. Choose a mode: **Ask a question**, **Summarise** or **Make a quiz**.
5. Click the button. For a question, type it in the box first.
6. Use **Clear all notes** to start over.

Tip: separate ideas with a blank line in your notes, so each idea becomes its own chunk.

## Keeping the API key safe

- The key is never written in the code. It is read from the `GEMINI_API_KEY`
  environment variable (from `.env` locally, or Secrets when deployed).
- `.env` is listed in `.gitignore`, so it is not uploaded to GitHub.
- Only `.env.example` (with a fake value) is shared.

## Deploying on Streamlit Community Cloud

1. Push this folder to a GitHub repository (check that `.env` is NOT included).
2. Go to https://share.streamlit.io and click **New app**.
3. Choose the repository and branch, and set the main file to `chatbot.py`.
4. Open **Advanced settings > Secrets** and add:
   ```
   GEMINI_API_KEY = "your_real_key_here"
   ```
5. Click **Deploy**.

On the free cloud tier the database is temporary, so uploaded notes may
disappear when the app restarts. Upload them again if needed.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `streamlit` is not recognized | Use `python -m streamlit run chatbot.py` |
| "No GEMINI_API_KEY found" | Check the `.env` file name and that the key is on one line |
| Gemini API error | Check the key is valid and you have not reached the free usage limit |
| Model not found error | Set `GEMINI_MODEL` in `.env` to a model available to you |
| Answers ignore my notes | Click **Add to database** after uploading, and separate ideas with blank lines |

## Testing

See `TEST_RESULTS.md` for the tests I ran on all three modes.

## Limitations

- Only `.txt` files are supported.
- Very long notes are cut before summary and quiz, so the end may be left out.
- Quiz and summary quality depends on the model and on how clear the notes are.

## What I would improve with more time

- Support PDF and Word files, since many notes are in those formats.
- For long notes, summarise section by section so nothing is cut.
- Let the student choose the number of quiz questions and the difficulty.
- Let the student answer the quiz in the app and show a score.
- Save each user's notes separately so the deployed app can be shared safely.
