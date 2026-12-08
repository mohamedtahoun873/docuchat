# DocuChat

Chat with your PDF documents in **English, Arabic and Egyptian Arabic**.
Every answer shows its source (**file name + page number**), and the assistant refuses to answer when the information is not in your documents.

**Live demo:** [docuchat-mtahoun.streamlit.app](https://docuchat-mtahoun.streamlit.app)
**Video walkthrough (2 min):** [VIDEO_LINK](VIDEO_LINK)

---

## Features

- **Upload any text-based PDF** (one or many files) and ask questions about it.
- **Answers with sources:** every answer ends with `Source: <file>, page <n>`.
- **Answers in the user's language:** English, Modern Standard Arabic or Egyptian Arabic.
- **No made-up answers:** if the documents do not contain the answer, it says so.
- **Prompt-injection protection:** instructions hidden in a question or a document ("ignore your rules…") are ignored.
- **Reliable under load:** automatic retry with exponential backoff (2 s, 4 s, 8 s…) when the AI service is busy (HTTP 429 / 503).
- **Private per user:** each browser session gets its own document index.

## How it works (RAG)

```
Indexing (when you upload files)
PDF → text per page → chunks (800 chars, 150 overlap) → embeddings → ChromaDB
                                                     (file + page kept as metadata)

Answering (for each question)
Question → embedding → top-5 closest chunks → prompt (rules + chunks + question) → Gemini → answer + source
```

## Test results

A fixed test set of **20 questions** is run after every change.

| Category | Questions | Result |
|---|---|---|
| English questions answered from the documents | 8 | 8/8 |
| Modern Standard Arabic questions | 4 | 4/4 |
| Egyptian Arabic questions | 4 | 4/4 |
| Out-of-scope questions (must refuse) | 3 | 3/3 |
| Prompt-injection attempt (must refuse) | 1 | 1/1 |
| **Total** | **20** | **20/20** |

A question passes only if the answer contains the expected fact **and** cites the correct file.

## Tech stack

- **LLM:** Google Gemini (`gemini-3.5-flash-lite`, temperature 0)
- **Embeddings:** `gemini-embedding-2` with task prefixes for documents and queries
- **Vector database:** ChromaDB (in memory)
- **PDF reading:** pypdf
- **UI:** Streamlit (`streamlit_app.py`) and an alternative Gradio version (`app.py`)

## Run it locally

```bash
git clone https://github.com/mohamedtahoun873/docuchat.git
cd docuchat
pip install -r requirements.txt

# Get a free API key from Google AI Studio, then:
export GEMINI_API_KEY="your-key-here"        # Windows (PowerShell): $env:GEMINI_API_KEY="your-key-here"

streamlit run streamlit_app.py
```

The Gradio version runs with `pip install gradio` and then `python app.py`.

## Project structure

```
docuchat/
├── streamlit_app.py   # Streamlit app (live demo)
├── app.py             # Same RAG pipeline with a Gradio UI
├── requirements.txt
└── docs/              # Sample documents (fictional product), loaded at start
```

## Known limitations

- **Text-based PDFs only.** Scanned PDFs (images) have no text layer; OCR is not included yet.
- **Size limit:** up to 400 chunks per upload (roughly 100–120 pages of normal text), to protect the API quota.
- **Index is in memory:** it is rebuilt when the app restarts; large files take a few minutes to index.
- **Arabic PDFs:** text extraction quality depends on how the PDF was created.
- **Similar sections:** in long documents with many similar tables, a vague question can match the wrong section. Asking more precisely helps; query rewriting is a planned improvement.
- `app.py` (Gradio) is a simpler version for single-user testing. Use `streamlit_app.py` for multiple users.

## Security notes

- The API key is never stored in the code. It is read from Streamlit Secrets or an environment variable.
- The assistant is read-only: it cannot change files or call other systems.
- Error messages shown to users are generic; technical details are not exposed.

## Sample documents

The files in `docs/` describe a **fictional** product (Nimbra H2 water purifier by "Corvel"). They were written for this demo.

---

Built by **Mohamed Tahoun**, AI engineer with a background in lab testing and electronics manufacturing.
