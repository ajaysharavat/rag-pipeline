# Grounded | AI Knowledge Assistant

A source-grounded Python RAG application with a FastAPI API, CLI, static web UI,
local NumPy index, optional Pinecone storage, native Gemini generation, and
Markdown/JSON/PDF document loading, upload, deletion, and original PDF viewing.

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` to enable Gemini. API and Pinecone operations are
not required for offline tests.

## Run

```powershell
python -m unittest discover -s tests -v
python main.py
python rag.py --ask "What is the refund policy?" --show-sources
```

Open `http://localhost:8000/`.
