# PDF RAG Study Assistant 

PDF RAG Study Assistant is a small question-answering app that lets you ask questions about your own PDFs and get answers grounded only in their content. It extracts text from local PDFs, splits it into overlapping chunks, embeds the chunks with `all-MiniLM-L6-v2` and stores them in ChromaDB together with page metadata. For each question it retrieves the closest chunks, rejects weak matches with a configurable similarity threshold, and asks Groq to answer only from the accepted context. It works from the command line and through a local Streamlit web UI, and answers are written in Banglish with the source PDF names and page numbers shown separately.

---

## Table of Contents

1. [Flow Diagram](#flow-diagram)
2. [How to Run](#how-to-run)
3. [Project Files](#project-files)
4. [Technologies Used](#technologies-used)
5. [Feature Overview](#feature-overview)
6. [Tuning the Similarity Threshold](#tuning-the-similarity-threshold)
7. [Testing and Verification](#testing-and-verification)
8. [Troubleshooting](#troubleshooting)
9. [Important Notes](#important-notes)
10. [References](#references)

---

## Flow Diagram

### Class diagram: roles and system components

```mermaid
classDiagram
    direction LR

    class User {
        +uploadPDFs()
        +rebuildIndex()
        +selectPDFs()
        +askQuestion()
        +tuneThreshold()
    }
    class StreamlitUI {
        +app.py
        +PDFUpload()
        +ThresholdSlider()
        +SessionHistory()
        +SourcePages()
    }
    class CLI {
        +store_embeddings.py
        +search_pdf.py
        +rag_answer.py
    }
    class PDFReader {
        +read_pdf.py
        +extractText()
    }
    class Chunker {
        +chunk_pdf.py
        +overlappingChunks()
    }
    class EmbeddingStore {
        +store_embeddings.py
        +MiniLMEmbeddings()
        +buildOrRebuild()
    }
    class ChromaDB {
        +embeddings
        +pageMetadata
    }
    class Retrieval {
        +retrieval.py
        +queryTopChunks()
        +distanceThreshold()
    }
    class AnswerGenerator {
        +rag_answer.py
        +groundedPrompt()
        +BanglishAnswer()
    }
    class GroqLLM {
        +openai/gpt-oss-20b
    }

    User --> StreamlitUI : web workflow
    User --> CLI : command line workflow
    StreamlitUI --> EmbeddingStore : rebuild index
    CLI --> EmbeddingStore : build index
    EmbeddingStore --> PDFReader : text
    EmbeddingStore --> Chunker : chunks
    EmbeddingStore --> ChromaDB : stores
    StreamlitUI --> Retrieval : question
    CLI --> Retrieval : question
    Retrieval --> ChromaDB : similarity query
    Retrieval --> AnswerGenerator : accepted chunks only
    AnswerGenerator --> GroqLLM : context and question
```

### Question-answering flow

```mermaid
flowchart LR
    A[Local PDFs in data/] --> B[Extract text]
    B --> C[Split into<br/>overlapping chunks]
    C --> D[Embed with<br/>all-MiniLM-L6-v2]
    D --> E[(ChromaDB<br/>embeddings + pages)]
    Q[User question] --> F[Retrieve closest chunks]
    E --> F
    F --> G{Any chunk with<br/>distance <= threshold?}
    G -- No --> H[Do not call Groq<br/>Answer not found in PDF]
    G -- Yes --> I[Send accepted context<br/>to Groq]
    I --> J[Banglish answer +<br/>PDF names and pages]
```

---

## How to Run

### Requirements

- Python **3.11 or 3.12** recommended (on Windows, Python 3.14 can cause a `torchvision` or DLL error; install 3.11 or 3.12 and create a fresh virtual environment)
- One or more **text-based** PDFs
- A Groq API key

### Windows PowerShell

Run these commands from the project root (the folder containing `app.py`):

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy your PDFs into `data/`, then build the vector database:

```powershell
python src\store_embeddings.py
```

Set the Groq key for the current PowerShell window:

```powershell
$env:GROQ_API_KEY="your-groq-api-key"
```

Run the web app:

```powershell
streamlit run app.py
```

Or use the command line:

```powershell
python src\rag_answer.py
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/store_embeddings.py
export GROQ_API_KEY="your-groq-api-key"
export RAG_DISTANCE_THRESHOLD="0.75"
streamlit run app.py
```

### What each command does

| Command | What it does |
| --- | --- |
| `python -m pip install -r requirements.txt` | Installs the project dependencies |
| `python src\store_embeddings.py` | Reads the PDFs in `data/`, chunks and embeds them, and builds (or rebuilds) ChromaDB |
| `streamlit run app.py` | Starts the local web UI |
| `python src\rag_answer.py` | Asks questions from the command line with a Groq-grounded answer |
| `python src\search_pdf.py` | Shows accepted and rejected matches with their distances (for tuning) |

### Using the web UI

1. Upload PDFs in the UI (they are saved under `data/`) or copy them there yourself.
2. Click **Rebuild vector index**. This is required after uploading before you ask questions.
3. Choose one PDF or all PDFs.
4. Adjust the threshold live if needed.
5. Ask a question. The answer shows the accepted source PDF names and page numbers, and the question stays in the session history.

---

## Project Files

Important files and what each one does:

```text
pdf-rag-study-assistant-threshold-v2/
├── app.py                        # Streamlit web UI
├── data/                         # Put local PDFs here (PDFs are ignored by Git)
├── src/
│   ├── read_pdf.py               # PDF text extraction
│   ├── chunk_pdf.py              # Overlapping chunk creation
│   ├── store_embeddings.py       # Build/rebuild ChromaDB
│   ├── retrieval.py              # Shared retrieval + threshold filtering
│   ├── search_pdf.py             # Inspect accepted/rejected matches
│   └── rag_answer.py             # Groq-grounded answer generation
├── tests/
│   └── test_retrieval.py         # Threshold unit tests
├── .env.example                  # Template only; never commit a real key
├── .gitignore
└── requirements.txt              # Smaller, readable dependency list
```

---

## Technologies Used

- **Python:** Main language for PDF reading, chunking, embedding, retrieval and the command-line tools; versions 3.11 or 3.12 are recommended.
- **Streamlit:** Local web UI for uploading PDFs, rebuilding the index, selecting PDFs, tuning the threshold live and viewing session history.
- **`all-MiniLM-L6-v2` embeddings:** Turns PDF chunks and questions into vectors so semantically similar text can be found; the model is cached while the process runs.
- **ChromaDB:** Local vector database that stores chunk embeddings with page metadata and returns the closest chunks with distances.
- **Overlapping chunking:** Splits extracted text into overlapping pieces so answers that cross a chunk boundary are less likely to be lost.
- **Distance threshold filter:** Rejects retrieved chunks above a maximum distance (default `0.75`) so weak matches never reach the language model.
- **Groq (`openai/gpt-oss-20b`):** Generates the final Banglish answer using only the accepted PDF context; the threshold layer is independent of the provider.
- **Environment variables:** `GROQ_API_KEY` and `RAG_DISTANCE_THRESHOLD` configure the key and strictness without putting secrets in the code.
- **pytest:** Unit tests for the shared retrieval and threshold logic in `tests/test_retrieval.py`.

---

## Feature Overview

| Area | What it includes |
| --- | --- |
| **RAG pipeline** | Extract text → overlapping chunks → embeddings → ChromaDB with page metadata → retrieval → threshold filter → grounded Groq answer |
| **Threshold** | Configurable maximum distance (default `0.75`); if no chunk passes, Groq is not called and the app reports that the answer was not found in the PDF |
| **Shared retrieval** | One module, `src/retrieval.py`, used by both the CLI and Streamlit |
| **Web UI** | Local PDF upload, rebuild index, choose one or all PDFs, live threshold tuning, session question history |
| **Sources** | Accepted source PDF names and page numbers in the UI and CLI output |
| **Language** | Answers in Banglish; source names and pages shown separately |
| **Performance** | Embedding model loading is cached during a process |
| **Quality** | Threshold unit tests and a smaller, readable `requirements.txt` |

> **Note:** This is technically a maximum **distance** threshold (lower is better, as in ChromaDB), often called a similarity threshold in the UI. `0.75` is an initial value for this embedding model and should be tuned for your PDFs.

---

## Tuning the Similarity Threshold

Inspect the distances first:

```powershell
python src\search_pdf.py
```

Then change the value for the current terminal session. Lower values are stricter; higher values allow more context:

```powershell
$env:RAG_DISTANCE_THRESHOLD="0.85"
streamlit run app.py
```

Try a few questions whose answers are definitely in the PDFs and a few unrelated questions. A good threshold accepts the first group and rejects the second. The threshold affects retrieval only; it does not change the embedding model.

---

## Testing and Verification

```powershell
python -m pytest -q
```

The tests in `tests/test_retrieval.py` cover the threshold filtering in the shared retrieval module.

---

## Troubleshooting

| Problem | Solution |
| --- | --- |
| `torchvision` or DLL error on Windows with Python 3.14 | Install Python 3.11 or 3.12 and create a fresh virtual environment. |
| PowerShell blocks `.\.venv\Scripts\Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal, then activate again. |
| New PDF not found in answers | Run `python src\store_embeddings.py`, or click **Rebuild vector index** in the UI, after adding or changing PDFs. |
| "Answer not found in the PDF" for a question that should be answered | Inspect distances with `python src\search_pdf.py`, then raise `RAG_DISTANCE_THRESHOLD` (for example to `0.85`). |
| Unrelated questions still get answers | Lower `RAG_DISTANCE_THRESHOLD` to make retrieval stricter. |
| No text from a PDF | The PDF may be scanned or image-only; it needs OCR before text extraction can read it. |
| Groq answer fails | Check that `GROQ_API_KEY` is set in the current terminal window. |

---

## Important Notes

- Run `store_embeddings.py` again whenever PDFs are added or changed.
- Keep API keys out of Git. `.env.example` is only a template; never commit a real key.
- Uploaded PDFs are saved under `data/`, and PDFs are ignored by Git.
- Scanned/image-only PDFs need OCR before text extraction can read them.
- The current generator uses Groq (`openai/gpt-oss-20b`); the threshold layer is independent of the LLM provider.

---

## References

- [Python](https://www.python.org/doc/)
- [Streamlit](https://docs.streamlit.io/)
- [ChromaDB](https://docs.trychroma.com/)
- [Sentence Transformers: all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Groq](https://console.groq.com/docs)
- [pytest](https://docs.pytest.org/)
