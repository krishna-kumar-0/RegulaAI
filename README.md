# RegulaAI – AI-Powered Regulatory Compliance Copilot

RegulaAI is an AI-powered regulatory intelligence assistant designed to help compliance analysts explore and understand RBI regulatory guidelines relevant to NBFCs.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant regulatory passages and generate context-grounded answers using a locally hosted Large Language Model.

## Key Features

- **Multi-Document RAG:** Processes multiple RBI regulatory documents.
- **Semantic Search:** Uses Sentence Transformers and FAISS for vector-based retrieval.
- **Keyword Search:** Uses BM25 for keyword-based retrieval.
- **Hybrid Retrieval:** Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
- **Local LLM Integration:** Uses Ollama with Qwen 2.5 3B for answer generation.
- **Source Metadata:** Retains document titles, RBI reference numbers, page numbers, and source URLs.
- **Citation Validation:** Checks whether generated inline citations match retrieved source IDs and page numbers.
- **Retrieval Evaluation:** Includes evaluation scripts and test queries.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Retrieval Fusion | Reciprocal Rank Fusion |
| LLM | Qwen 2.5 3B |
| LLM Runtime | Ollama |
| PDF Processing | PyMuPDF |
| Data Handling | JSONL, CSV |

## Architecture

```text
RBI Regulatory Documents
          |
          v
     PDF Extraction
          |
          v
       Chunking
          |
          v
   Text Embeddings
          |
          v
      FAISS Index
          |
User Question
          |
          v
   Hybrid Retrieval
    /          \
Semantic       BM25
Search         Search
    \          /
     RRF Fusion
          |
          v
   Relevant Chunks
          |
          v
     Ollama LLM
          |
          v
  Grounded Answer
          |
          v
 Citation Validation
```

## Project Structure

```text
regula-ai/
├── Data/
│   ├── Raw/
│   └── processed/
├── build_vector_index.py
├── evaluate_retrieval.py
├── evaluation_queries.json
├── extract_documents.py
├── inspect_pdfs.py
├── inspect_ovd_page.py
├── rag_answer.py
├── requirements.txt
├── search_bm25.py
├── search_hybrid.py
├── search_regulations.py
├── source_registry.csv
├── test_ollama.py
├── test_retriever.py
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RegulaAI.git
cd RegulaAI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Install Ollama and download the model

Install Ollama, then run:

```bash
ollama pull qwen2.5:3b
```

Make sure the Ollama service is running.

### 6. Prepare regulatory documents

Place the required RBI PDF documents in `Data/Raw/`.

Update `source_registry.csv` with the corresponding document metadata.

### 7. Extract and index documents

```bash
python extract_documents.py
python build_vector_index.py
```

### 8. Run RegulaAI

```bash
python rag_answer.py
```

## Current Project Status

- [x] PDF text extraction
- [x] Regulatory document chunking
- [x] FAISS vector indexing
- [x] BM25 keyword retrieval
- [x] Hybrid retrieval using RRF
- [x] Local Ollama LLM integration
- [x] Basic citation validation
- [ ] Semantic citation verification
- [ ] Improved regulatory answer accuracy
- [ ] FastAPI backend
- [ ] Streamlit interface
- [ ] Automated RAG evaluation

## Important Disclaimer

RegulaAI is an educational and decision-support project. It does not provide legal advice or replace official RBI publications, professional compliance review, or legal interpretation.

Users should verify regulatory requirements against the latest applicable official RBI directions.

## Author

**Krishna Kumar**

Computer Science Engineering | AI/ML | Generative AI | RAG

