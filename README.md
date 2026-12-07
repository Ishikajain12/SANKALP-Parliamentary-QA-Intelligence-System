# SANKALP — Parliamentary Q&A Intelligence System

SANKALP is a Retrieval-Augmented Generation (RAG) application designed to explore official English Rajya Sabha parliamentary questions and answers related to the Ministry of Panchayati Raj.

The system combines document processing, structured question-and-answer extraction, hybrid retrieval, and AI-generated summaries to make parliamentary information easier to access and understand.

SANKALP preserves the original official answer text and provides source-document and page references alongside AI-generated summaries.

## Features

- PDF text extraction with PyMuPDF.
- Structured parliamentary question-and-answer extraction.
- Source provenance with PDF names and page references.
- MongoDB-based document and question storage.
- Keyword, semantic, and hybrid search.
- Semantic embeddings using Sentence Transformers.
- Evidence-grounded AI summaries through the Groq API.
- Question-number and question-text matching before semantic fallback.
- Official answer and AI summary presented separately.
- Source references linked to retrieved parliamentary records.
- Conversation support for follow-up questions.
- FastAPI backend and React/TypeScript frontend.

## Technology Stack

**Backend:** Python, FastAPI, Uvicorn, PyMuPDF

**Frontend:** React, TypeScript, Vite

**Database:** MongoDB, PyMongo

**Retrieval and AI:** RAG, Sentence Transformers, all-MiniLM-L6-v2, Groq API

## Project Structure

```text
SANKALP/
├── app/
│   ├── api/              API routes and schemas
│   ├── config/           Application settings
│   ├── database/         MongoDB connections and repositories
│   ├── ingestion/        PDF and Q&A processing
│   ├── llm/              LLM client and prompts
│   ├── rag/              Evidence models and filtering
│   ├── search/            Keyword, semantic and hybrid search
│   └── services/         Application services
├── data/
│   ├── raw/pdfs/         Source PDF documents
│   └── processed/        Generated text and JSON
├── frontend/             React and Vite application
├── scripts/              Processing and ingestion scripts
├── tests/                Automated tests
├── .env.example          Environment configuration template
├── requirements.txt      Python dependencies
└── README.md
```

## Prerequisites

- macOS or another supported operating system
- Python 3.11 or newer
- Node.js 18 or newer and npm
- MongoDB instance (local or MongoDB Atlas)
- Groq API key for AI-generated summaries

Search and official-answer retrieval can be tested without an LLM API key, provided the database and indexed data are available.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd SANKALP
```

Replace `<YOUR-REPOSITORY-URL>` with your GitHub repository URL.

### 2. Set up the Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

## Configuration

Create your local environment file:

```bash
cp .env.example .env
```

Open `.env` and configure the required values.

Important environment variables:

| Variable                | Purpose                            |
| ----------------------- | ---------------------------------- |
| `APP_NAME`              | Application name                   |
| `MONGODB_URI`           | MongoDB connection string          |
| `MONGODB_DATABASE`      | MongoDB database name              |
| `RAW_PDF_DIR`           | Source PDF directory               |
| `PROCESSED_TEXT_DIR`    | Extracted text directory           |
| `PROCESSED_JSON_DIR`    | Structured JSON directory          |
| `EMBEDDING_MODEL`       | Sentence Transformer model         |
| `SEMANTIC_MIN_SCORE`    | Minimum semantic similarity        |
| `RAG_TOP_K`             | Maximum retrieved evidence records |
| `LLM_PROVIDER`          | LLM API base URL                   |
| `LLM_MODEL`             | LLM model name                     |
| `LLM_API_KEY`           | API key for the LLM provider       |
| `LLM_TIMEOUT_SECONDS`   | LLM request timeout                |
| `CORS_ALLOWED_ORIGINS`  | Allowed frontend origins           |
| `RATE_LIMIT_PER_MINUTE` | API rate limit                     |

Never commit `.env`, API keys, passwords, or other secret material. Only the safe `.env.example` template should be included in the repository.

## Data Processing and Ingestion

Place the official PDF documents in:

```text
data/raw/pdfs/
```

Activate the virtual environment and run the processing pipeline from the project root:

```bash
python scripts/process_pdfs.py data/raw/pdfs data/processed/text
python scripts/extract_qa.py data/raw/pdfs data/processed/json
python scripts/ingest_to_mongodb.py
python scripts/create_embeddings.py
```

The pipeline performs the following operations:

1. Extracts selectable PDF text page by page using PyMuPDF.
2. Identifies parliamentary questions, answers, ministers, subquestions, and annexures.
3. Stores structured question records in MongoDB.
4. Generates semantic embeddings using the configured embedding model.
5. Stores derived vectors separately for retrieval.

The MongoDB ingestion process is designed to be idempotent. Embeddings can be rebuilt when source records or the embedding model change:

```bash
python scripts/create_embeddings.py --rebuild
```

## Running the Application

The backend and frontend run separately.

### 1. Start the backend

From the project root, activate the virtual environment if it is not already active:

```bash
source .venv/bin/activate
```

Start the FastAPI server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Backend URLs:

- API: [http://localhost:8000](http://localhost:8000)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)
- Swagger documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- OpenAPI schema: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

### 2. Start the frontend

Open a second Terminal window:

```bash
cd frontend
npm run dev
```

Frontend URL:

[http://localhost:5173](http://localhost:5173)

The frontend uses the backend at `http://localhost:8000` by default.

To configure another backend URL, create or update the frontend environment configuration using:

```text
VITE_API_BASE_URL=http://localhost:8001
```

Stop the backend and frontend using `Ctrl + C` in their respective Terminal windows.

## API Endpoints

| Method | Endpoint                         | Purpose                              |
| ------ | -------------------------------- | ------------------------------------ |
| `GET`  | `/health`                        | Service health                       |
| `POST` | `/api/v1/search`                 | Keyword search                       |
| `POST` | `/api/v1/search/semantic`        | Semantic search                      |
| `POST` | `/api/v1/search/hybrid`          | Combined keyword and semantic search |
| `POST` | `/api/v1/rag/retrieve`           | Evidence retrieval                   |
| `POST` | `/api/v1/ask`                    | Official answer and AI summary       |
| `POST` | `/api/v1/conversations`          | Create a conversation                |
| `GET`  | `/api/v1/conversations/{id}`     | Retrieve conversation state          |
| `POST` | `/api/v1/conversations/{id}/ask` | Ask a follow-up question             |

## RAG and Retrieval Workflow

SANKALP follows a document-processing and retrieval workflow:

1. Official parliamentary PDFs are processed and their text is extracted.
2. Structured questions and answers are identified.
3. Extracted records are validated and stored in MongoDB.
4. Semantic embeddings are generated and stored separately.
5. A user submits a natural-language question through the frontend.
6. The backend retrieves relevant evidence using question matching and hybrid retrieval.
7. The selected evidence record supplies the official answer, AI summary context, and source references.

The official answer remains distinct from the AI-generated summary. Source information includes the relevant document and page references.

## Testing

Run the automated test suite from the project root:

```bash
python -m pytest -q
```

Useful focused test commands:

```bash
python -m pytest tests/test_qa_extractor.py -q
python -m pytest tests/test_rag_and_ask.py -q
python -m pytest tests/professional/test_question_accuracy.py -q
python -m pytest tests/professional/test_natural_question_accuracy.py -q
```

Run the evaluation script:

```bash
python -m scripts.evaluate_system
```

Tests use `mongomock` and deterministic models where possible, reducing the need for a live MongoDB connection or paid LLM calls.

## Security and Operational Notes

- Keep `.env` local and never commit credentials.
- Rotate any API key that has accidentally been exposed.
- Do not commit `.venv`, `node_modules`, build output, Python caches, or generated processing files.
- Treat source PDFs as read-only input.
- MongoDB is required for the running application.
- Test fixtures use `mongomock`.
- AI summaries are generated using retrieved evidence; the official answer remains the extracted source text.
- Configure CORS and rate limiting according to your environment.

## Source Material and Usage

The application processes official parliamentary documents. Use and redistribute source PDFs only in accordance with their applicable official publication terms.

The software's licensing terms should be established separately before public distribution. No license is implied for third-party documents or assets.

## Dataset and Source Documents

SANKALP was developed using official Rajya Sabha parliamentary question-and-answer documents related to the Ministry of Panchayati Raj.

The original PDF documents are retained locally and are not included in this public repository.

To run the complete application:

1. Visit the official [Digital Sansad website](https://sansad.in/rs).
2. Obtain the relevant parliamentary question-and-answer PDFs.
3. Place the PDF files in `data/raw/pdfs/`.
4. Follow the data processing and ingestion instructions below.

The application processes these documents locally for extraction, retrieval, and AI-generated summaries.
