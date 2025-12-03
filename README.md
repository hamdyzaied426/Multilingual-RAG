# Multilingual RAG System

A production-ready Retrieval-Augmented Generation (RAG) system with multilingual support, built with FastAPI, FAISS, Sentence Transformers, and Groq LLM.

## Features

- **Multilingual Embeddings**: Support for 50+ languages using Sentence Transformers
- **Efficient Vector Search**: FAISS-based similarity search with configurable indexing
- **Advanced Query Processing**: Query expansion, reranking, and multi-turn conversations
- **LLM Integration**: Groq API for fast answer generation
- **Intelligent Caching**: Response and embedding caching for improved performance
- **REST API**: Production-ready FastAPI endpoints
- **Comprehensive Evaluation**: Retrieval and generation metrics (Precision@K, Recall@K, BLEU, ROUGE)

---

## Quick Start Guide

Follow these steps to get the RAG system up and running.

### Prerequisites

- Python 3.9 or higher
- Groq API key (free tier available)
- ~5GB disk space for embeddings

---

### Step 1: Installation

Clone the repository and set up a virtual environment:

```bash
cd multilingual-rag

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### Step 2: Configure Environment

Create your environment configuration file:

```bash
# Windows:
copy .env.example .env

# Linux/Mac:
cp .env.example .env
```

Edit the `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Get your free Groq API key at:** https://console.groq.com/

---

### Step 3: Download the Dataset

1. Go to Kaggle: https://www.kaggle.com/datasets/frankossai/natural-questions-dataset

2. Download both CSV files:
   - `Natural-Questions-Filtered.csv`
   - `Natural-Questions-Base.csv`

3. Create the data directory and place the files:

```bash
# Windows:
mkdir data\raw

# Linux/Mac:
mkdir -p data/raw
```

4. Move the downloaded CSV files to `data/raw/` folder:

```
multilingual-rag/
└── data/
    └── raw/
        ├── Natural-Questions-Filtered.csv
        └── Natural-Questions-Base.csv
```

---

### Step 4: Clean the Data

The Base dataset contains HTML tags that need to be cleaned. Run the cleaning script:

```bash
python clean_data.py
```

**Expected output:**
```
==================================================
Natural Questions Data Cleaner
==================================================

[1/3] Loading Natural-Questions-Base.csv...
      Loaded XXXXX rows

[Sample BEFORE cleaning]
   Question: ...
   Long Answer: <P> Some text with HTML tags </P>...

[2/3] Cleaning data...

[Sample AFTER cleaning]
   Question: ...
   Long Answer: Some text with HTML tags...

[3/3] Saving to Natural-Questions-Base-Cleaned.csv...

==================================================
Cleaning Complete!
==================================================
```

This creates a new file: `data/raw/Natural-Questions-Base-Cleaned.csv`

---

### Step 5: Index the Data (Generate Embeddings)

This step processes all documents and creates vector embeddings for semantic search.

**There are two indexing scripts available:**

### Comparison Table

| Feature | `index_data.py` | `index_data_small.py` |
|---------|-----------------|----------------------|
| **Dataset** | Both (Filtered + Base-Cleaned) | Only Filtered |
| **Documents** | ~393,000 | ~86,000 |
| **Chunks** | ~806,000 | ~165,000 |
| **Time** | 4-5 hours | ~1 hour |
| **Index Size** | ~5 GB | ~1 GB |
| **RAM Required** | 8+ GB | 4+ GB |
| **Index Folder** | `data/index/` | `data/index_small/` |
| **Use Case** | Production | Testing / Low RAM |

---

#### Option A: `index_data.py` (Full Dataset)

**Best for:** Production environments with sufficient RAM (8+ GB)

Uses **both datasets**:
- `Natural-Questions-Filtered.csv` (~86K documents)
- `Natural-Questions-Base-Cleaned.csv` (~307K documents)

```bash
python index_data.py
```

**Pros:**
- More comprehensive coverage
- Better answer quality (more data)

**Cons:**
- Takes 4-5 hours to index
- Requires 8+ GB RAM to load

---

#### Option B: `index_data_small.py` (Small Dataset)

**Best for:** Testing, development, or systems with limited RAM (4-8 GB)

Uses **only one dataset**:
- `Natural-Questions-Filtered.csv` (~86K documents)

```bash
python index_data_small.py
```

**After running**, update your `.env` file:
```env
INDEX_DIR=index_small
```

**Pros:**
- Fast indexing (~1 hour)
- Lower RAM usage (4 GB enough)
- Good for testing and development

**Cons:**
- Less data = potentially less accurate answers

---

**Expected output (for both scripts):**
```
==================================================
Multilingual RAG - Data Indexing
==================================================

[1/5] Loading datasets...
   Loaded XXXXX documents
   Total: XXXXX documents

[2/5] Preprocessing documents...
   Processed XXXXX documents

[3/5] Chunking documents...
   Created XXXXX chunks

[4/5] Generating embeddings (this may take a while)...
   Model: paraphrase-multilingual-MiniLM-L12-v2
   Embedding dimension: 384
   Batches: 100%|████████████████████████| XXXXX/XXXXX [X:XX:XX]
   Generated XXXXX embeddings

[5/5] Creating FAISS index...
   Saved index to data/index

==================================================
Indexing Complete!
==================================================
```

**Important Notes:**
- Progress is shown with a progress bar
- The index is saved to `data/index/` (or `data/index_small/` for Option B)
- You only need to run this once (unless you change the data)

---

### Step 6: Start the API Server

Once indexing is complete, start the API server:

```bash
python -m src.api.main
```

**Expected output:**
```
Loading pre-built index from data/index...
Index loaded successfully! Documents: XXXXX
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```

The API is now running at: **http://localhost:8000**

---

## Using the API

### Interactive Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Example API Requests

#### Ask a Question

```bash
curl -X POST "http://localhost:8000/api/v1/qa/ask-question" \
  -H "Content-Type: application/json" \
  -d '{"question": "Who played Mantis in Guardians of the Galaxy?", "top_k": 5}'
```

**Response:**
```json
{
  "answer": "Pom Klementieff played Mantis in Guardians of the Galaxy Vol. 2",
  "confidence": 0.85,
  "sources": [
    {
      "content": "...",
      "source_file": "Natural-Questions-Filtered.csv",
      "score": 0.92
    }
  ],
  "latency_ms": 1234.56
}
```

#### Health Check

```bash
curl "http://localhost:8000/api/v1/health"
```

#### Run Evaluation

```bash
curl -X POST "http://localhost:8000/api/v1/evaluate" \
  -H "Content-Type: application/json" \
  -d '{"evaluation_name": "test-eval", "sample_size": 50}'
```

---

## Evaluation

The system includes a comprehensive evaluation module to measure RAG performance.

### Running Evaluation

```bash
curl -X POST "http://localhost:8000/api/v1/evaluate" \
  -H "Content-Type: application/json" \
  -d '{"evaluation_name": "my-evaluation", "sample_size": 100}'
```

Or use the Swagger UI at: http://localhost:8000/docs

### Evaluation Response

```json
{
  "evaluation_id": 1,
  "evaluation_name": "my-evaluation",
  "test_set_size": 100,
  "metrics": {
    "precision_at_k": {
      "1": 0.33,
      "3": 0.15,
      "5": 0.11,
      "10": 0.06
    },
    "recall_at_k": {
      "1": 0.33,
      "3": 0.45,
      "5": 0.56,
      "10": 0.56
    },
    "mrr": 0.41,
    "bleu": 0.35,
    "rouge": {
      "rouge1": 0.31,
      "rouge2": 0.16,
      "rougeL": 0.24
    }
  },
  "latency_stats": {
    "avg_ms": 7480.97,
    "min_ms": 394.46,
    "max_ms": 77422.22,
    "p50_ms": 5672.99,
    "p95_ms": 29456.81
  },
  "created_at": "2025-12-02T05:18:19.077537"
}
```

### Understanding the Metrics

| Metric | Description | Good Value |
|--------|-------------|------------|
| **Precision@K** | Fraction of retrieved docs that are relevant | > 0.3 |
| **Recall@K** | Fraction of relevant docs that were retrieved | > 0.5 |
| **MRR** | Mean Reciprocal Rank - how high is the first relevant result | > 0.4 |
| **BLEU** | Text similarity between generated and expected answer | > 0.3 |
| **ROUGE-1** | Unigram overlap between generated and expected answer | > 0.3 |
| **ROUGE-L** | Longest common subsequence overlap | > 0.2 |

### How Evaluation Works

1. The system samples random questions from the indexed dataset
2. For each question, it runs the full RAG pipeline (retrieve + generate)
3. Compares retrieved documents with expected relevant documents (Precision/Recall)
4. Compares generated answer with expected answer (BLEU/ROUGE)
5. Measures latency for each query
6. Results are saved to the database for later analysis

---

## Project Structure

```
multilingual-rag/
│
├── src/                              # Source code (main package)
│   │
│   ├── config.py                     # Global settings & environment variables
│   │
│   ├── data/                         # Data processing module
│   │   ├── dataset_loader.py         # Load CSV datasets into Document objects
│   │   ├── preprocessor.py           # Clean text (remove HTML, normalize whitespace)
│   │   └── chunker.py                # Split documents into smaller chunks
│   │
│   ├── embeddings/                   # Embedding generation
│   │   └── embedder.py               # Sentence Transformers (multilingual-MiniLM)
│   │
│   ├── vectorstore/                  # Vector database
│   │   └── faiss_store.py            # FAISS index for similarity search
│   │
│   ├── retrieval/                    # Document retrieval
│   │   ├── retriever.py              # Semantic search using embeddings
│   │   └── reranker.py               # Re-rank results for better relevance
│   │
│   ├── query/                        # Query processing
│   │   ├── processor.py              # Query normalization & language detection
│   │   └── expander.py               # Query expansion (synonyms, reformulation)
│   │
│   ├── generation/                   # Answer generation
│   │   ├── llm_client.py             # Groq API client for LLM
│   │   └── prompts.py                # Prompt templates for RAG
│   │
│   ├── rag/                          # RAG pipeline
│   │   └── pipeline.py               # Orchestrates: Query → Retrieve → Generate
│   │
│   ├── cache/                        # Caching layer
│   │   └── cache_manager.py          # LRU cache for queries & embeddings
│   │
│   ├── api/                          # REST API (FastAPI)
│   │   ├── main.py                   # FastAPI app initialization
│   │   ├── routes.py                 # API endpoints (/ask-question, /evaluate, etc.)
│   │   └── schemas.py                # Request/Response Pydantic models
│   │
│   ├── database/                     # Database layer (SQLite)
│   │   ├── models.py                 # SQLAlchemy models (Query, Response, etc.)
│   │   └── session.py                # Database connection & session management
│   │
│   └── evaluation/                   # Evaluation module
│       ├── metrics.py                # Precision@K, Recall@K, BLEU, ROUGE
│       └── benchmark.py              # Run evaluation & generate reports
│
├── data/                             # Data directory
│   ├── raw/                          # Original CSV datasets
│   │   ├── Natural-Questions-Filtered.csv      # Filtered dataset (~86K docs)
│   │   ├── Natural-Questions-Base.csv          # Base dataset (raw)
│   │   └── Natural-Questions-Base-Cleaned.csv  # Base dataset (cleaned)
│   │
│   ├── index/                        # FAISS index (full dataset)
│   │   ├── index.faiss               # Vector index file
│   │   └── metadata.json             # Document metadata & mappings
│   │
│   ├── index_small/                  # FAISS index (filtered dataset only)
│   │   ├── index.faiss               # Vector index file
│   │   └── metadata.json             # Document metadata & mappings
│   │
│   └── rag.db                        # SQLite database (queries, responses, analytics)
│
├── clean_data.py                     # Script: Clean HTML from Base dataset
├── index_data.py                     # Script: Index FULL dataset (both files)
├── index_data_small.py               # Script: Index SMALL dataset (filtered only)
│
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variables template
├── .env                              # Your environment variables (not in git)
└── README.md                         # This file
```

### Module Descriptions

| Module | Description |
|--------|-------------|
| **src/data/** | Loads CSV files, cleans text, splits into chunks |
| **src/embeddings/** | Converts text to 384-dimensional vectors using Sentence Transformers |
| **src/vectorstore/** | Stores vectors in FAISS for fast similarity search |
| **src/retrieval/** | Finds most similar documents for a query |
| **src/query/** | Preprocesses and expands user queries |
| **src/generation/** | Generates answers using Groq LLM |
| **src/rag/** | Combines all components into a single pipeline |
| **src/cache/** | Caches results to avoid redundant computations |
| **src/api/** | Exposes REST API endpoints |
| **src/database/** | Stores queries, responses, and evaluation results |
| **src/evaluation/** | Measures system performance (Precision, Recall, BLEU, ROUGE) |

### Data Flow

```
User Query
    │
    ▼
┌─────────────────┐
│ Query Processor │ ──▶ Normalize, detect language
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Query Expander  │ ──▶ Add synonyms, reformulate (optional)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Embedder     │ ──▶ Convert query to 384-dim vector
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FAISS Search   │ ──▶ Find top-K similar documents
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Reranker     │ ──▶ Re-order by relevance (optional)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM (Groq)    │ ──▶ Generate answer from context
└────────┬────────┘
         │
         ▼
    Response
```

---

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Groq API key | **Required** |
| `EMBEDDING_MODEL` | Sentence Transformer model | `paraphrase-multilingual-MiniLM-L12-v2` |
| `LLM_MODEL` | Groq LLM model | `llama-3.1-70b-versatile` |
| `DEFAULT_TOP_K` | Default retrieval count | `5` |
| `CHUNK_SIZE` | Text chunk size | `512` |
| `CHUNK_OVERLAP` | Chunk overlap | `50` |
| `CACHE_TTL` | Cache time-to-live (seconds) | `3600` |
| `DATABASE_URL` | Database connection | `sqlite:///./data/rag.db` |
| `INDEX_DIR` | FAISS index folder name | `index` (use `index_small` for small dataset) |

### RAG Pipeline Configuration

```python
from src.rag import RAGPipeline, RAGConfig

config = RAGConfig(
    top_k=5,                    # Number of documents to retrieve
    min_score=0.3,              # Minimum similarity score
    use_reranking=False,        # Enable reranking
    use_query_expansion=False,  # Enable query expansion
    use_cache=True,             # Enable caching
    confidence_threshold=0.4,   # Fallback threshold
    temperature=0.7,            # LLM temperature
    max_tokens=1024,            # Max response tokens
)

pipeline = RAGPipeline(config=config)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/qa/ask-question` | Ask a question |
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/evaluate` | Run evaluation |
| GET | `/api/v1/conversations/{id}` | Get conversation |
| DELETE | `/api/v1/conversations/{id}` | Delete conversation |
| GET | `/api/v1/stats` | System statistics |

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│   Query     │───▶│   Query      │───▶│  Retriever  │
│             │    │  Processor   │    │   (FAISS)   │
└─────────────┘    └──────────────┘    └──────┬──────┘
                                              │
                                              ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│  Response   │◀───│   LLM        │◀───│  Reranker   │
│             │    │  (Groq)      │    │             │
└─────────────┘    └──────────────┘    └─────────────┘
```

### How It Works

1. **Query Processing**: User query is preprocessed and optionally expanded
2. **Retrieval**: FAISS finds the most similar document chunks using semantic search
3. **Reranking**: (Optional) Results are reranked for better relevance
4. **Generation**: Groq LLM generates an answer based on retrieved context
5. **Response**: Answer is returned with sources and confidence score

---

## Troubleshooting

### Common Issues

**1. "No pre-built index found" error**
```
WARNING: No pre-built index found. Run 'python index_data.py' first to index data.
```
**Solution:** Run `python index_data.py` before starting the API.

**2. "Dataset file not found" error**
```
ERROR: No dataset found in data/raw/
```
**Solution:** Download the CSV files from Kaggle and place them in `data/raw/`.

**3. "GROQ_API_KEY not set" error**
```
ValueError: GROQ_API_KEY environment variable is required
```
**Solution:** Create `.env` file and add your Groq API key.

**4. Slow indexing**
- Indexing takes 4-5 hours for the full dataset
- You can test with a smaller dataset first using `python index_data_small.py`
- The progress bar shows estimated time remaining

**5. MemoryError when loading index**
```
MemoryError: Unable to allocate array
```
**Solution:** The full index (~806K chunks) requires 8+ GB RAM. Use the smaller index instead:
1. Run `python index_data_small.py` to create a smaller index
2. Add `INDEX_DIR=index_small` to your `.env` file
3. Restart the API server

**6. "Index loaded but wrong size"**
- If using small index, make sure `INDEX_DIR=index_small` is in `.env`
- If using full index, make sure `INDEX_DIR=index` or remove the line from `.env`

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

```bash
# Format code
black src/

# Lint
flake8 src/
```

---

## License

MIT License

---

## Acknowledgments

- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Groq](https://groq.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Natural Questions Dataset](https://ai.google.com/research/NaturalQuestions)
