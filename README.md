# AI Recruitment API (Persistent Edition)

A high-performance FastAPI backend for AI-powered recruitment, featuring candidate intelligence analysis and persistent fraud/duplicate detection using **FAISS**.

---

## 🚀 Key Features

- **Candidate Intelligence**: Extract skills, strengths, and gaps from resumes with LLM-powered insights and semantic matching scores.
- **Persistent Vector DB (FAISS)**: 
  - **Auto-Registration**: Every resume analyzed is automatically indexed into a local vector database.
  - **Historical Comparison**: Compares new resumes against *all* previously analyzed candidates, not just current session profiles.
  - **GPU Acceleration**: Built-in support for CUDA-accelerated vector search for lightning-fast lookups.
- **Fraud Detection**: Identify suspicious patterns, AI-generated boilerplate, and contradictory histories.
- **Local LLM Support**: Optimized for **Llama 3** via Ollama for privacy-focused, offline-first inference.
- **Config-Driven Architecture**: Easily adjust thresholds (e.g., `duplicate_threshold`) per request.

---

## 🏗️ Architecture & Data Flow

The project utilizes a tiered architecture to separate concerns between raw inference, business logic, and persistence.

### Data Flow Diagram

```mermaid
graph TD
    A[Client Request] --> B[API Router]
    B --> C[Candidate/Fraud Service]
    
    subgraph AI Infrastructure
    D[Ollama - Llama 3]
    E[Sentence Transformers]
    F[FAISS Vector DB]
    end
    
    C --> E[Compute Embeddings]
    E --> F[Search Persistent Index]
    F --> G[Historical Duplicates Found?]
    
    C --> D[Qualitative Analysis]
    
    G --> H[Final Reasoning & Scores]
    H --> I[Auto-Register New Profile]
    I --> F
    H --> J[API Response]
```

### Core Components
- **FAISS Vector DB**: Manages high-dimensional embeddings and the local index file.
- **Ollama (Llama 3)**: Provides reasoning, summarization, and detailed qualitative feedback.
- **Sentence-Transformers**: Converts text into 384-dimensional vectors using the `all-MiniLM-L6-v2` model.

---

## ⚙️ Setup & Running

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) (Make sure the service is running).
- Pull the Llama 3 model:
  ```bash
  ollama pull llama3
  ```

### 2. Installation
```bash
# Clone the repository and enter the directory
cd ai_recruitment_api

# Create and activate virtual environment
python -m venv venv
# Windows: venv\Scripts\activate | Unix: source venv/bin/activate

# Install dependencies (including FAISS & Numpy)
pip install -r requirements.txt
```

### 3. Running the Server
```bash
# Start the FastAPI server with auto-reload
uvicorn app.main:app --reload
```
- **API URL**: `http://localhost:8000`
- **Documentation**: `http://localhost:8000/docs`

---

## 📂 Data Storage
The system persists candidate profiles locally in the `storage/` directory:
- `candidate_index.faiss`: Binary vector index for rapid similarity searches.
- `candidate_metadata.json`: Original resume snippets and metadata mapping.

*Note: Delete this directory if you wish to reset the system's "memory".*

---

## 📋 API Usage

### Fraud & Duplicate Detection
`POST /api/fraud-detection`

The system will now return an `is_duplicate` flag and a `duplicate_score` based on both your provided list and the system's historical memory.

**Sample Request (Multi-part Form):**
- `resume_text`: "Aditya Walture resume..."
- `config`: `{"duplicate_threshold": 0.98}`

**Sample Response:**
```json
{
  "suspicion_score": 0.1,
  "duplicate_score": 1.0,
  "is_duplicate": true,
  "duplicate_threshold": 0.98,
  "indicators": ["Duplicate Profile Detected"],
  "reasoning": "This candidate is a near-exact match for a previously registered profile."
}
```

---

## 🧩 Future Extensions
- **Pinecone/Milvus Integration**: Upgrade the local FAISS DB to a cloud vector provider.
- **Audio Intelligence**: Analyze interview recordings for sentiment and clarity.
- **RAG-based Ranking**: Rank candidates against complex, multi-layered JDs using RAG.
