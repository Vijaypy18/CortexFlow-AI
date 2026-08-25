# CortexFlow AI / AI Career Intelligence Platform

CortexFlow AI is a working AI research assistant and career intelligence platform built with Python, Streamlit, FastAPI, LangChain, and LangGraph. It combines research-agent orchestration, local document upload and retrieval, and a practical career dashboard for resume analysis, skill-gap tracking, and job-fit assessment.

## Overview

This project is designed to:

- let users chat with a LangGraph-powered research agent
- upload PDFs, TXT, and Markdown files for local document-based RAG
- analyze a resume against a target job description
- surface matched skills, missing skills, and skill evidence
- generate interview questions and build-plan recommendations
- keep the original agent architecture while adding a usable dashboard experience

This is not a demo-only app. It is the current project structure, kept working in the same application and extended without rebuilding it from scratch.

## Current app state

The repo currently includes:

- Streamlit UI with chat, sidebar flows, document upload, and dashboard views
- FastAPI service layer for agent invocation and persistence
- LangGraph orchestration for research and routing
- Local session-scoped document RAG for uploaded files
- Job and resume analysis workflows
- Optional user authentication flow
- Monitoring configuration for Prometheus/Grafana

## Tech stack

### Core app stack
- Python 3.12
- Streamlit
- FastAPI
- LangChain
- LangGraph
- OpenAI SDK / LangChain OpenAI
- Groq via LangChain Groq

### Retrieval and document processing
- ChromaDB
- SQLite
- pypdf
- python-dotenv

### Infrastructure and deployment
- Docker
- Docker Compose
- Kubernetes manifests in `k8s/`
- Prometheus
- Grafana

### Data and validation
- Pydantic
- pytest

## Project structure

- `streamlit_app.py` - main Streamlit interface and app dashboard
- `run_service.py` - backend service entry point
- `service/service.py` - FastAPI backend service
- `client/` - wrapper client used by the UI
- `agent/research_assistant.py` - LangGraph agent orchestration
- `agent/local_rag.py` - local document indexing and retrieval
- `agent/graph_rag.py` - graph-aware retrieval logic
- `agent/knowledge_graph.py` - knowledge graph reasoning components
- `agent/tools.py` - research and helper tools
- `agent/llama_guard.py` - guard model logic
- `schema/` - shared schemas and validations
- `monitoring/` - Prometheus config
- `k8s/` - deployment manifests
- `scripts/ingestion/` - document ingestion scripts
- `docs/architecture/` - architecture docs and flow diagrams

## Features in the app

### Research assistant chat
The application exposes a chat experience that keeps the original LangGraph agent architecture intact. Users can ask general questions, retrieval questions, and follow the existing assistant flow.

### Document upload and document-based RAG
Users can upload PDF, TXT, and Markdown files from the sidebar. Files are indexed per session and used for document-grounded retrieval.

Examples:

- summarize this document
- what does the uploaded PDF say about X?
- compare these documents
- find the section about Y

If the uploaded documents do not contain evidence, the app tells the user and continues in normal agent mode.

### Resume intelligence
The app supports:

- resume upload
- skill extraction
- project and experience detection
- education and qualification parsing

### Job match and skill gap analysis
The app can evaluate a target job description against a resume and estimate:

- role fit score
- matched skills
- missing skills
- weak skills
- build-plan suggestions

### Interview and build planning
The app includes:

- interview questions by difficulty
- skill-gap guided study recommendations
- practical next-step project suggestions

## How to run

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd CortexFlow-AI-1
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add environment variables

Create a `.env` file in the project root with values such as:

```env
OPENAI_API_KEY=your_openai_key_here
GROQ_API_KEY=your_groq_key_here
ENABLE_USER_AUTH=true
AGENT_URL=http://localhost:8000
API_BASE_URL=http://localhost:8000
```

The app explicitly checks for these keys at runtime before creating model clients. Do not hardcode secrets into source files.

### 5. Start the backend service

```bash
python run_service.py
```

### 6. Start the Streamlit app

```bash
streamlit run streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

## Running tests

Use the repo test suite:

```bash
pytest -q
```

Verified project status at the time of writing:

- 14 tests passed

## Docker and deployment notes

The repository contains support files for:

- Dockerized app and service builds
- Docker Compose orchestration
- Kubernetes deployment manifests
- monitoring via Prometheus and Grafana

Relevant files:

- `compose.yaml`
- `docker/Dockerfile.app`
- `docker/Dockerfile.service`
- `monitoring/prometheus.yml`
- `k8s/`

## Notes on the architecture

The project preserves the original LangGraph architecture and extends it rather than replacing it. The main UI has been adapted to include document upload, career intelligence, and resume/job analysis while keeping the underlying agent flow intact.

This means:

- the agent model and routing remain central
- document retrieval stays integrated with the same app workflow
- the frontend remains a single streamlined application rather than a separate demo app

## License

See the repository license file included in the project root.
