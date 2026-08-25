# CortexFlow AI / AI Career Intelligence Platform

CortexFlow AI is a production-style career intelligence and research platform built with Python, Streamlit, FastAPI, LangChain, and LangGraph. It combines a LangGraph-powered assistant, local document-based RAG, resume evaluation, job matching, market signals, and a polished dashboard for career planning.

## What this project does

This application is designed to help users:

- chat with an AI research assistant
- upload PDF, TXT, and Markdown documents for local document grounding
- search within uploaded documents using session-scoped RAG
- analyze their resume against a target role
- identify matched, missing, and weak skills
- generate career roadmaps and project recommendations
- prepare for interviews using role-specific questions and evidence-based feedback
- keep the original LangGraph architecture while extending the app into a practical career intelligence product

This is a working project, not a mocked demo app. The repository keeps the original agent runtime and adds resume/job intelligence features on top of the existing architecture.

## Tech stack

### Core app and orchestration
- Python 3.12
- Streamlit
- FastAPI
- LangChain
- LangGraph
- OpenAI integration
- Groq integration

### Retrieval and knowledge tooling
- Chroma
- pypdf
- python-dotenv
- Local session-based document indexing

### Data, validation, and testing
- Pydantic
- pytest
- SQLite-backed persistence patterns

### Deployment and infra
- Docker
- Docker Compose
- Kubernetes manifests in `k8s/`
- Prometheus
- Grafana

## Repository structure

- `streamlit_app.py` — main Streamlit app and career intelligence UI
- `run_service.py` — service entry point
- `run_client.py` — client entry point
- `service/service.py` — FastAPI backend and app service logic
- `service/test_service.py` — service validation tests
- `service/test_career_intelligence.py` — career intelligence helper tests
- `client/` — API client used by the UI
- `agent/` — LangGraph agent, RAG, guard, tools, and orchestration code
- `schema/` — shared schema models and message types
- `monitoring/` — Prometheus configuration
- `k8s/` — deployment manifests
- `docker/` — Dockerfiles
- `scripts/ingestion/` — ingestion utilities
- `docs/architecture/` — architecture notes and diagrams

## Key features

### 1. Research assistant
The app retains the LangGraph-based assistant flow and allows interactive prompt-based querying with the same underlying agent design.

### 2. Document upload and RAG
Users can upload local documents in the sidebar. Files are stored by session and processed for retrieval-augmented answers.

Supported file types:
- PDF
- TXT
- MD
- Markdown

### 3. Resume intelligence
The app parses basic resume sections such as:
- name
- summary
- education
- skills
- projects
- certifications
- achievements
- experience signals

### 4. Job matching
The app compares uploaded resume content with a job description and reports:
- match score
- matched skills
- missing skills
- weak skills
- summary of fit

### 5. Career roadmap and project planning
The dashboard surfaces actionable planning output such as:
- skill gap plans
- interview questions
- project suggestions
- career roadmap items
- evidence-based recommendation themes

### 6. Production-ready shell
The UI has been polished into a dark, premium dashboard while preserving the existing app logic and architecture instead of replacing it with a separate demo product.

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/Vijaypy18/CortexFlow-AI.git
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

### 4. Set environment variables
Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key_here
GROQ_API_KEY=your_groq_key_here
ENABLE_USER_AUTH=true
AGENT_URL=http://localhost:8000
API_BASE_URL=http://localhost:8000
```

Notes:
- do not hardcode secrets into source files
- the app loads the environment and checks for model keys before initializing clients
- if the required key is missing, the app will warn the user instead of crashing silently

## Run the app

### Start the backend service

```bash
python run_service.py
```

### Start the Streamlit app

```bash
streamlit run streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

## Run tests

```bash
pytest -q
```

This project is expected to run in the repo virtual environment and has been validated with the project test suite.

## Docker and deployment

The repository includes deployment-oriented files for:

- Dockerized app/service builds
- Compose setup
- Kubernetes manifests
- Prometheus and Grafana monitoring

Relevant files:

- `compose.yaml`
- `docker/Dockerfile.app`
- `docker/Dockerfile.service`
- `monitoring/prometheus.yml`
- `k8s/`

## Architecture notes

The project preserves the original LangGraph architecture and extends it rather than replacing it. The Streamlit UI acts as the front-end experience, while the agent runtime, local RAG, and service layers remain central to the product.

This is intentional: the app remains a single real product with a working AI workflow rather than a disconnected demo shell.

## License

See the repository license file in the root directory.
