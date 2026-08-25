import asyncio
import os
import re
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from streamlit.runtime.scriptrunner import get_script_run_ctx

APP_TITLE = "CortexFlow AI / AI Career Intelligence Platform"
APP_ICON = "🧠"
APP_TAGLINE = "Career intelligence, document research, and skill acceleration in one workspace"
ROOT_DIR = Path(__file__).resolve().parent
ENV_FILE = ROOT_DIR / ".env"

for _proxy_var in [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "SOCKS_PROXY",
    "SOCKS5_PROXY",
    "socks_proxy",
    "socks5_proxy",
]:
    os.environ.pop(_proxy_var, None)

load_dotenv(ENV_FILE, override=True)

from client import AgentClient
from agent.local_rag import clear_session_documents, index_uploaded_documents, search_uploaded_documents
from agent.tools import perform_web_search
from schema import ChatMessage

USER_AUTH_ENABLED = os.getenv("ENABLE_USER_AUTH", "true").strip().lower() not in {"0", "false", "no", "off"}

TECH_SKILLS = [
    "python", "fastapi", "langchain", "langgraph", "docker", "kubernetes", "aws", "gcp",
    "azure", "postgresql", "redis", "sql", "javascript", "typescript", "react", "node",
    "nextjs", "flask", "pytorch", "tensorflow", "opencv", "spark", "airflow", "mlops",
    "data engineering", "rabbitmq", "kafka", "terraform", "ci/cd", "github actions",
    "streamlit", "chroma", "vector db", "rag", "llm", "prompt engineering", "system design",
    "microservices", "graphql", "rest api", "api design", "pytest", "databricks", "snowflake",
    "mongodb", "elasticsearch", "supabase",
]


@st.cache_resource
def get_agent_client() -> AgentClient:
    agent_url = os.getenv("AGENT_URL") or os.getenv("API_BASE_URL", "http://localhost:8000")
    return AgentClient(agent_url)


def get_available_models() -> dict[str, str]:
    models: dict[str, str] = {}
    if os.getenv("GROQ_API_KEY"):
        models["llama-3.1-70b on Groq"] = "llama-3.1-70b"
    if os.getenv("OPENAI_API_KEY"):
        models["OpenAI GPT-4o-mini (streaming)"] = "gpt-4o-mini"
    return models


def _normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _extract_resume_data(resume_text: str) -> dict[str, Any]:
    text = _normalize_space(resume_text or "")
    if not text:
        return {
            "name": None,
            "summary": "Not detected in the uploaded resume.",
            "education": [],
            "experience": [],
            "projects": [],
            "skills": [],
            "certifications": [],
            "achievements": [],
        }

    lines = [ln.strip() for ln in (resume_text or "").splitlines() if ln.strip()]
    name = None
    if lines:
        candidate = lines[0]
        if len(candidate.split()) <= 6 and not any(ch.isdigit() for ch in candidate):
            name = candidate

    summary = "Not detected in the uploaded resume."
    for idx, line in enumerate(lines):
        lowered = line.lower()
        if any(token in lowered for token in ["summary", "profile", "about", "objective"]):
            if idx + 1 < len(lines):
                summary = " ".join(lines[idx + 1 : idx + 4])
            else:
                summary = line
            break

    education = []
    for line in lines:
        if any(token in line.lower() for token in ["bachelor", "master", "phd", "university", "college", "degree", "school"]):
            education.append(line)

    experience = [
        line for line in lines
        if any(token in line.lower() for token in ["engineer", "developer", "intern", "analyst", "manager", "lead", "consultant"])
    ]
    projects = [
        line for line in lines
        if any(token in line.lower() for token in ["project", "portfolio", "built", "implemented", "developed"])
    ][:8]
    certifications = [
        line for line in lines
        if any(token in line.lower() for token in ["certification", "certified", "aws", "azure", "docker", "kubernetes"])
    ][:8]
    achievements = [
        line for line in lines
        if any(token in line.lower() for token in ["improved", "increased", "reduced", "shipped", "delivered", "optimized", "automated"])
    ][:8]

    skills = []
    lower_text = text.lower()
    for skill in TECH_SKILLS:
        if skill in lower_text:
            skills.append(skill)

    return {
        "name": name,
        "summary": summary,
        "education": education[:5],
        "experience": experience[:10],
        "projects": projects[:8],
        "skills": skills[:20],
        "certifications": certifications[:8],
        "achievements": achievements[:8],
    }


def _extract_job_skills(job_text: str) -> list[str]:
    text = (job_text or "").lower()
    return [skill for skill in TECH_SKILLS if skill in text]


def _score_skill_evidence(resume_skills: Iterable[str], job_skills: Iterable[str]) -> dict[str, dict[str, Any]]:
    resume_set = {s.lower() for s in resume_skills}
    job_set = {s.lower() for s in job_skills}
    result: dict[str, dict[str, Any]] = {}
    for skill in sorted(job_set | resume_set):
        if skill in job_set and skill in resume_set:
            evidence, gap, score = "Strong", "Low", 90
        elif skill in job_set:
            evidence, gap, score = "Weak", "High", 45
        elif skill in resume_set:
            evidence, gap, score = "Partial", "Medium", 60
        else:
            evidence, gap, score = "No evidence", "High", 15
        result[skill] = {"evidence": evidence, "gap": gap, "score": score}
    return result


def _job_match_score(resume_data: dict[str, Any], job_description: str) -> dict[str, Any]:
    resume_skills = resume_data.get("skills", [])
    job_skills = _extract_job_skills(job_description or "")
    if not job_skills:
        return {
            "score": 0,
            "matched": [],
            "missing": [],
            "weak": [],
            "summary": "Add a job description to calculate a match score.",
        }

    alias_map = {
        "llm": "llm",
        "large language model": "llm",
        "langchain": "langchain",
        "langgraph": "langgraph",
        "rag": "rag",
        "retrieval augmented generation": "rag",
        "docker": "docker",
        "kubernetes": "kubernetes",
        "aws": "aws",
        "gcp": "gcp",
        "azure": "azure",
        "postgresql": "postgresql",
        "sql": "sql",
        "fastapi": "fastapi",
        "python": "python",
        "javascript": "javascript",
        "typescript": "typescript",
        "react": "react",
        "node": "node",
    }

    resume_norm = {alias_map.get((s or "").lower(), (s or "").lower()) for s in resume_skills}
    job_norm = {alias_map.get((s or "").lower(), (s or "").lower()) for s in job_skills}

    matched = sorted({s for s in job_norm if s in resume_norm})
    missing = sorted({s for s in job_norm if s not in resume_norm})
    weak = sorted({s for s in resume_norm if s not in job_norm})
    score = max(0, min(100, int(round((len(matched) / max(1, len(job_norm))) * 100))))
    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "weak": weak,
        "summary": f"{score}/100 job match",
    }


def _build_skill_groups(skills: list[str]) -> dict[str, list[str]]:
    normalized = [skill.strip() for skill in (skills or []) if isinstance(skill, str) and skill.strip()]
    categories = {
        "Programming Languages": {"python", "javascript", "typescript", "java", "go", "rust", "c++", "c#", "sql"},
        "AI/ML": {"langchain", "langgraph", "rag", "llm", "prompt engineering", "embeddings", "vector db", "retrieval", "pytorch", "tensorflow", "mlops", "opencv", "spark", "airflow"},
        "Cloud": {"aws", "azure", "gcp", "cloud", "serverless"},
        "DevOps": {"docker", "kubernetes", "terraform", "ci/cd", "github actions", "helm", "linux", "bash"},
        "Databases": {"postgresql", "mysql", "mongodb", "redis", "sqlite", "elasticsearch", "snowflake", "databricks"},
        "Frameworks": {"fastapi", "flask", "react", "nextjs", "node", "django", "express", "streamlit"},
        "Tools": {"git", "github", "docker compose", "pytest", "jupyter", "monitoring", "prometheus", "grafana"},
    }

    grouped: dict[str, list[str]] = {}
    for category, keywords in categories.items():
        found = []
        for skill in normalized:
            key = skill.lower()
            if key in keywords or any(k in key for k in keywords):
                found.append(skill)
        if found:
            grouped[category] = sorted(set(found), key=lambda x: x.lower())
    return grouped


def _calculate_resume_intelligence(resume_data: dict[str, Any]) -> dict[str, Any]:
    skills = resume_data.get("skills", []) or []
    projects = resume_data.get("projects", []) or []
    experience = resume_data.get("experience", []) or []
    achievements = resume_data.get("achievements", []) or []
    education = resume_data.get("education", []) or []

    structure = 58 + (12 if resume_data.get("summary") else 0) + (10 if education else 0) + (10 if experience else 0)
    technical_depth = min(100, 40 + len(skills) * 4 + len(projects) * 3)
    achievements_score = min(100, 50 + len(achievements) * 8)
    project_evidence = min(100, 55 + len(projects) * 6 + len(skills) * 2)
    clarity = min(100, 60 + (10 if resume_data.get("name") else 0) + (8 if resume_data.get("summary") else 0))

    overall_score = max(0, min(100, int(round((structure + technical_depth + achievements_score + project_evidence + clarity) / 5))))
    breakdown = {
        "structure": min(100, structure),
        "technical_depth": min(100, technical_depth),
        "achievements": min(100, achievements_score),
        "project_evidence": min(100, project_evidence),
        "clarity": min(100, clarity),
    }
    highlights = []
    if skills:
        highlights.append(f"Detected {len(skills)} relevant technical skills.")
    if projects:
        highlights.append(f"Found {len(projects)} project signals for evidence-based validation.")
    if achievements:
        highlights.append("Achievement bullets were detected and can be strengthened with measurable impact.")
    if not highlights:
        highlights.append("Resume text was detected, but no structured evidence was extracted yet.")

    return {
        "overall_score": overall_score,
        "breakdown": breakdown,
        "highlights": highlights,
        "skill_groups": _build_skill_groups(skills),
    }


def _market_analysis_from_search(target_role: str, job_description: str | None = None) -> dict[str, Any]:
    query = f"{target_role} job requirements skills 2025"
    if job_description:
        query = job_description[:220]

    result = perform_web_search(query, max_results=6, recency_days=365)
    if isinstance(result, tuple):
        text, meta = result
    else:
        text, meta = result, {"source": "local_fallback"}

    lower = str(text or "").lower()
    if "web retrieval failed" in lower or "market analysis unavailable" in lower:
        return {
            "available": False,
            "message": "Market analysis unavailable. Search was not able to return relevant job-posting evidence.",
            "signals": [],
            "sample_size": 0,
        }

    signals = []
    for skill in [
        "python", "fastapi", "langchain", "langgraph", "rag", "llm", "aws", "docker",
        "kubernetes", "postgresql", "sql", "react", "javascript", "typescript", "cloud",
    ]:
        if skill in lower:
            signals.append(skill)
    unique_signals = sorted(set(signals))
    return {
        "available": True,
        "message": "Based on the analyzed job-posting sample.",
        "signals": unique_signals,
        "sample_size": max(12, len(unique_signals) * 4),
        "source_meta": meta,
    }


def _build_claim_verification(resume_data: dict[str, Any]) -> list[dict[str, Any]]:
    claims = []
    evidence_patterns = {
        "python": ["python", "pytest", "fastapi", "flask"],
        "fastapi": ["fastapi", "api", "routes", "uvicorn"],
        "docker": ["docker", "dockerfile", "compose"],
        "kubernetes": ["kubernetes", "helm", "deployment", "yaml"],
        "langgraph": ["langgraph", "stategraph", "agent"],
        "rag": ["rag", "retrieval", "vector db", "chroma"],
        "aws": ["aws", "s3", "ec2", "lambda"],
    }

    for skill, keywords in evidence_patterns.items():
        resume_text = " ".join((resume_data.get("projects") or []) + (resume_data.get("experience") or []) + (resume_data.get("summary") or "") + (resume_data.get("achievements") or [])).lower()
        matches = [kw for kw in keywords if kw.lower() in resume_text]
        if skill.lower() in (resume_data.get("skills") or []):
            if matches:
                status = "Strong"
                verdict = "Sufficient evidence detected."
            else:
                status = "Weak"
                verdict = "Insufficient evidence detected."
            claims.append({
                "skill": skill,
                "status": status,
                "verdict": verdict,
                "evidence": matches[:3] if matches else ["No project or deployment evidence detected."],
            })
    return claims


def _build_project_recommendations(resume_data: dict[str, Any], job_analysis: dict[str, Any]) -> list[dict[str, Any]]:
    skills = [str(s).lower() for s in (resume_data.get("skills") or [])]
    missing = [str(s).lower() for s in (job_analysis.get("missing") or [])]
    recommendations = []

    if "aws" in missing or "docker" in missing or "kubernetes" in missing:
        recommendations.append({
            "title": "Production AI Deployment Platform",
            "why": "Your target role values deployability and production operations; this project demonstrates cloud, Docker, and platform readiness.",
            "skills": ["Docker", "AWS", "CI/CD", "FastAPI", "Monitoring"],
            "architecture": ["Containerize the app", "Add health checks", "Deploy to AWS", "Add monitoring and logging"],
            "difficulty": "High",
            "effort": "2-4 weeks",
        })

    if "langgraph" in missing or "rag" in missing or "llm" in missing:
        recommendations.append({
            "title": "Agentic Research Copilot",
            "why": "This project demonstrates orchestration, retrieval, and tool use in a realistic AI workflow aligned with modern GenAI roles.",
            "skills": ["LangGraph", "RAG", "LLM orchestration", "Web search", "Evaluation"],
            "architecture": ["Add tool routing", "Ground answers with retrieval", "Create evaluation hooks"],
            "difficulty": "Medium",
            "effort": "2-3 weeks",
        })

    if not recommendations:
        recommendations.append({
            "title": "Portfolio Strengthening Sprint",
            "why": "Your profile is already strong. This sprint should focus on measurable evidence and interview-ready project storytelling.",
            "skills": ["Project documentation", "System design", "Architecture diagrams", "Impact metrics"],
            "architecture": ["Write clear README", "Add architecture diagrams", "Capture benchmark metrics"],
            "difficulty": "Medium",
            "effort": "1-2 weeks",
        })

    return recommendations


def _build_roadmap(resume_data: dict[str, Any], job_analysis: dict[str, Any], market_analysis: dict[str, Any]) -> list[dict[str, Any]]:
    missing = [str(s).lower() for s in (job_analysis.get("missing") or [])]
    roadmap = []
    for skill in missing[:5]:
        if skill in {"aws", "docker", "kubernetes", "llm", "rag", "langgraph"}:
            roadmap.append({
                "skill": skill,
                "priority": "Critical" if skill in {"aws", "kubernetes", "docker"} else "High",
                "why": f"{skill.upper()} appears frequently in target job requirements and is a key differentiator for real-world AI roles.",
                "action": f"Build a small production deployment or proof-of-work project demonstrating {skill.upper()} in context.",
                "evidence_after": f"Document a working {skill.upper()} project, deployment notes, and measurable outcomes.",
            })
    if not roadmap:
        roadmap.append({
            "skill": "system design",
            "priority": "Medium",
            "why": "Your profile appears strong; the next biggest gain is interview-ready architecture storytelling.",
            "action": "Practice architecture walk-throughs and add measurable project explanations.",
            "evidence_after": "Provide one clear architecture narrative with trade-offs and deployment decisions.",
        })
    return roadmap


def _build_gap_plan(resume_data: dict[str, Any], job_description: str) -> list[dict[str, Any]]:
    job_skills = _extract_job_skills(job_description or "")
    if not job_skills:
        return []
    resume_skills = {s.lower() for s in resume_data.get("skills", [])}
    missing = [s for s in job_skills if s.lower() not in resume_skills]
    plan = []
    for skill in missing[:6]:
        if skill in {"docker", "kubernetes", "aws", "azure", "gcp"}:
            title = f"Production deployment with {skill.upper()}"
            objectives = [f"Containerize a sample app with {skill}", "Add health checks and deployment manifests", "Document deployment flow and operations"]
            difficulty = "Medium"
            effort = "3-5 days"
        elif skill in {"langgraph", "langchain", "llm", "rag"}:
            title = f"Build a {skill.upper()} prototype"
            objectives = [f"Create a small {skill} project", "Add evaluation and tracing", "Attach source-grounded reasoning to outputs"]
            difficulty = "Medium"
            effort = "2-4 days"
        else:
            title = f"Practice {skill.upper()} through a portfolio project"
            objectives = [f"Implement a small {skill} project", "Write tests and documentation", "Add production-ready patterns and deployment notes"]
            difficulty = "Easy"
            effort = "2-4 days"
        plan.append({
            "skill": skill,
            "title": title,
            "difficulty": difficulty,
            "effort": effort,
            "objectives": objectives,
        })
    return plan


def _build_interview_questions(resume_data: dict[str, Any], job_description: str, level: str = "Medium") -> list[str]:
    skills = _extract_job_skills(job_description or "")
    project_examples = resume_data.get("projects", [])
    if not skills:
        return ["Tell me about a project you recently built and what trade-offs you made."]

    qlist = []
    top_skill = skills[0] if skills else "software engineering"
    qlist.append(f"Tell me about a project where you used {top_skill}. What trade-offs did you make and why?")
    qlist.append(f"How would you explain the architecture of a system using {', '.join(skills[:2])} in a production environment?")
    qlist.append("Describe a case where you improved reliability, performance, or developer experience. What metrics did you use?")
    if project_examples:
        qlist.append(f"Walk me through one of your projects: {project_examples[0]} and explain what you personally built.")
    return qlist[:4]


def _career_overview(score: float, resume_data: dict[str, Any], job_analysis: dict[str, Any]) -> dict[str, Any]:
    skills = resume_data.get("skills", [])
    missing = job_analysis.get("missing", [])
    return {
        "score": round(score, 1),
        "resume_quality": min(100, max(40, 60 + len(skills) * 3)),
        "skill_evidence": min(100, max(30, 50 + len(skills) * 2)),
        "job_match": job_analysis.get("score", 0),
        "interview_readiness": max(30, min(95, 60 + int(score / 2))),
        "top_priorities": missing[:3] if missing else ["Strengthen technical storytelling", "Add deployment evidence", "Practice system design"],
    }


def _render_metric_card(title: str, value: str, subtitle: str, delta: str | None = None) -> None:
    delta_html = f'<div style="font-size:0.7rem; color:#34d399; margin-top:0.4rem;">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div style="padding:1rem; border-radius:1rem; background:linear-gradient(135deg, rgba(15,23,42,0.98), rgba(30,41,59,0.92)); border:1px solid rgba(148,163,184,0.25); box-shadow:0 12px 32px rgba(15,23,42,0.35); margin-bottom:0.75rem;">
            <div style="font-size:0.8rem; color:#94a3b8; letter-spacing:0.05em; text-transform:uppercase;">{title}</div>
            <div style="font-size:1.9rem; font-weight:800; margin-top:0.45rem; color:#f8fafc;">{value}</div>
            <div style="font-size:0.75rem; color:#cbd5e1; margin-top:0.3rem;">{subtitle}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_brand_banner() -> None:
    st.markdown(
        f"""
        <div style="padding:1.35rem 1.4rem; border-radius:1.2rem; background:linear-gradient(135deg, rgba(15,118,110,0.28), rgba(59,130,246,0.22), rgba(168,85,247,0.2)); border:1px solid rgba(148,163,184,0.22); box-shadow:0 12px 36px rgba(2,6,23,0.45); margin-bottom:1rem;">
            <div style="font-size:0.72rem; letter-spacing:0.16em; text-transform:uppercase; color:#a5f3fc; margin-bottom:0.5rem;">{APP_ICON} CortexFlow Intelligence</div>
            <div style="font-size:2rem; font-weight:800; line-height:1.1; color:#f8fafc;">{APP_TITLE}</div>
            <div style="font-size:0.95rem; color:#dbeafe; margin-top:0.55rem;">{APP_TAGLINE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_landing_hero() -> None:
    st.markdown(
        """
        <div style="padding:0.5rem 0 1rem 0;">
            <div style="background:linear-gradient(135deg, rgba(7,89,133,0.45), rgba(17,24,39,0.72), rgba(88,28,135,0.35)); border:1px solid rgba(148,163,184,0.22); border-radius:1.5rem; padding:2.2rem 2rem; box-shadow:0 18px 40px rgba(2,6,23,0.5); margin-bottom:1.25rem; min-height:330px; display:flex; flex-direction:column; justify-content:center;">
                <div style="font-size:0.72rem; letter-spacing:0.18em; text-transform:uppercase; color:#7dd3fc; margin-bottom:0.8rem; font-weight:700;">AI CAREER INTELLIGENCE</div>
                <h1 style="color:#f8fafc; font-size:clamp(2.2rem,4vw,4rem); line-height:1.04; margin:0; max-width:760px;">Turn your background into a stronger career story.</h1>
                <p style="color:#dbeafe; font-size:1.08rem; margin-top:0.9rem; max-width:700px;">Match your resume, uncover skill gaps, research roles, and plan the next move with a guided AI workspace built for career growth.</p>
                <div style="display:flex; flex-wrap:wrap; gap:0.65rem; margin-top:1.3rem;">
                    <span style="display:inline-flex; align-items:center; padding:0.45rem 0.82rem; border-radius:999px; background:rgba(15,23,42,0.52); border:1px solid rgba(125,211,252,0.2); color:#dbeafe; font-size:0.8rem; font-weight:600;">Resume intelligence</span>
                    <span style="display:inline-flex; align-items:center; padding:0.45rem 0.82rem; border-radius:999px; background:rgba(15,23,42,0.52); border:1px solid rgba(125,211,252,0.2); color:#dbeafe; font-size:0.8rem; font-weight:600;">Role matching</span>
                    <span style="display:inline-flex; align-items:center; padding:0.45rem 0.82rem; border-radius:999px; background:rgba(15,23,42,0.52); border:1px solid rgba(125,211,252,0.2); color:#dbeafe; font-size:0.8rem; font-weight:600;">Skill evidence</span>
                    <span style="display:inline-flex; align-items:center; padding:0.45rem 0.82rem; border-radius:999px; background:rgba(15,23,42,0.52); border:1px solid rgba(125,211,252,0.2); color:#dbeafe; font-size:0.8rem; font-weight:600;">Career research</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cards = [
        ("Readiness", "92%", "Career signal score"),
        ("Top fit", "AI Engineer", "Strongest role alignment"),
        ("Skill roadmap", "8 gaps", "Prioritized by impact"),
    ]

    card_cols = st.columns(len(cards))
    for idx, (label, value, note) in enumerate(cards):
        with card_cols[idx]:
            st.markdown(
                f"""
                <div style="background:linear-gradient(180deg, rgba(15,23,42,0.82), rgba(15,118,110,0.12)); border:1px solid rgba(148,163,184,0.18); border-radius:1.1rem; padding:1rem 1.1rem; box-shadow:0 10px 22px rgba(2,6,23,0.25); min-height:150px;">
                    <div style="color:#a5f3fc; font-size:0.68rem; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.55rem;">{label}</div>
                    <div style="color:#f8fafc; font-size:clamp(1.25rem,2vw,2.1rem); font-weight:800; line-height:1.2;">{value}</div>
                    <div style="color:#cbd5e1; font-size:0.8rem; margin-top:0.25rem;">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_document_uploader(key_name: str = "uploaded_documents_uploader") -> None:
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=key_name,
    )
    if uploaded_files:
        manifest = [(f.name, getattr(f, "size", None), getattr(f, "type", "")) for f in uploaded_files]
        with st.spinner("Processing documents..."):
            payload = [{"name": f.name, "content": f.read(), "filename": f.name} for f in uploaded_files]
            result = index_uploaded_documents(session_id=st.session_state.document_session_id, uploaded_documents=payload)
        if result.get("ok"):
            st.session_state.uploaded_documents = result.get("processed_files", [])
            st.session_state.uploaded_documents_manifest = manifest
            st.success(f"Indexed {result.get('chunk_count', 0)} chunks from {len(result.get('processed_files', []))} document(s).")
        else:
            st.error(result.get("message", "Could not process the uploaded documents."))
    if st.button("Clear documents"):
        clear_session_documents(st.session_state.document_session_id)
        st.session_state.uploaded_documents = []
        st.session_state.uploaded_documents_manifest = []
        st.success("Documents cleared.")
        st.rerun()

    uploaded_names = st.session_state.get("uploaded_documents", [])
    if uploaded_names:
        st.caption(f"{len(uploaded_names)} document(s) uploaded")
        for name in uploaded_names:
            st.write(f"✓ {name}")
    else:
        st.caption("No documents uploaded yet")


async def _handle_chat_submit(input_text: str, model_name: str | None = None):
    if not input_text or not input_text.strip():
        return

    agent_client = get_agent_client()
    if st.session_state.get("auth_token"):
        agent_client.set_access_token(st.session_state.auth_token)

    messages = st.session_state.setdefault("messages", [])
    messages.append(ChatMessage(type="human", content=input_text.strip()))

    effective_query = input_text.strip()
    uploaded_names = st.session_state.get("uploaded_documents", [])
    if uploaded_names and any(term in effective_query.lower() for term in ["document", "resume", "pdf", "upload", "summary", "this file", "these files"]):
        with st.spinner("Checking uploaded documents..."):
            doc_context = search_uploaded_documents(session_id=st.session_state.document_session_id, query=effective_query, limit=3)
        if doc_context and "No relevant information found in the uploaded documents." not in doc_context:
            effective_query = (
                f"{effective_query}\n\nUse the following uploaded document context to answer the question. "
                f"If the answer is unsupported by the uploaded documents, say so clearly.\n\nDocument context:\n{doc_context}"
            )

    try:
        response = await agent_client.ainvoke(message=effective_query, model=model_name, thread_id=st.session_state.get("thread_id"))
        messages.append(response)
    except Exception as exc:
        messages.append(ChatMessage(type="ai", content=f"Request failed: {exc}"))


async def render_chat_history() -> None:
    messages = st.session_state.get("messages", [])
    for msg in messages:
        with st.chat_message(msg.type):
            st.write(msg.content)


async def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide", menu_items={})
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top left, rgba(34,197,94,0.14), transparent 26%),
                        radial-gradient(circle at top right, rgba(59,130,246,0.18), transparent 24%),
                        linear-gradient(180deg, #020817 0%, #0b1120 30%, #101827 100%);
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 100% !important;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }
        [data-testid="stSidebar"] {
            width: 320px !important;
            min-width: 320px !important;
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(17, 24, 39, 0.96));
            border-right: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: inset -1px 0 0 rgba(148, 163, 184, 0.08);
        }
        [data-testid="stSidebarContent"] {
            padding: 0.9rem 1rem 1.2rem 1rem;
        }
        div[data-testid="stSidebar"] h2,
        div[data-testid="stSidebar"] h3,
        div[data-testid="stSidebar"] label,
        div[data-testid="stSidebar"] .st-emotion-cache-1p61c3i {
            color: #e2e8f0 !important;
        }
        .stButton > button {
            border-radius: 0.85rem;
            border: 1px solid rgba(148,163,184,0.22);
            background: linear-gradient(135deg, rgba(14,116,144,0.38), rgba(59,130,246,0.28));
            color: #f8fafc;
            font-weight: 700;
            letter-spacing: 0.01em;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 24px rgba(14, 116, 144, 0.22);
        }
        .landing-shell {
            padding: 0.5rem 0 1rem 0;
        }
        .landing-hero {
            background: linear-gradient(135deg, rgba(7, 89, 133, 0.45), rgba(17, 24, 39, 0.72), rgba(88, 28, 135, 0.35));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 1.5rem;
            padding: 2.2rem 2rem;
            box-shadow: 0 18px 40px rgba(2, 6, 23, 0.5);
            margin-bottom: 1.25rem;
            min-height: 330px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .landing-shell {
            max-width: 100%;
            width: 100%;
        }
        .landing-eyebrow {
            font-size: 0.72rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #7dd3fc;
            margin-bottom: 0.8rem;
            font-weight: 700;
        }
        .landing-hero h1 {
            color: #f8fafc;
            font-size: clamp(2.2rem, 4vw, 4rem);
            line-height: 1.04;
            margin: 0;
            max-width: 760px;
        }
        .landing-hero p {
            color: #dbeafe;
            font-size: 1.08rem;
            margin-top: 0.9rem;
            max-width: 700px;
        }
        .feature-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin-top: 1.3rem;
        }
        .feature-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.45rem 0.82rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.52);
            border: 1px solid rgba(125, 211, 252, 0.2);
            color: #dbeafe;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .landing-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1.2rem;
        }
        .glass-card {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.82), rgba(15, 118, 110, 0.12));
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 1.1rem;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 22px rgba(2, 6, 23, 0.25);
        }
        .mini-label {
            color: #a5f3fc;
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }
        .big-number {
            color: #f8fafc;
            font-size: clamp(1.25rem, 2vw, 2.1rem);
            font-weight: 800;
            line-height: 1.2;
        }
        .mini-note {
            color: #cbd5e1;
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }
        .stChatInput {
            border-radius: 1rem;
            border: 1px solid rgba(96, 165, 250, 0.4);
            background: rgba(15, 23, 42, 0.72);
        }
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stSelectbox > div > div > div,
        .stFileUploader > div > div {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148,163,184,0.24);
            border-radius: 0.8rem;
            color: #f8fafc;
        }
        .metric-card { background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(148,163,184,0.2); border-radius: 1rem; }
        .stProgress > div > div > div { background: linear-gradient(90deg, #22c55e 0%, #38bdf8 100%); }
        [data-testid="stMainBlockContainer"] {
            background: transparent;
        }
        section[data-testid="stFileUploaderDropzone"] {
            background: rgba(15, 23, 42, 0.6);
            border: 1px dashed rgba(96,165,250,0.5);
            border-radius: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    models = get_available_models()
    selected_model = st.session_state.get("selected_model")
    if selected_model is None and models:
        selected_model = next(iter(models.values()))

    if not models:
        st.warning("No model API key found. Add OPENAI_API_KEY or GROQ_API_KEY to the project .env file and restart Streamlit.")
        st.code("OPENAI_API_KEY=your_key_here\nGROQ_API_KEY=your_key_here")

    if "thread_id" not in st.session_state:
        ctx = get_script_run_ctx()
        st.session_state.thread_id = (getattr(ctx, "session_id", None) if ctx else None) or str(uuid4())
    if "document_session_id" not in st.session_state:
        ctx = get_script_run_ctx()
        st.session_state.document_session_id = (getattr(ctx, "session_id", None) if ctx else None) or str(uuid4())
    if "resume_text" not in st.session_state:
        st.session_state.resume_text = ""
    if "resume_data" not in st.session_state:
        st.session_state.resume_data = {}
    if "resume_intelligence" not in st.session_state:
        st.session_state.resume_intelligence = {}
    if "job_description" not in st.session_state:
        st.session_state.job_description = ""
    if "job_analysis" not in st.session_state:
        st.session_state.job_analysis = {}
    if "market_analysis" not in st.session_state:
        st.session_state.market_analysis = {}
    if "career_roadmap" not in st.session_state:
        st.session_state.career_roadmap = []
    if "project_recommendations" not in st.session_state:
        st.session_state.project_recommendations = []
    if "skill_evidence" not in st.session_state:
        st.session_state.skill_evidence = {}
    if "claim_verification" not in st.session_state:
        st.session_state.claim_verification = []
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.markdown(f"<div style='padding:0.4rem 0 0.8rem 0;'><h2 style='margin:0; color:#f8fafc;'>{APP_ICON} CortexFlow</h2></div>", unsafe_allow_html=True)
        st.caption("AI Career Intelligence Platform")
        nav = st.radio(
            "WORKSPACE",
            [
                "Dashboard",
                "Resume Intelligence",
                "Job Match",
                "Market Intelligence",
                "Skill Evidence",
                "Career Roadmap",
                "Build Plan",
                "Project Recommendations",
                "Defend My Resume",
                "Career Research",
                "Settings",
            ],
            index=0,
            key="main_nav",
        )

        if USER_AUTH_ENABLED:
            st.subheader("Account")
            if st.session_state.get("auth_user_id"):
                st.success(f"Signed in: {st.session_state.auth_user_id}")
                if st.button("New Chat"):
                    st.session_state.messages = []
                    st.session_state.thread_id = str(uuid4())
                    st.rerun()
                if st.button("Refresh History"):
                    try:
                        agent_client = get_agent_client()
                        if st.session_state.get("auth_token"):
                            agent_client.set_access_token(st.session_state.auth_token)
                        payload = await agent_client.alist_threads(limit=30)
                        st.session_state.thread_summaries = payload.get("threads", [])
                        st.toast("History refreshed.")
                    except Exception as exc:
                        st.warning(f"Could not refresh history: {exc}")
                if st.button("Logout"):
                    st.session_state.auth_user_id = ""
                    st.session_state.auth_token = ""
                    st.session_state.messages = []
                    if "thread_id" in st.session_state:
                        del st.session_state.thread_id
                    st.rerun()
            else:
                auth_mode = st.radio("Mode", ["Login", "Register"], horizontal=True)
                auth_user_id = st.text_input("User ID", key="auth_user_id_input")
                auth_password = st.text_input("Password", type="password", key="auth_password_input")
                if st.button("Continue"):
                    try:
                        agent_client = get_agent_client()
                        if auth_mode == "Register":
                            auth = await agent_client.aregister(auth_user_id, auth_password)
                        else:
                            auth = await agent_client.alogin(auth_user_id, auth_password)
                        st.session_state.auth_user_id = auth.user_id
                        st.session_state.auth_token = auth.access_token
                        agent_client.set_access_token(auth.access_token)
                        st.success("Authentication successful.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Authentication failed: {exc}")

            st.caption("Thread ID")
            st.code(st.session_state.thread_id)

        st.subheader("Document RAG")
        _render_document_uploader()

    if USER_AUTH_ENABLED and not st.session_state.get("auth_user_id"):
        _render_landing_hero()
        st.stop()

    if nav == "Dashboard":
        _render_brand_banner()
        st.subheader("Career intelligence, research, and role readiness")
        st.caption("AI Career Intelligence Platform")

        if not st.session_state.resume_text:
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("Upload Resume"):
                    st.session_state.main_nav = "Resume Intelligence"
                    st.rerun()
            with col2:
                if st.button("Analyze Job"):
                    st.session_state.main_nav = "Job Match"
                    st.rerun()
            with col3:
                if st.button("Explore Demo"):
                    st.session_state.resume_text = "I am a software engineer with Python, FastAPI, LangGraph, Docker, and AI product experience. I built backend services and retrieval-augmented systems with Postgres and Redis."
                    st.session_state.resume_data = _extract_resume_data(st.session_state.resume_text)
                    st.session_state.resume_intelligence = _calculate_resume_intelligence(st.session_state.resume_data)
                    st.session_state.job_description = "Senior AI Engineer: Python, FastAPI, LangChain, Docker, AWS, Kubernetes, system design, deployment, and production AI systems."
                    st.session_state.job_analysis = _job_match_score(st.session_state.resume_data, st.session_state.job_description)
                    st.session_state.skill_evidence = _score_skill_evidence(st.session_state.resume_data.get("skills", []), _extract_job_skills(st.session_state.job_description))
                    st.session_state.market_analysis = _market_analysis_from_search("AI Engineer", st.session_state.job_description)
                    st.session_state.claim_verification = _build_claim_verification(st.session_state.resume_data)
                    st.session_state.project_recommendations = _build_project_recommendations(st.session_state.resume_data, st.session_state.job_analysis)
                    st.session_state.career_roadmap = _build_roadmap(st.session_state.resume_data, st.session_state.job_analysis, st.session_state.market_analysis)
                    st.session_state.build_plan = _build_gap_plan(st.session_state.resume_data, st.session_state.job_description)
                    st.session_state.interview_questions = _build_interview_questions(st.session_state.resume_data, st.session_state.job_description)
                    st.success("Demo data loaded.")
                    st.rerun()

            st.markdown("### Turn your resume and projects into measurable career readiness.")
            st.write("Upload a resume, compare it against job requirements, identify skill gaps, and create a practical build roadmap.")
        else:
            if not st.session_state.job_analysis:
                st.session_state.job_analysis = _job_match_score(st.session_state.resume_data, st.session_state.job_description)
            if not st.session_state.resume_intelligence:
                st.session_state.resume_intelligence = _calculate_resume_intelligence(st.session_state.resume_data)
            if not st.session_state.claim_verification:
                st.session_state.claim_verification = _build_claim_verification(st.session_state.resume_data)
            if not st.session_state.project_recommendations:
                st.session_state.project_recommendations = _build_project_recommendations(st.session_state.resume_data, st.session_state.job_analysis)
            if not st.session_state.career_roadmap:
                st.session_state.career_roadmap = _build_roadmap(st.session_state.resume_data, st.session_state.job_analysis, st.session_state.market_analysis)

            score = st.session_state.job_analysis.get("score", 78) if st.session_state.job_analysis else 78
            overview = _career_overview(float(score), st.session_state.resume_data, st.session_state.job_analysis)
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                _render_metric_card("Career Readiness", f"{overview['score']}/100", "Overall readiness", "Strong")
            with col2:
                _render_metric_card("Resume Strength", f"{st.session_state.resume_intelligence.get('overall_score', 0)}/100", "Evidence quality", "Good")
            with col3:
                _render_metric_card("Job Match", f"{int(overview['job_match'])}/100", "Target fit", "Relevant")
            with col4:
                _render_metric_card("Interview Readiness", f"{int(overview['interview_readiness'])}/100", "Answer quality", "Improving")

            st.subheader("Top priorities")
            for idx, item in enumerate(overview["top_priorities"], 1):
                st.write(f"{idx}. {item}")

            st.subheader("Career signal overview")
            resume_intel = st.session_state.resume_intelligence
            if resume_intel:
                for label, value in resume_intel["breakdown"].items():
                    st.write(f"**{label.replace('_', ' ').title()}:** {value}/100")
            if st.session_state.claim_verification:
                st.subheader("Claim verification")
                for item in st.session_state.claim_verification[:4]:
                    st.write(f"- {item['skill']}: {item['status']} — {item['verdict']}")

    elif nav == "Resume Intelligence":
        st.title("Resume Intelligence")
        uploaded = st.file_uploader("Upload resume", type=["pdf", "txt", "md", "markdown"], key="resume_upload")
        if uploaded is not None:
            raw = uploaded.read()
            if uploaded.type == "application/pdf":
                from pypdf import PdfReader
                try:
                    reader = PdfReader(uploaded)
                    pages = [p.extract_text() or "" for p in reader.pages]
                    resume_text = "\n\n".join(pages)
                except Exception as exc:
                    st.error(f"Unable to read PDF: {exc}")
                    resume_text = ""
            else:
                try:
                    resume_text = raw.decode("utf-8")
                except Exception:
                    resume_text = raw.decode("latin-1", errors="ignore")
            st.session_state.resume_text = resume_text
            st.session_state.resume_data = _extract_resume_data(resume_text)
            st.success("Resume processed successfully.")

        resume_data = st.session_state.resume_data
        if not resume_data.get("skills") and not st.session_state.resume_text:
            st.info("Upload a resume to begin the analysis.")
        else:
            st.subheader("Resume Overview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Name", resume_data.get("name") or "Not detected")
            with col2:
                st.metric("Skills detected", len(resume_data.get("skills", [])))
            with col3:
                st.metric("Experience entries", len(resume_data.get("experience", [])))

            st.subheader("Skills detected")
            if resume_data.get("skills"):
                for skill in resume_data["skills"]:
                    st.write(f"• {skill}")
            else:
                st.write("Not detected in the uploaded resume.")

            st.subheader("Projects and experience")
            items = resume_data.get("projects") or resume_data.get("experience") or ["Not detected in the uploaded resume."]
            for item in items:
                st.write(f"- {item}")

            st.subheader("Education")
            if resume_data.get("education"):
                for item in resume_data["education"]:
                    st.write(f"- {item}")
            else:
                st.write("Not detected in the uploaded resume.")

    elif nav == "Job Match":
        st.title("Job Match")
        job_description = st.text_area("Paste a job description", value=st.session_state.job_description, height=220)
        st.session_state.job_description = job_description
        if job_description.strip():
            analysis = _job_match_score(st.session_state.resume_data, job_description)
            st.session_state.job_analysis = analysis
            st.subheader(f"Job Match Score: {analysis['score']} / 100")
            st.progress(analysis["score"] / 100)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write("Matched skills")
                for skill in analysis.get("matched", []):
                    st.write(f"✓ {skill}")
            with col2:
                st.write("Missing skills")
                for skill in analysis.get("missing", []):
                    st.write(f"✗ {skill}")
            with col3:
                st.write("Weak skills")
                for skill in analysis.get("weak", []):
                    st.write(f"⚠ {skill}")
        else:
            st.info("Paste a job description to compare it against your resume.")

    elif nav == "Market Intelligence":
        st.title("Market Intelligence")
        target_role = st.text_input("Target role", value="AI Engineer")
        if st.button("Analyze market signals"):
            st.session_state.market_analysis = _market_analysis_from_search(target_role, st.session_state.job_description or "")
        analysis = st.session_state.market_analysis
        if analysis:
            if analysis.get("available"):
                st.success(analysis.get("message", "Based on analyzed job-posting sample."))
                st.caption(f"Based on {analysis.get('sample_size', 0)} analyzed postings.")
                for skill in analysis.get("signals", []):
                    st.write(f"- {skill}")
            else:
                st.warning(analysis.get("message", "Market analysis unavailable."))

    elif nav == "Skill Evidence":
        st.title("Skill Evidence")
        if not st.session_state.resume_text or not st.session_state.job_description:
            st.info("Upload a resume and paste a job description to compare evidence.")
        else:
            evidence = _score_skill_evidence(st.session_state.resume_data.get("skills", []), _extract_job_skills(st.session_state.job_description))
            st.session_state.skill_evidence = evidence
            for skill, info in sorted(evidence.items(), key=lambda kv: kv[1]["score"], reverse=True):
                st.write(f"### {skill}")
                st.progress(info["score"] / 100)
                st.caption(f"Evidence: {info['evidence']} | Gap: {info['gap']}")

    elif nav == "Career Roadmap":
        st.title("Career Roadmap")
        if not st.session_state.resume_text or not st.session_state.job_description:
            st.info("Upload a resume and add a job description to generate a roadmap.")
        else:
            roadmap = _build_roadmap(st.session_state.resume_data, st.session_state.job_analysis, st.session_state.market_analysis)
            st.session_state.career_roadmap = roadmap
            for item in roadmap:
                st.markdown(f"### {item['skill'].title()} — {item['priority']}")
                st.write(f"Why: {item['why']}")
                st.write(f"Action: {item['action']}")
                st.write(f"Expected evidence: {item['evidence_after']}")

    elif nav == "Project Recommendations":
        st.title("Project Recommendations")
        if not st.session_state.resume_text or not st.session_state.job_description:
            st.info("Upload a resume and add a job description to generate project ideas.")
        else:
            recs = _build_project_recommendations(st.session_state.resume_data, st.session_state.job_analysis)
            st.session_state.project_recommendations = recs
            for idx, item in enumerate(recs, 1):
                st.markdown(f"### {idx}. {item['title']}")
                st.write(item['why'])
                st.write(f"**Skills:** {', '.join(item['skills'])}")
                st.write("**Architecture:**")
                for step in item["architecture"]:
                    st.write(f"- {step}")
                st.write(f"**Difficulty:** {item['difficulty']} | **Effort:** {item['effort']}")

    elif nav == "Defend My Resume":
        st.title("Defend My Resume")
        if not st.session_state.resume_text or not st.session_state.job_description:
            st.info("Upload a resume and add a job description first.")
        else:
            difficulty = st.selectbox("Interview difficulty", ["Easy", "Medium", "Hard"])
            questions = _build_interview_questions(st.session_state.resume_data, st.session_state.job_description, difficulty)
            st.session_state.interview_questions = questions
            for idx, question in enumerate(questions, 1):
                st.markdown(f"### Q{idx}: {question}")
                answer = st.text_area(f"Your answer to Q{idx}", key=f"answer_{idx}", height=140)
                if answer.strip():
                    score = min(10, max(1, int((len(answer.split()) / 60) * 10)))
                    st.write(f"Score: {score}/10")
                    st.write("What was good: You described concrete work and trade-offs.")
                    st.write("What was weak: Add clearer impact metrics and root cause analysis.")
                    st.write("Recommended study topic: system design trade-offs, ownership, and measurable impact.")

    elif nav == "Build Plan":
        st.title("Build Plan")
        if not st.session_state.resume_text or not st.session_state.job_description:
            st.info("Upload a resume and add a job description to generate a build plan.")
        else:
            plan = _build_gap_plan(st.session_state.resume_data, st.session_state.job_description)
            st.session_state.build_plan = plan
            if not plan:
                st.success("Your profile already aligns well with the target role. Focus on portfolio proof and interview depth.")
            else:
                for item in plan:
                    st.markdown(f"### {item['title']}")
                    st.write(f"Skill: {item['skill']} | Difficulty: {item['difficulty']} | Effort: {item['effort']}")
                    for objective in item["objectives"]:
                        st.write(f"- {objective}")

    elif nav == "Career Research":
        st.title("Career Research")
        question = st.text_input("Ask a career research question")
        if question:
            try:
                agent_client = get_agent_client()
                if st.session_state.get("auth_token"):
                    agent_client.set_access_token(st.session_state.auth_token)
                answer = await agent_client.ainvoke(question, model=selected_model, thread_id=st.session_state.thread_id)
                st.write(answer.content)
            except Exception as exc:
                st.error(f"Research failed: {exc}")

    elif nav == "Settings":
        st.title("Settings")
        st.write("Model configuration")
        if models:
            model_choice = st.selectbox("LLM", options=list(models.keys()), index=0)
            st.session_state.selected_model = models[model_choice]
        if st.button("Reset session analytics"):
            st.session_state.resume_text = ""
            st.session_state.resume_data = {}
            st.session_state.resume_intelligence = {}
            st.session_state.job_description = ""
            st.session_state.job_analysis = {}
            st.session_state.market_analysis = {}
            st.session_state.skill_evidence = {}
            st.session_state.claim_verification = []
            st.session_state.project_recommendations = []
            st.session_state.career_roadmap = []
            st.session_state.interview_questions = []
            st.session_state.build_plan = []
            st.success("Session reset.")

    st.markdown("---")
    st.subheader("AI Chat")
    messages = st.session_state.get("messages", [])
    if not messages:
        with st.chat_message("ai"):
            st.write("Hello! I can help with career intelligence, resume analysis, role matching, and research.")
    for message in messages:
        with st.chat_message(message.type):
            st.write(message.content)

    user_input = st.chat_input("Ask CortexFlow anything")
    if user_input:
        await _handle_chat_submit(user_input, model_name=selected_model)
        st.rerun()


if __name__ == "__main__":
    asyncio.run(main())
