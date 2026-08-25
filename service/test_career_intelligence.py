from streamlit_app import (
    _build_skill_groups,
    _calculate_resume_intelligence,
    _extract_resume_data,
    _job_match_score,
)


def test_extract_resume_data_detects_name_and_skills():
    resume = """
    Jane Doe
    Senior Software Engineer
    Skills: Python, FastAPI, LangGraph, Docker, AWS
    Experience: Built AI assistant platform using LangGraph and RAG.
    """

    data = _extract_resume_data(resume)

    assert data["name"] == "Jane Doe"
    assert "python" in [skill.lower() for skill in data["skills"]]
    assert "langgraph" in [skill.lower() for skill in data["skills"]]


def test_job_match_score_prioritizes_missing_skills():
    resume_data = {
        "skills": ["python", "fastapi", "langgraph", "docker"],
        "projects": ["Built AI workflow using LangGraph"],
        "experience": ["Developed Python APIs"],
    }
    job_desc = "AI Engineer role requiring Python, FastAPI, LangChain, AWS, Kubernetes, Docker"

    analysis = _job_match_score(resume_data, job_desc)

    assert analysis["score"] >= 50
    assert "python" in analysis["matched"]
    assert "aws" in analysis["missing"]


def test_build_skill_groups_returns_categorical_structure():
    skills = ["python", "fastapi", "langgraph", "docker", "aws", "postgresql", "kubernetes"]

    grouped = _build_skill_groups(skills)

    assert "Programming Languages" in grouped
    assert "AI/ML" in grouped
    assert "Cloud" in grouped
    assert "DevOps" in grouped


def test_calculate_resume_intelligence_produces_metrics():
    resume_data = {
        "name": "Jane Doe",
        "summary": "AI engineer with Python and deployment experience.",
        "skills": ["python", "fastapi", "docker", "aws", "langgraph"],
        "projects": ["Built agent system with LangGraph and FastAPI"],
        "experience": ["Built API and deployment workflows"],
        "achievements": ["Improved deployment speed by 30%"],
        "education": ["BSc Computer Science"],
    }

    metrics = _calculate_resume_intelligence(resume_data)

    assert metrics["overall_score"] >= 50
    assert "structure" in metrics["breakdown"]
    assert "technical_depth" in metrics["breakdown"]
