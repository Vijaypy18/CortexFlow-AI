import os

from langchain_groq import ChatGroq

from agent.research_assistant import _build_model, _get_model


def test_groq_env_and_chatgroq_initialization():
    api_key = os.getenv("GROQ_API_KEY")
    assert api_key, "GROQ_API_KEY is missing from the environment"

    chat_model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2, api_key=api_key)
    assert getattr(chat_model, "model_name", None) == "llama-3.1-8b-instant"

    built_model = _build_model("llama-3.1-70b")
    assert getattr(built_model, "model_name", None) == "llama-3.1-8b-instant"


def test_default_model_prefers_groq_when_available(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("OPENAI_API_KEY", "invalid-openai-key")

    model = _get_model({"configurable": {}})
    assert getattr(model, "model_name", None) == "llama-3.1-8b-instant"
