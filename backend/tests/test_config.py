from backend.core.config import Settings


def test_gemini_settings_are_optional(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")
    monkeypatch.setenv("POSTGRES_DB", "agent_test")
    monkeypatch.setenv("POSTGRES_USER", "agent_test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test:p@ss#word")

    settings = Settings()

    assert settings.gemini_api_key is None
    assert settings.gemini_model is None
    assert settings.database_url.password == "test:p@ss#word"
    assert "test:p@ss#word" not in str(settings)

