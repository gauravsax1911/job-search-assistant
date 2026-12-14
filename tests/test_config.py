"""Unit tests for configuration and settings loading."""

from pathlib import Path

import pytest

from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors

from job_matcher.config import (
    generate_config_from_prompt,
    load_companies,
    load_profile,
    load_settings,
)
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    DynamicSearchConfig,
    SalaryExpectation,
)


def test_load_sample_configs() -> None:
    root = Path(__file__).resolve().parent.parent
    profile = load_profile(root / "config" / "profile.yaml")
    companies = load_companies(root / "config" / "companies.yaml")

    assert profile.salary.minimum == 2500000
    assert profile.salary.target == 3500000
    assert profile.salary.currency == "INR"
    assert len(companies) == 10
    assert companies[0].name == "Razorpay"


def test_load_companies_filters_disabled_and_by_name(tmp_path: Path) -> None:
    cfg = tmp_path / "companies.yaml"
    cfg.write_text(
        """
companies:
  - name: "Alpha"
    portal_url: "https://alpha.example.com/jobs"
    enabled: true
  - name: "Beta"
    portal_url: "https://beta.example.com/jobs"
    enabled: false
  - name: "Gamma"
    portal_url: "https://gamma.example.com/jobs"
    enabled: true
""",
        encoding="utf-8",
    )

    all_enabled = load_companies(cfg)
    assert [c.name for c in all_enabled] == ["Alpha", "Gamma"]

    filtered = load_companies(cfg, only_names=["gamma"])
    assert [c.name for c in filtered] == ["Gamma"]


def test_load_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_GENAI_USE_ENTERPRISE=true\n"
        "GOOGLE_CLOUD_PROJECT=my-test-project\n"
        "GOOGLE_CLOUD_LOCATION=us-central1\n"
        "GEMINI_MODEL=gemini-2.5-pro\n"
        "GEMINI_SEARCH_TOOL=enterprise_web_search\n"
        "ENTERPRISE_SEARCH_EXCLUDE_DOMAINS=spam.com,bad.org\n",
        encoding="utf-8",
    )
    for var in (
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GEMINI_MODEL",
        "GEMINI_SEARCH_TOOL",
        "ENTERPRISE_SEARCH_EXCLUDE_DOMAINS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(env_file)
    assert settings.use_enterprise is True
    assert settings.project == "my-test-project"
    assert settings.location == "us-central1"
    assert settings.model == "gemini-2.5-pro"
    assert settings.search_tool == "enterprise_web_search"
    assert settings.exclude_domains == ["spam.com", "bad.org"]


def test_generate_config_from_prompt_structured() -> None:
    expected = DynamicSearchConfig(
        profile=CandidateProfile(
            target_roles=["Backend Engineer"],
            experience_years=4.0,
            preferred_locations=["Bengaluru"],
            salary=SalaryExpectation(minimum=2500000, target=3500000, currency="INR"),
            skills=["Java", "Spring Boot"],
        ),
        companies=[
            CompanyPortal(name="Razorpay", portal_url="https://razorpay.com/jobs/"),
        ],
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected,
        text=expected.model_dump_json(),
    )
    settings = AppSettings(use_enterprise=True, project="demo-proj")

    result = generate_config_from_prompt(
        "Find Java backend roles at Razorpay in Bengaluru paying 25-35 LPA",
        client=mock_client,
        settings=settings,
    )
    assert result.profile.target_roles == ["Backend Engineer"]
    assert result.profile.salary.minimum == 2500000
    assert len(result.companies) == 1
    assert result.companies[0].name == "Razorpay"


def test_generate_config_from_prompt_fallback_on_400() -> None:
    expected = DynamicSearchConfig(
        profile=CandidateProfile(
            target_roles=["AI Engineer"],
            salary=SalaryExpectation(minimum=150000, target=200000, currency="USD"),
        ),
        companies=[],
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        errors.ClientError(400, {"error": {"message": "bad schema"}}),
        SimpleNamespace(parsed=None, text=f"```json\n{expected.model_dump_json()}\n```"),
    ]
    settings = AppSettings(use_enterprise=True, project="demo-proj")

    result = generate_config_from_prompt(
        "Looking for AI Engineer roles paying 150k-200k USD",
        client=mock_client,
        settings=settings,
    )
    assert result.profile.target_roles == ["AI Engineer"]
    assert result.companies == []
