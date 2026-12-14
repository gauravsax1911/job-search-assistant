"""Unit tests for the Web UI and Markdown API endpoints."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from job_matcher.models import (
    CompanyPortal,
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    JobEvaluation,
)
from job_matcher.whatsapp import WhatsAppSettings, create_app


def test_web_ui_index_page() -> None:
    client = TestClient(create_app(WhatsAppSettings()))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI Job Search Assistant" in resp.text
    assert "/api/search" in resp.text


def test_web_api_search_requires_prompt_or_default() -> None:
    client = TestClient(create_app(WhatsAppSettings()))
    resp = client.post("/api/search", json={"prompt": "", "use_default": False})
    assert resp.status_code == 400


def test_web_api_search_returns_markdown() -> None:
    client = TestClient(create_app(WhatsAppSettings()))
    mock_agent = MagicMock()
    mock_agent.run.return_value = FullRunReport(
        generated_at=datetime.now(timezone.utc),
        model="gemini-3.5-flash-lite",
        search_tool="google_search",
        use_enterprise=False,
        company_reports=[
            CompanyRunReport(
                company="Razorpay",
                portal_url="https://razorpay.com/jobs/",
                success=True,
                result=CompanySearchResult(
                    company="Razorpay",
                    portal_url="https://razorpay.com/jobs/",
                    jobs_found_count=1,
                    jobs=[
                        JobEvaluation(
                            title="SDE-2 Backend",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/1",
                            overall_rating=9.1,
                            verdict="strong_match",
                        )
                    ],
                ),
            )
        ],
    )
    companies = [CompanyPortal(name="Razorpay", portal_url="https://razorpay.com/jobs/")]

    with patch(
        "job_matcher.web.JobSearchAgent.from_prompt",
        return_value=(mock_agent, companies),
    ):
        resp = client.post(
            "/api/search",
            json={"prompt": "Java SDE-2 at Razorpay", "min_rating": 7.0},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["jobs_count"] == 1
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["title"] == "SDE-2 Backend"
    assert "# Job Search Evaluation Report" in data["markdown"]
    assert "SDE-2 Backend" in data["markdown"]
    a2ui = data["a2ui"]
    assert len(a2ui) == 3
    assert "surfaceUpdate" in a2ui[0]
    assert "dataModelUpdate" in a2ui[1]
    assert a2ui[2] == {"beginRendering": {"surfaceId": "job-results", "root": "root-col"}}
