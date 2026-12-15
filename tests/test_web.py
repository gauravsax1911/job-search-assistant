"""Unit tests for the personalized light-theme Web UI, Applied Tracker, and A2UI endpoints."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from job_matcher.models import (
    CompanyPortal,
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    JobEvaluation,
)
from job_matcher.web import build_web_router
from job_matcher.whatsapp import WhatsAppSettings, create_app


def test_web_ui_index_page() -> None:
    client = TestClient(create_app(WhatsAppSettings()))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Gaurav's Job Search Assistant" in resp.text
    assert "/api/search" in resp.text
    assert "/api/applied" in resp.text


def test_web_api_search_requires_prompt_when_use_default_false() -> None:
    client = TestClient(create_app(WhatsAppSettings()))
    resp = client.post("/api/search", json={"prompt": "", "use_default": False})
    assert resp.status_code == 400


def test_web_api_search_and_applied_skipping(tmp_path: Path) -> None:
    app = FastAPI()
    app.include_router(build_web_router(applied_path=tmp_path / "applied.json"))
    client = TestClient(app)

    # Mark one job as applied first
    applied_resp = client.post(
        "/api/applied",
        json={
            "company": "Razorpay",
            "title": "Already Applied Role",
            "job_url": "https://razorpay.com/jobs/1",
        },
    )
    assert applied_resp.status_code == 200
    assert len(client.get("/api/applied").json()) == 1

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
                    jobs_found_count=2,
                    jobs=[
                        JobEvaluation(
                            title="Already Applied Role",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/1",
                            overall_rating=9.5,
                        ),
                        JobEvaluation(
                            title="Fresh SDE-2 Role",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/2",
                            overall_rating=9.0,
                        ),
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
            json={
                "prompt": "Java SDE-2 at Razorpay",
                "use_default": False,
                "min_rating": 7.0,
                "skip_applied": True,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["skipped_applied"] == 1
    assert data["jobs_count"] == 1
    assert data["jobs"][0]["title"] == "Fresh SDE-2 Role"
    a2ui = data["a2ui"]
    assert len(a2ui) == 3
    assert "surfaceUpdate" in a2ui[0]
    assert "dataModelUpdate" in a2ui[1]
    assert a2ui[2] == {"beginRendering": {"surfaceId": "job-results", "root": "root-col"}}
