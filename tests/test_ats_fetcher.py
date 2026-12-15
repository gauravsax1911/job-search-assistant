"""Unit tests for direct ATS job-board fetchers and matcher integration."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from job_matcher.ats_fetcher import fetch_ats_jobs
from job_matcher.matcher import evaluate_company
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    CompanySearchResult,
    JobEvaluation,
    SalaryExpectation,
)


def test_fetch_ats_jobs_greenhouse_filters_by_age_and_location() -> None:
    recent_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    old_iso = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()

    mock_http = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "jobs": [
            {
                "title": "Software Engineer II",
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/101",
                "location": {"name": "Bengaluru, India"},
                "updated_at": recent_iso,
                "departments": [{"name": "Engineering"}],
            },
            {
                "title": "Old Role",
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/102",
                "location": {"name": "Bengaluru, India"},
                "updated_at": old_iso,
            },
            {
                "title": "US Only Role",
                "absolute_url": "https://boards.greenhouse.io/stripe/jobs/103",
                "location": {"name": "San Francisco, US"},
                "updated_at": recent_iso,
            },
        ]
    }
    mock_http.get.return_value = mock_resp

    company = CompanyPortal(
        name="Stripe",
        portal_url="https://stripe.com/jobs/search",
        ats_provider="greenhouse",
        ats_board="stripe",
    )
    jobs = fetch_ats_jobs(company, max_age_days=7, http_client=mock_http)
    assert len(jobs) == 1
    assert jobs[0].title == "Software Engineer II"
    assert jobs[0].job_url == "https://boards.greenhouse.io/stripe/jobs/101"


def test_fetch_ats_jobs_smartrecruiters_and_evaluate_skips_search_tools(monkeypatch) -> None:
    recent_iso = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    mock_http = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "content": [
            {
                "id": "743999015024767",
                "name": "Software Engineer, Backend",
                "location": {"city": "Bengaluru", "country": "in", "remote": False},
                "releasedDate": recent_iso,
                "department": {"label": "Tech"},
            }
        ]
    }
    mock_http.get.return_value = mock_resp

    company = CompanyPortal(
        name="Freshworks",
        portal_url="https://www.freshworks.com/company/careers/",
        ats_provider="smartrecruiters",
        ats_board="Freshworks",
    )
    jobs = fetch_ats_jobs(company, max_age_days=7, location_keywords=("bengaluru",), http_client=mock_http)
    assert len(jobs) == 1
    assert jobs[0].job_url == "https://jobs.smartrecruiters.com/Freshworks/743999015024767"

    monkeypatch.setattr("job_matcher.matcher.fetch_ats_jobs", lambda c: jobs)
    expected = CompanySearchResult(
        company="Freshworks",
        portal_url="https://www.freshworks.com/company/careers/",
        jobs_found_count=1,
        jobs=[
            JobEvaluation(
                title="Software Engineer, Backend",
                company="Freshworks",
                job_url=jobs[0].job_url,
                overall_rating=8.7,
            )
        ],
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected,
        text=expected.model_dump_json(),
        candidates=[],
    )
    profile = CandidateProfile(
        target_roles=["Backend Engineer"],
        salary=SalaryExpectation(minimum=2500000, target=3500000, currency="INR"),
    )
    settings = AppSettings(use_enterprise=False, api_key="test", search_tool="google_search")

    report = evaluate_company(mock_client, settings, profile, company)
    assert report.success is True
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["config"].tools is None
    assert jobs[0].job_url in call_kwargs["contents"]
