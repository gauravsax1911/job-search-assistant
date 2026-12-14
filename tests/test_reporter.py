"""Unit tests for Markdown/JSON report saving and CLI dry-run."""

from datetime import datetime, timezone
from pathlib import Path

from job_matcher.cli import main as cli_main
from job_matcher.models import (
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    JobEvaluation,
    UrlRetrievalInfo,
)
from job_matcher.reporter import format_markdown_report, save_reports


def test_save_reports_creates_json_and_markdown(tmp_path: Path) -> None:
    report = FullRunReport(
        generated_at=datetime(2026, 12, 14, 8, 0, 0, tzinfo=timezone.utc),
        model="gemini-2.5-flash",
        search_tool="enterprise_web_search",
        use_enterprise=True,
        company_reports=[
            CompanyRunReport(
                company="Stripe",
                portal_url="https://stripe.com/jobs/search",
                success=True,
                retrieved_urls=[
                    UrlRetrievalInfo(
                        retrieved_url="https://stripe.com/jobs/search",
                        status="URL_RETRIEVAL_STATUS_SUCCESS",
                    )
                ],
                web_search_queries=["Stripe Staff Engineer salary"],
                result=CompanySearchResult(
                    company="Stripe",
                    portal_url="https://stripe.com/jobs/search",
                    jobs_found_count=1,
                    jobs=[
                        JobEvaluation(
                            title="Staff Backend Engineer",
                            company="Stripe",
                            job_url="https://stripe.com/jobs/listing/123",
                            listed_salary="$200,000 - $240,000",
                            salary_match="exceeds",
                            overall_rating=9.4,
                            verdict="strong_match",
                            summary="Great pay and strong distributed systems match.",
                        )
                    ],
                ),
            )
        ],
    )

    md = format_markdown_report(report, min_rating=8.0)
    assert "Staff Backend Engineer" in md
    assert "9.4/10" in md
    assert "URL_RETRIEVAL_STATUS_SUCCESS" in md

    json_path, md_path = save_reports(report, tmp_path, min_rating=8.0)
    assert json_path.exists()
    assert md_path.exists()
    assert "Staff Backend Engineer" in json_path.read_text(encoding="utf-8")


def test_cli_dry_run_succeeds(monkeypatch, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(root)
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-proj")
    monkeypatch.setenv("GEMINI_SEARCH_TOOL", "enterprise_web_search")

    exit_code = cli_main(["--dry-run"])
    assert exit_code == 0
