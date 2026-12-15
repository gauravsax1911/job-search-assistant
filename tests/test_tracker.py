"""Unit tests for AppliedJobsTracker."""

from datetime import datetime, timezone
from pathlib import Path

from job_matcher.models import (
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    JobEvaluation,
)
from job_matcher.tracker import AppliedJobsTracker


def test_tracker_mark_filter_and_remove(tmp_path: Path) -> None:
    tracker = AppliedJobsTracker(tmp_path / "applied.json")
    rec = tracker.mark_applied(
        company="Razorpay",
        title="SDE-2 Backend",
        job_url="https://razorpay.com/jobs/123/",
    )
    assert tracker.is_applied("Razorpay", "SDE-2 Backend", "https://razorpay.com/jobs/123")
    assert tracker.is_applied("razorpay", "sde-2 backend")

    report = FullRunReport(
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
                            title="SDE-2 Backend",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/123",
                            overall_rating=9.0,
                        ),
                        JobEvaluation(
                            title="AI Engineer",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/456",
                            overall_rating=8.5,
                        ),
                    ],
                ),
            )
        ],
    )
    skipped = tracker.filter_report(report)
    assert skipped == 1
    assert report.company_reports[0].result is not None
    assert [j.title for j in report.company_reports[0].result.jobs] == ["AI Engineer"]

    assert tracker.remove(rec.job_key) is True
    assert tracker.load() == []
