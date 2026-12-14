"""Unit tests for JobSearchAgent and top-level agent.py entrypoint."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from job_matcher.agent import JobSearchAgent
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    CompanySearchResult,
    DynamicSearchConfig,
    JobEvaluation,
    SalaryExpectation,
)


def test_job_search_agent_evaluate_and_run() -> None:
    settings = AppSettings(use_enterprise=True, project="demo-proj")
    profile = CandidateProfile(
        target_roles=["Backend Engineer"],
        salary=SalaryExpectation(minimum=140000, target=175000, currency="USD"),
        skills=["Python"],
    )
    company = CompanyPortal(name="Linear", portal_url="https://linear.app/careers")

    expected = CompanySearchResult(
        company="Linear",
        portal_url="https://linear.app/careers",
        jobs_found_count=1,
        jobs=[
            JobEvaluation(
                title="Backend Engineer",
                company="Linear",
                overall_rating=8.8,
                verdict="strong_match",
            )
        ],
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected,
        text=expected.model_dump_json(),
        candidates=[],
    )

    agent = JobSearchAgent(settings=settings, profile=profile, client=mock_client)
    tools = agent.tools()
    assert len(tools) == 2

    one = agent.evaluate_one(company)
    assert one.success is True
    assert one.result is not None
    assert one.result.jobs[0].title == "Backend Engineer"

    full = agent.run([company], max_workers=1)
    assert len(full.company_reports) == 1
    assert full.all_jobs_sorted()[0].overall_rating == 8.8


def test_top_level_agent_module_exports_and_dry_run(monkeypatch) -> None:
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import agent as top_agent  # noqa: E402

    assert top_agent.JobSearchAgent is JobSearchAgent
    monkeypatch.chdir(root)
    assert top_agent.main(["--dry-run"]) == 0


def test_job_search_agent_from_prompt() -> None:
    expected = DynamicSearchConfig(
        profile=CandidateProfile(
            target_roles=["SDE-2"],
            salary=SalaryExpectation(minimum=2500000, target=3500000, currency="INR"),
            skills=["Java", "Python"],
        ),
        companies=[
            CompanyPortal(name="Flipkart", portal_url="https://www.flipkartcareers.com/"),
        ],
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected,
        text=expected.model_dump_json(),
    )

    agent, companies = JobSearchAgent.from_prompt(
        "Find SDE-2 roles at Flipkart with Java and Python, 25-35 LPA",
        env_file=None,
        client=mock_client,
    )
    assert agent.profile.target_roles == ["SDE-2"]
    assert len(companies) == 1
    assert companies[0].name == "Flipkart"
