"""Unit tests for Gemini client tool setup, prompt building, and response parsing."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors, types

from job_matcher.client import build_tools, create_genai_client
from job_matcher.matcher import (
    build_company_prompt,
    evaluate_company,
    extract_grounding_info,
    parse_evaluation_response,
    run_job_search,
)
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    CompanySearchResult,
    JobEvaluation,
    SalaryExpectation,
)


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        target_roles=["Senior Python Engineer"],
        experience_years=5,
        preferred_locations=["Remote"],
        remote_preference="remote_only",
        salary=SalaryExpectation(minimum=140000, target=175000, currency="USD"),
        skills=["Python", "GCP"],
        dealbreakers=["No remote option"],
        max_jobs_per_company=3,
    )


def _sample_company() -> CompanyPortal:
    return CompanyPortal(
        name="Acme Corp",
        portal_url="https://acme.example.com/careers",
        notes="Look at platform engineering.",
    )


def test_build_tools_enterprise_and_url_context() -> None:
    settings = AppSettings(
        use_enterprise=True,
        project="demo-proj",
        search_tool="enterprise_web_search",
        exclude_domains=["glassdoor.com"],
        blocking_confidence="BLOCK_MEDIUM_AND_ABOVE",
    )
    tools = build_tools(settings)

    assert len(tools) == 2
    assert isinstance(tools[0].url_context, types.UrlContext)
    assert isinstance(tools[1].enterprise_web_search, types.EnterpriseWebSearch)
    assert tools[1].enterprise_web_search.exclude_domains == ["glassdoor.com"]
    assert (
        tools[1].enterprise_web_search.blocking_confidence
        == types.PhishBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    )


def test_enterprise_search_requires_enterprise_mode() -> None:
    settings = AppSettings(use_enterprise=False, search_tool="enterprise_web_search")
    with pytest.raises(ValueError, match="enterprise/Vertex AI mode"):
        build_tools(settings)


def test_create_client_validates_project_or_key_in_enterprise_mode() -> None:
    settings = AppSettings(use_enterprise=True, project=None, api_key=None)
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        create_genai_client(settings)


def test_build_company_prompt_includes_url_and_salary() -> None:
    prompt = build_company_prompt(_sample_company(), _sample_profile())
    assert "https://acme.example.com/careers" in prompt
    assert "USD 140,000 minimum / 175,000 target" in prompt
    assert "No remote option" in prompt
    assert "Look at platform engineering." in prompt


def test_extract_grounding_info() -> None:
    fake_response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                url_context_metadata=SimpleNamespace(
                    url_metadata=[
                        SimpleNamespace(
                            retrieved_url="https://acme.example.com/careers",
                            url_retrieval_status=types.UrlRetrievalStatus.URL_RETRIEVAL_STATUS_SUCCESS,
                        )
                    ]
                ),
                grounding_metadata=SimpleNamespace(
                    web_search_queries=["Acme Corp Senior Python Engineer salary"],
                    grounding_chunks=[
                        SimpleNamespace(
                            web=SimpleNamespace(
                                title="Acme Careers",
                                uri="https://acme.example.com/jobs/123",
                                domain="acme.example.com",
                            )
                        )
                    ],
                ),
            )
        ]
    )

    urls, queries, sources = extract_grounding_info(fake_response)
    assert len(urls) == 1
    assert urls[0].status == "URL_RETRIEVAL_STATUS_SUCCESS"
    assert queries == ["Acme Corp Senior Python Engineer salary"]
    assert len(sources) == 1
    assert sources[0].uri == "https://acme.example.com/jobs/123"


def test_parse_evaluation_response_strips_json_fences() -> None:
    company = _sample_company()
    raw_json = """```json
    {
      "company": "Acme Corp",
      "portal_url": "https://acme.example.com/careers",
      "jobs_found_count": 1,
      "portal_notes": "Parsed cleanly",
      "jobs": [
        {
          "title": "Senior Python Engineer",
          "company": "Acme Corp",
          "job_url": "https://acme.example.com/jobs/42",
          "location": "Remote (US)",
          "remote_policy": "Remote",
          "listed_salary": "$170,000 - $190,000",
          "salary_match": "meets",
          "salary_assessment": "Hits target compensation.",
          "overall_rating": 9.2,
          "verdict": "strong_match",
          "strengths": ["Python + GCP match"],
          "gaps_or_risks": [],
          "summary": "Strong technical and compensation alignment."
        }
      ]
    }
    ```"""
    fake_response = SimpleNamespace(parsed=None, text=raw_json)
    parsed = parse_evaluation_response(fake_response, company)
    assert parsed.jobs_found_count == 1
    assert parsed.jobs[0].overall_rating == 9.2
    assert parsed.jobs[0].salary_match == "meets"


def test_evaluate_company_uses_mocked_client_and_falls_back_on_400() -> None:
    company = _sample_company()
    profile = _sample_profile()
    settings = AppSettings(
        use_enterprise=True,
        project="demo-proj",
        search_tool="enterprise_web_search",
    )

    expected = CompanySearchResult(
        company="Acme Corp",
        portal_url="https://acme.example.com/careers",
        jobs_found_count=1,
        jobs=[
            JobEvaluation(
                title="Staff Python Engineer",
                company="Acme Corp",
                job_url="https://acme.example.com/jobs/99",
                overall_rating=8.5,
                verdict="strong_match",
            )
        ],
    )

    mock_client = MagicMock()
    err_400 = errors.ClientError(400, {"error": {"message": "JSON mode unsupported with tools"}})
    success_response = SimpleNamespace(
        parsed=expected,
        text=expected.model_dump_json(),
        candidates=[],
    )
    mock_client.models.generate_content.side_effect = [err_400, success_response]

    report = evaluate_company(mock_client, settings, profile, company)
    assert report.success is True
    assert report.result is not None
    assert report.result.jobs[0].title == "Staff Python Engineer"
    assert mock_client.models.generate_content.call_count == 2

    # Verify the first call passed both UrlContext and EnterpriseWebSearch tools
    first_call_config = mock_client.models.generate_content.call_args_list[0].kwargs["config"]
    assert len(first_call_config.tools) == 2
    assert first_call_config.tools[0].url_context is not None
    assert first_call_config.tools[1].enterprise_web_search is not None


def test_run_job_search_aggregates_multiple_companies() -> None:
    profile = _sample_profile()
    settings = AppSettings(use_enterprise=True, project="demo-proj")
    companies = [
        CompanyPortal(name="First", portal_url="https://first.example.com/jobs"),
        CompanyPortal(name="Second", portal_url="https://second.example.com/jobs"),
    ]

    mock_client = MagicMock()

    def fake_generate_content(*, model, contents, config):
        name = "First" if "First" in contents else "Second"
        rating = 7.0 if name == "First" else 9.0
        result = CompanySearchResult(
            company=name,
            portal_url=f"https://{name.lower()}.example.com/jobs",
            jobs_found_count=1,
            jobs=[
                JobEvaluation(
                    title=f"{name} Role",
                    company=name,
                    overall_rating=rating,
                    verdict="good_match",
                )
            ],
        )
        return SimpleNamespace(parsed=result, text=result.model_dump_json(), candidates=[])

    mock_client.models.generate_content.side_effect = fake_generate_content

    full_report = run_job_search(mock_client, settings, profile, companies, max_workers=2)
    sorted_jobs = full_report.all_jobs_sorted()
    assert [j.company for j in sorted_jobs] == ["Second", "First"]


def test_clean_job_urls_strips_generic_portal_and_resolves_redirect(monkeypatch) -> None:
    from job_matcher.matcher import _clean_job_urls

    result = CompanySearchResult(
        company="Flipkart",
        portal_url="https://www.flipkartcareers.com/",
        jobs_found_count=2,
        jobs=[
            JobEvaluation(
                title="Generic URL Role",
                company="Flipkart",
                job_url="https://www.flipkartcareers.com",
                overall_rating=8.0,
            ),
            JobEvaluation(
                title="Direct Role",
                company="Flipkart",
                job_url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc",
                overall_rating=9.0,
            ),
        ],
    )
    monkeypatch.setattr(
        "job_matcher.matcher._resolve_grounding_redirect",
        lambda u: "https://boards.greenhouse.io/flipkart/jobs/12345" if "vertexaisearch" in u else u,
    )
    _clean_job_urls(result, "https://www.flipkartcareers.com/")
    assert result.jobs[0].job_url == "https://www.flipkartcareers.com/"
    assert result.jobs[1].job_url == "https://boards.greenhouse.io/flipkart/jobs/12345"
