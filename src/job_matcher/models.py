"""Pydantic data models for configuration, Gemini structured outputs, and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, HttpUrl


class SalaryExpectation(BaseModel):
    """Candidate's target compensation range and currency."""

    minimum: int = Field(..., ge=0, description="Minimum acceptable compensation.")
    target: int = Field(..., ge=0, description="Ideal target compensation.")
    currency: str = Field(default="USD", description="Currency code, e.g. USD, INR, EUR.")
    period: Literal["annual", "monthly", "hourly"] = Field(default="annual")
    compensation_notes: str = Field(
        default="",
        description="Additional notes such as equity, bonus, or total comp expectations.",
    )


class CandidateProfile(BaseModel):
    """Candidate preferences, skills, salary expectations, and evaluation prompt."""

    target_roles: list[str] = Field(default_factory=list)
    experience_years: Optional[float] = Field(default=None, ge=0)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_preference: Literal["remote_only", "hybrid", "onsite", "flexible"] = "flexible"
    salary: SalaryExpectation
    skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)
    max_jobs_per_company: int = Field(default=5, ge=1, le=25)
    prompt_template: str = Field(
        default=(
            "Fetch the latest open roles from this company's job portal and search for recent "
            "listings if the portal uses pagination or external ATS links. Match each relevant "
            "job against my target roles, skills, location/remote preferences, and salary "
            "expectations. Give every matched role an honest rating from 1 to 10."
        ),
        description="Task prompt guiding how Gemini fetches and evaluates jobs.",
    )


class CompanyPortal(BaseModel):
    """A target company and its careers/job portal URL."""

    name: str = Field(..., min_length=1)
    portal_url: HttpUrl
    enabled: bool = Field(default=True)
    notes: str = Field(default="")
    ats_provider: Optional[Literal["greenhouse", "lever", "smartrecruiters", "ashby"]] = None
    ats_board: Optional[str] = None


class CompaniesConfig(BaseModel):
    """Root schema for companies YAML file."""

    companies: list[CompanyPortal] = Field(default_factory=list)


class DynamicSearchConfig(BaseModel):
    """Dynamically generated candidate profile and target companies from a user prompt."""

    profile: CandidateProfile
    companies: list[CompanyPortal] = Field(default_factory=list)


class AppSettings(BaseModel):
    """Runtime settings for Google GenAI / Vertex AI client and search tools."""

    use_enterprise: bool = Field(
        default=True,
        description="Use Vertex AI / Gemini Enterprise endpoints (required for enterprise_web_search).",
    )
    project: Optional[str] = Field(default=None, description="Google Cloud project ID.")
    location: str = Field(default="global", description="Google Cloud location, e.g. global or us-central1.")
    api_key: Optional[str] = Field(default=None, description="Optional Gemini API key (non-enterprise mode).")
    api_version: Optional[str] = Field(default=None, description="Optional HTTP API version override (e.g. v1beta1).")
    model: str = Field(default="gemini-2.5-flash", description="Gemini model ID.")
    search_tool: Literal["enterprise_web_search", "google_search"] = Field(
        default="enterprise_web_search",
        description="Web grounding tool to pair with url_context.",
    )
    exclude_domains: list[str] = Field(
        default_factory=list,
        description="Domains to exclude from EnterpriseWebSearch results (up to 2000).",
    )
    blocking_confidence: Optional[str] = Field(
        default=None,
        description="Optional PhishBlockThreshold enum value for EnterpriseWebSearch.",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    use_structured_output: bool = Field(
        default=True,
        description="Request structured JSON matching CompanySearchResult schema.",
    )


class JobEvaluation(BaseModel):
    """Evaluated job opening returned by Gemini."""

    title: str = Field(..., description="Job title.")
    company: str = Field(..., description="Company name.")
    job_url: str = Field(default="", description="Direct URL to the job posting if found.")
    location: str = Field(default="Unspecified", description="Job location.")
    remote_policy: str = Field(default="Unspecified", description="Remote / hybrid / onsite policy.")
    posted_date: str = Field(default="Unspecified", description="Posted or updated date if stated.")
    listed_salary: str = Field(
        default="Not listed",
        description="Salary range stated in posting, or market estimate clearly labeled as estimate.",
    )
    salary_match: Literal["exceeds", "meets", "below", "unknown"] = Field(
        default="unknown",
        description="Whether the role meets the candidate's salary expectations.",
    )
    salary_assessment: str = Field(default="", description="Brief explanation of salary alignment.")
    overall_rating: float = Field(..., ge=1.0, le=10.0, description="Overall fit rating from 1 to 10.")
    verdict: Literal["strong_match", "good_match", "partial_match", "weak_match"] = Field(
        default="partial_match"
    )
    strengths: list[str] = Field(default_factory=list, description="Reasons this role fits well.")
    gaps_or_risks: list[str] = Field(default_factory=list, description="Missing requirements or concerns.")
    summary: str = Field(default="", description="Concise 1-2 sentence takeaway.")


class CompanySearchResult(BaseModel):
    """Structured output schema expected from Gemini for a single company."""

    company: str
    portal_url: str
    jobs_found_count: int = Field(default=0, ge=0)
    jobs: list[JobEvaluation] = Field(default_factory=list)
    portal_notes: str = Field(
        default="",
        description="Notes about portal accessibility, pagination, or lack of salary transparency.",
    )


class UrlRetrievalInfo(BaseModel):
    """Audit record from Gemini's url_context_metadata."""

    retrieved_url: str
    status: str


class WebSourceInfo(BaseModel):
    """Audit record from Gemini's grounding_metadata."""

    title: str = ""
    uri: str = ""
    domain: str = ""


class CompanyRunReport(BaseModel):
    """Full execution outcome for one company, including grounding audit metadata."""

    company: str
    portal_url: str
    success: bool = True
    error: Optional[str] = None
    result: Optional[CompanySearchResult] = None
    retrieved_urls: list[UrlRetrievalInfo] = Field(default_factory=list)
    web_search_queries: list[str] = Field(default_factory=list)
    grounding_sources: list[WebSourceInfo] = Field(default_factory=list)
    raw_text: str = ""


class FullRunReport(BaseModel):
    """Aggregated report across all queried companies."""

    generated_at: datetime
    model: str
    search_tool: str
    use_enterprise: bool
    company_reports: list[CompanyRunReport] = Field(default_factory=list)

    def all_jobs_sorted(self, min_rating: float = 0.0) -> list[JobEvaluation]:
        """Return all matched jobs filtered by min_rating and sorted highest-rated first."""
        jobs: list[JobEvaluation] = []
        for report in self.company_reports:
            if report.result:
                for job in report.result.jobs:
                    if job.overall_rating >= min_rating:
                        jobs.append(job)
        return sorted(jobs, key=lambda j: j.overall_rating, reverse=True)
