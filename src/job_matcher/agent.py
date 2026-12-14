"""High-level JobSearchAgent orchestrating URL Context + Enterprise Web Search."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from job_matcher.client import build_tools, create_genai_client
from job_matcher.config import (
    generate_config_from_prompt,
    load_companies,
    load_profile,
    load_settings,
)
from job_matcher.matcher import build_company_prompt, evaluate_company, run_job_search
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    CompanyRunReport,
    FullRunReport,
)


class JobSearchAgent:
    """Agent wrapper that fetches, matches, and rates jobs across company portals."""

    def __init__(
        self,
        settings: AppSettings,
        profile: CandidateProfile,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.settings = settings
        self.profile = profile
        self._client = client

    @classmethod
    def from_configs(
        cls,
        profile_path: Path = Path("config/profile.yaml"),
        env_file: Optional[Path] = Path(".env"),
        use_structured_output: Optional[bool] = None,
    ) -> "JobSearchAgent":
        """Construct a JobSearchAgent from .env settings and profile YAML."""
        settings = load_settings(env_file)
        if use_structured_output is not None:
            settings.use_structured_output = use_structured_output
        profile = load_profile(profile_path)
        return cls(settings=settings, profile=profile)

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        env_file: Optional[Path] = Path(".env"),
        use_structured_output: Optional[bool] = None,
        client: Optional[genai.Client] = None,
    ) -> tuple["JobSearchAgent", list[CompanyPortal]]:
        """Construct a JobSearchAgent and optional companies list dynamically from a prompt."""
        settings = load_settings(env_file)
        if use_structured_output is not None:
            settings.use_structured_output = use_structured_output
        resolved_client = client or create_genai_client(settings)
        dynamic_cfg = generate_config_from_prompt(
            prompt=prompt,
            client=resolved_client,
            settings=settings,
        )
        return cls(settings=settings, profile=dynamic_cfg.profile, client=resolved_client), dynamic_cfg.companies

    @property
    def client(self) -> genai.Client:
        """Lazily initialize the underlying Google GenAI client."""
        if self._client is None:
            self._client = create_genai_client(self.settings)
        return self._client

    def tools(self) -> list[types.Tool]:
        """Return the configured Gemini tools (UrlContext + EnterpriseWebSearch/GoogleSearch)."""
        return build_tools(self.settings)

    def build_prompt(
        self,
        company: CompanyPortal,
        custom_prompt: Optional[str] = None,
    ) -> str:
        """Build the evaluation prompt for a single company."""
        return build_company_prompt(company, self.profile, custom_prompt=custom_prompt)

    def evaluate_one(
        self,
        company: CompanyPortal,
        custom_prompt: Optional[str] = None,
    ) -> CompanyRunReport:
        """Fetch and rate jobs for a single company portal."""
        return evaluate_company(
            client=self.client,
            settings=self.settings,
            profile=self.profile,
            company=company,
            custom_prompt=custom_prompt,
        )

    def run(
        self,
        companies: list[CompanyPortal],
        custom_prompt: Optional[str] = None,
        max_workers: int = 3,
    ) -> FullRunReport:
        """Run the job search and rating pipeline across all provided companies."""
        return run_job_search(
            client=self.client,
            settings=self.settings,
            profile=self.profile,
            companies=companies,
            custom_prompt=custom_prompt,
            max_workers=max_workers,
        )

    def run_from_file(
        self,
        companies_path: Path = Path("config/companies.yaml"),
        only_companies: Optional[list[str]] = None,
        custom_prompt: Optional[str] = None,
        max_workers: int = 3,
    ) -> FullRunReport:
        """Load enabled companies from YAML and run the job search pipeline."""
        companies = load_companies(companies_path, only_names=only_companies)
        return self.run(
            companies=companies,
            custom_prompt=custom_prompt,
            max_workers=max_workers,
        )
