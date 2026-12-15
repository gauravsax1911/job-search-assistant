"""Core job fetching, matching, and rating logic powered by Gemini."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Optional

import httpx
from google import genai
from google.genai import errors, types

from job_matcher.ats_fetcher import ATSJob, fetch_ats_jobs
from job_matcher.client import build_tools
from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompanyPortal,
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    UrlRetrievalInfo,
    WebSourceInfo,
)

SYSTEM_INSTRUCTION = (
    "You are an expert technical career advisor and job market analyst. "
    "Use the URL Context tool to inspect the provided company job portal URL directly, "
    "and use the Web Search tool to find the latest open roles, direct individual job posting URLs "
    "(including the specific job ID or slug on the company site or ATS like Greenhouse, Lever, "
    "SmartRecruiters, Workday, Ashby, etc.), and salary/compensation ranges. "
    "Never fabricate job postings or URLs. Always populate job_url with the most specific "
    "direct job posting URL found in your search or URL context results (or the company's ATS/careers URL if no deeper link exists). "
    "If a salary is not explicitly listed on a posting, mark listed_salary clearly as "
    "'Not listed' (or provide a clearly labeled market estimate) and set salary_match='unknown'. "
    "Be realistic and strict when scoring overall_rating from 1 to 10."
)

JSON_FALLBACK_SUFFIX = """
Return ONLY valid JSON matching this structure (no prose outside the JSON):
{
  "company": "<company name>",
  "portal_url": "<portal url>",
  "jobs_found_count": <integer>,
  "portal_notes": "<short notes on portal accessibility or findings>",
  "jobs": [
    {
      "title": "<job title>",
      "company": "<company name>",
      "job_url": "<direct job URL>",
      "location": "<city/country or Remote>",
      "remote_policy": "<Remote | Hybrid | Onsite | Unspecified>",
      "posted_date": "<date if stated else Unspecified>",
      "listed_salary": "<salary range or Not listed>",
      "salary_match": "<exceeds | meets | below | unknown>",
      "salary_assessment": "<explanation of salary alignment>",
      "overall_rating": <number between 1 and 10>,
      "verdict": "<strong_match | good_match | partial_match | weak_match>",
      "strengths": ["<point 1>", "<point 2>"],
      "gaps_or_risks": ["<point 1>"],
      "summary": "<1-2 sentence summary>"
    }
  ]
}
"""


def build_company_prompt(
    company: CompanyPortal,
    profile: CandidateProfile,
    custom_prompt: Optional[str] = None,
    ats_jobs: Optional[list[ATSJob]] = None,
) -> str:
    """Build the evaluation prompt for a single company and its job portal."""
    task_prompt = (custom_prompt or profile.prompt_template).strip()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    salary = profile.salary
    salary_line = (
        f"{salary.currency} {salary.minimum:,} minimum / {salary.target:,} target ({salary.period})"
    )
    if salary.compensation_notes:
        salary_line += f" — Notes: {salary.compensation_notes}"

    sections = [
        f"Today's Date (UTC): {today_str}",
        f"Company: {company.name}",
        f"Job Portal URL: {company.portal_url}",
    ]
    if company.notes:
        sections.append(f"Company Notes: {company.notes}")

    sections.extend(
        [
            "",
            "### Candidate Profile & Expectations",
            f"- Target Roles: {', '.join(profile.target_roles) or 'Any relevant role'}",
            f"- Experience: {profile.experience_years if profile.experience_years is not None else 'Not specified'} years",
            f"- Preferred Locations: {', '.join(profile.preferred_locations) or 'Flexible'}",
            f"- Remote Preference: {profile.remote_preference}",
            f"- Salary Expectations: {salary_line}",
            f"- Core Skills: {', '.join(profile.skills) or 'Not specified'}",
            f"- Nice-to-Have Skills: {', '.join(profile.nice_to_have) or 'None specified'}",
            f"- Dealbreakers: {', '.join(profile.dealbreakers) or 'None specified'}",
            f"- Max Matched Jobs to Return: {profile.max_jobs_per_company}",
            "",
            "### Your Task",
            task_prompt,
            "",
        ]
    )

    if ats_jobs:
        sections.append("### Verified Active Jobs from Company ATS (Preserve Exact job_url & posted_date)")
        for idx, job in enumerate(ats_jobs, start=1):
            dept = f" | Dept: {job.department}" if job.department else ""
            sections.append(
                f"{idx}. {job.title} | Location: {job.location} | Posted: {job.posted_date}{dept} | URL: {job.job_url}"
            )
        sections.extend(
            [
                "",
                "Instructions:",
                f"1. Select up to {profile.max_jobs_per_company} of the most relevant roles from the Verified Active Jobs list above.",
                "2. Copy each selected role's exact job_url and posted_date verbatim without modifying them.",
                "3. Evaluate each role against salary expectations, skills, location/remote fit, and dealbreakers, assigning overall_rating (1-10).",
            ]
        )
    else:
        sections.extend(
            [
                "Instructions:",
                f"1. Inspect {company.portal_url} with the URL Context tool.",
                f"2. Use Web Search (e.g. searching '{company.name} <role> careers' or ATS boards like Greenhouse, Lever, SmartRecruiters, Workday, Ashby) to find the exact individual job posting URLs with job IDs/slugs.",
                f"3. Select up to {profile.max_jobs_per_company} of the most relevant, currently open roles.",
                "4. Put ONLY the direct individual job posting URL (never the generic careers index page) in job_url; leave job_url empty if no direct posting URL is found.",
                "5. Evaluate each role against salary expectations, skills, location/remote fit, and dealbreakers, assigning overall_rating (1-10).",
            ]
        )
    return "\n".join(sections)


def extract_grounding_info(
    response: types.GenerateContentResponse,
) -> tuple[list[UrlRetrievalInfo], list[str], list[WebSourceInfo]]:
    """Extract URL retrieval statuses and web search grounding sources from a response."""
    retrieved_urls: list[UrlRetrievalInfo] = []
    web_search_queries: list[str] = []
    grounding_sources: list[WebSourceInfo] = []

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return retrieved_urls, web_search_queries, grounding_sources

    candidate = candidates[0]

    url_ctx_meta = getattr(candidate, "url_context_metadata", None)
    if url_ctx_meta and getattr(url_ctx_meta, "url_metadata", None):
        for entry in url_ctx_meta.url_metadata:
            status = getattr(entry, "url_retrieval_status", None)
            status_str = status.value if hasattr(status, "value") else str(status or "UNKNOWN")
            retrieved_urls.append(
                UrlRetrievalInfo(
                    retrieved_url=getattr(entry, "retrieved_url", "") or "",
                    status=status_str,
                )
            )

    grounding_meta = getattr(candidate, "grounding_metadata", None)
    if grounding_meta:
        queries = getattr(grounding_meta, "web_search_queries", None) or []
        web_search_queries = [str(q) for q in queries if q]

        chunks = getattr(grounding_meta, "grounding_chunks", None) or []
        seen_uris: set[str] = set()
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if not web:
                continue
            uri = getattr(web, "uri", "") or ""
            if uri and uri in seen_uris:
                continue
            if uri:
                seen_uris.add(uri)
            grounding_sources.append(
                WebSourceInfo(
                    title=getattr(web, "title", "") or "",
                    uri=uri,
                    domain=getattr(web, "domain", "") or "",
                )
            )

    return retrieved_urls, web_search_queries, grounding_sources


def parse_evaluation_response(
    response: types.GenerateContentResponse,
    company: CompanyPortal,
) -> CompanySearchResult:
    """Parse CompanySearchResult from response.parsed or raw JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, CompanySearchResult):
        return parsed
    if isinstance(parsed, dict):
        return CompanySearchResult.model_validate(parsed)

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ValueError("Model returned an empty response.")

    cleaned = _strip_json_fences(text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not locate JSON object in response: {text[:300]}")
        payload = json.loads(match.group(0))

    if isinstance(payload, dict):
        payload.setdefault("company", company.name)
        payload.setdefault("portal_url", str(company.portal_url))
    return CompanySearchResult.model_validate(payload)


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _resolve_grounding_redirect(url: str) -> str:
    """Unwrap Vertex AI grounding redirect URLs to their final destination URL."""
    cleaned = url.strip()
    if not cleaned.startswith("https://vertexaisearch.cloud.google.com/grounding-api-redirect/"):
        return cleaned
    try:
        with httpx.Client(follow_redirects=True, timeout=3.0) as http:
            resp = http.head(cleaned)
            return str(resp.url)
    except Exception:  # noqa: BLE001
        return cleaned


_ATS_DOMAINS = (
    "smartrecruiters.com",
    "greenhouse.io",
    "lever.co",
    "myworkdayjobs.com",
    "ashbyhq.com",
    "oraclecloud.com",
    "icims.com",
    "amazon.jobs",
    "metacareers.com",
    "google.com/about/careers",
)


def _clean_job_urls(
    result: CompanySearchResult,
    portal_url: str,
    grounding_sources: Optional[list[WebSourceInfo]] = None,
) -> None:
    """Resolve grounding redirects, match ATS grounding sources, or fall back to portal_url."""
    normalized_portal = portal_url.rstrip("/").lower()
    resolved_sources: list[tuple[str, str]] = []
    if grounding_sources:
        for src in grounding_sources:
            if not src.uri:
                continue
            dest = _resolve_grounding_redirect(src.uri)
            if dest.rstrip("/").lower() != normalized_portal:
                resolved_sources.append((src.title.lower(), dest))

    for job in result.jobs:
        if job.job_url:
            resolved = _resolve_grounding_redirect(job.job_url)
            job.job_url = "" if resolved.rstrip("/").lower() == normalized_portal else resolved

        if not job.job_url and resolved_sources:
            title_words = {w for w in re.findall(r"[a-z0-9]+", job.title.lower()) if len(w) > 2}
            best_url = ""
            best_score = 0
            for src_title, src_url in resolved_sources:
                url_lower = src_url.lower()
                src_words = set(re.findall(r"[a-z0-9]+", src_title)) | set(
                    re.findall(r"[a-z0-9]+", url_lower)
                )
                score = len(title_words & src_words)
                if any(dom in url_lower for dom in _ATS_DOMAINS):
                    score += 1
                if score > best_score:
                    best_score = score
                    best_url = src_url
            if best_score >= 1:
                job.job_url = best_url

        if not job.job_url:
            job.job_url = portal_url


def evaluate_company(
    client: genai.Client,
    settings: AppSettings,
    profile: CandidateProfile,
    company: CompanyPortal,
    custom_prompt: Optional[str] = None,
) -> CompanyRunReport:
    """Query Gemini with ATS pre-fetch (or UrlContext + WebSearch fallback) for one company."""
    ats_jobs = fetch_ats_jobs(company) if (company.ats_provider and company.ats_board) else []
    tools = [] if ats_jobs else build_tools(settings)
    prompt = build_company_prompt(
        company,
        profile,
        custom_prompt=custom_prompt,
        ats_jobs=ats_jobs or None,
    )

    try:
        response = _call_model_with_fallback(
            client=client,
            settings=settings,
            prompt=prompt,
            tools=tools,
        )
        retrieved_urls, search_queries, sources = extract_grounding_info(response)
        result = parse_evaluation_response(response, company)
        _clean_job_urls(result, str(company.portal_url), grounding_sources=sources)
        return CompanyRunReport(
            company=company.name,
            portal_url=str(company.portal_url),
            success=True,
            result=result,
            retrieved_urls=retrieved_urls,
            web_search_queries=search_queries,
            grounding_sources=sources,
            raw_text=getattr(response, "text", "") or "",
        )
    except Exception as exc:  # noqa: BLE001
        return CompanyRunReport(
            company=company.name,
            portal_url=str(company.portal_url),
            success=False,
            error=str(exc),
        )


def _call_model_with_fallback(
    client: genai.Client,
    settings: AppSettings,
    prompt: str,
    tools: list[types.Tool],
) -> types.GenerateContentResponse:
    """Invoke generate_content with structured schema, falling back to JSON prompt if rejected."""
    if settings.use_structured_output:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=settings.temperature,
            tools=tools or None,
            response_mime_type="application/json",
            response_schema=CompanySearchResult,
        )
        try:
            return client.models.generate_content(
                model=settings.model,
                contents=prompt,
                config=config,
            )
        except errors.ClientError as exc:
            # Some model/API combinations reject response_mime_type=application/json alongside grounding tools.
            if exc.code != 400:
                raise

    fallback_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=settings.temperature,
        tools=tools or None,
    )
    return client.models.generate_content(
        model=settings.model,
        contents=f"{prompt}\n\n{JSON_FALLBACK_SUFFIX}",
        config=fallback_config,
    )


def run_job_search(
    client: genai.Client,
    settings: AppSettings,
    profile: CandidateProfile,
    companies: list[CompanyPortal],
    custom_prompt: Optional[str] = None,
    max_workers: int = 3,
) -> FullRunReport:
    """Evaluate all target companies and return an aggregated FullRunReport."""
    reports_by_index: dict[int, CompanyRunReport] = {}

    if max_workers <= 1 or len(companies) <= 1:
        for idx, company in enumerate(companies):
            reports_by_index[idx] = evaluate_company(
                client=client,
                settings=settings,
                profile=profile,
                company=company,
                custom_prompt=custom_prompt,
            )
    else:
        workers = min(max_workers, len(companies))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_idx = {
                executor.submit(
                    evaluate_company,
                    client,
                    settings,
                    profile,
                    company,
                    custom_prompt,
                ): idx
                for idx, company in enumerate(companies)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                reports_by_index[idx] = future.result()

    ordered_reports = [reports_by_index[i] for i in range(len(companies))]
    return FullRunReport(
        generated_at=datetime.now(timezone.utc),
        model=settings.model,
        search_tool=settings.search_tool,
        use_enterprise=settings.use_enterprise,
        company_reports=ordered_reports,
    )
