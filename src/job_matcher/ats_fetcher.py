"""Direct public ATS job-board fetchers (Greenhouse, Lever, SmartRecruiters, Ashby)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx
from pydantic import BaseModel

from job_matcher.models import CompanyPortal

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JobSearchAssistant/1.0",
    "Accept": "application/json",
}

INDIA_LOCATION_KEYWORDS = (
    "india",
    "bengaluru",
    "bangalore",
    "pune",
    "hyderabad",
    "delhi",
    "gurugram",
    "gurgaon",
    "noida",
    "chennai",
    "mumbai",
    "remote",
)


class ATSJob(BaseModel):
    """Normalized job opening fetched directly from an ATS API."""

    title: str
    location: str = "Unspecified"
    job_url: str
    posted_date: str = "Unspecified"
    department: str = ""


def _parse_iso_dt(raw: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or epoch-ms integer into an aware UTC datetime."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        ts = raw / 1000.0 if raw > 1e11 else float(raw)
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    text = str(raw).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _within_days(dt: Optional[datetime], max_age_days: int) -> bool:
    if dt is None or max_age_days <= 0:
        return True
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    return dt >= cutoff


def _matches_location(location: str, keywords: tuple[str, ...]) -> bool:
    if not keywords:
        return True
    loc_lower = location.lower()
    return any(kw in loc_lower for kw in keywords)


def _parse_greenhouse(payload: dict[str, Any]) -> list[tuple[ATSJob, Optional[datetime]]]:
    items: list[tuple[ATSJob, Optional[datetime]]] = []
    for job in payload.get("jobs", []):
        url = str(job.get("absolute_url", "")).strip()
        title = str(job.get("title", "")).strip()
        if not url or not title:
            continue
        loc = str((job.get("location") or {}).get("name", "Unspecified")).strip()
        dt = _parse_iso_dt(job.get("updated_at") or job.get("first_published"))
        depts = [str(d.get("name", "")) for d in job.get("departments", []) if d.get("name")]
        items.append(
            (
                ATSJob(
                    title=title,
                    location=loc or "Unspecified",
                    job_url=url,
                    posted_date=dt.strftime("%Y-%m-%d") if dt else "Unspecified",
                    department=", ".join(depts),
                ),
                dt,
            )
        )
    return items


def _parse_lever(payload: Any) -> list[tuple[ATSJob, Optional[datetime]]]:
    if not isinstance(payload, list):
        return []
    items: list[tuple[ATSJob, Optional[datetime]]] = []
    for job in payload:
        url = str(job.get("hostedUrl", "")).strip()
        title = str(job.get("text", "")).strip()
        if not url or not title:
            continue
        cats = job.get("categories") or {}
        loc = str(cats.get("location", "Unspecified")).strip()
        dt = _parse_iso_dt(job.get("createdAt"))
        items.append(
            (
                ATSJob(
                    title=title,
                    location=loc or "Unspecified",
                    job_url=url,
                    posted_date=dt.strftime("%Y-%m-%d") if dt else "Unspecified",
                    department=str(cats.get("team", "") or cats.get("department", "")),
                ),
                dt,
            )
        )
    return items


def _parse_smartrecruiters(
    payload: dict[str, Any],
    board: str,
) -> list[tuple[ATSJob, Optional[datetime]]]:
    items: list[tuple[ATSJob, Optional[datetime]]] = []
    for job in payload.get("content", []):
        job_id = str(job.get("id", "")).strip()
        title = str(job.get("name", "")).strip()
        if not job_id or not title:
            continue
        url = f"https://jobs.smartrecruiters.com/{board}/{job_id}"
        loc_obj = job.get("location") or {}
        parts = [loc_obj.get("city"), loc_obj.get("region"), loc_obj.get("country")]
        loc = ", ".join(str(p).strip() for p in parts if p) or "Unspecified"
        if loc_obj.get("remote"):
            loc = f"{loc} (Remote)" if loc != "Unspecified" else "Remote"
        dt = _parse_iso_dt(job.get("releasedDate"))
        dept = str((job.get("department") or {}).get("label", ""))
        items.append(
            (
                ATSJob(
                    title=title,
                    location=loc,
                    job_url=url,
                    posted_date=dt.strftime("%Y-%m-%d") if dt else "Unspecified",
                    department=dept,
                ),
                dt,
            )
        )
    return items


def _parse_ashby(payload: dict[str, Any]) -> list[tuple[ATSJob, Optional[datetime]]]:
    items: list[tuple[ATSJob, Optional[datetime]]] = []
    for job in payload.get("jobs", []):
        url = str(job.get("jobUrl") or job.get("applyUrl") or "").strip()
        title = str(job.get("title", "")).strip()
        if not url or not title:
            continue
        loc = str(job.get("location", "Unspecified")).strip()
        dt = _parse_iso_dt(job.get("publishedAt"))
        items.append(
            (
                ATSJob(
                    title=title,
                    location=loc or "Unspecified",
                    job_url=url,
                    posted_date=dt.strftime("%Y-%m-%d") if dt else "Unspecified",
                    department=str(job.get("department", "")),
                ),
                dt,
            )
        )
    return items


def fetch_ats_jobs(
    company: CompanyPortal,
    max_age_days: int = 7,
    location_keywords: tuple[str, ...] = INDIA_LOCATION_KEYWORDS,
    limit: int = 30,
    http_client: Optional[httpx.Client] = None,
) -> list[ATSJob]:
    """Fetch and filter active jobs directly from a company's public ATS API."""
    if not company.ats_provider or not company.ats_board:
        return []

    board = company.ats_board.strip()
    provider = company.ats_provider
    url_map = {
        "greenhouse": f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs",
        "lever": f"https://api.lever.co/v0/postings/{board}?mode=json",
        "smartrecruiters": f"https://api.smartrecruiters.com/v1/companies/{board}/postings?limit=100",
        "ashby": f"https://api.ashbyhq.com/posting-api/job-board/{board}",
    }
    endpoint = url_map[provider]

    try:
        if http_client is not None:
            resp = http_client.get(endpoint, headers=DEFAULT_HEADERS, timeout=10.0)
        else:
            with httpx.Client(headers=DEFAULT_HEADERS, timeout=10.0) as client:
                resp = client.get(endpoint)
        resp.raise_for_status()
        data = resp.json()
    except Exception:  # noqa: BLE001
        return []

    if provider == "greenhouse":
        raw_items = _parse_greenhouse(data)
    elif provider == "lever":
        raw_items = _parse_lever(data)
    elif provider == "smartrecruiters":
        raw_items = _parse_smartrecruiters(data, board)
    else:
        raw_items = _parse_ashby(data)

    filtered = [
        job
        for job, dt in raw_items
        if _within_days(dt, max_age_days) and _matches_location(job.location, location_keywords)
    ]
    return filtered[:limit]
