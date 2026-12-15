"""Persistent tracker for jobs the candidate has already applied to."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from job_matcher.models import FullRunReport, JobEvaluation

DEFAULT_APPLIED_PATH = Path("data/applied_jobs.json")


class AppliedJobRecord(BaseModel):
    """A single job application recorded by the user."""

    job_key: str
    company: str
    title: str
    job_url: str = ""
    applied_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""


def normalize_text(value: str) -> str:
    """Normalize company/title strings for duplicate detection."""
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_url(url: str) -> str:
    """Normalize a job URL for matching."""
    return url.strip().rstrip("/").lower()


def make_job_key(company: str, title: str, job_url: str = "") -> str:
    """Build a stable key from URL (if present) or normalized company + title."""
    clean_url = normalize_url(job_url)
    if clean_url:
        return f"url:{clean_url}"
    return f"role:{normalize_text(company)}::{normalize_text(title)}"


class AppliedJobsTracker:
    """JSON-backed store of applied jobs with lookup and filtering helpers."""

    def __init__(self, path: Path = DEFAULT_APPLIED_PATH) -> None:
        self.path = path

    def load(self) -> list[AppliedJobRecord]:
        """Load all recorded applied jobs from disk."""
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [AppliedJobRecord.model_validate(item) for item in data]

    def save(self, records: list[AppliedJobRecord]) -> None:
        """Persist applied job records to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.model_dump(mode="json") for r in records]
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def is_applied(
        self,
        company: str,
        title: str,
        job_url: str = "",
        records: Optional[list[AppliedJobRecord]] = None,
    ) -> bool:
        """Return True if the job matches an existing applied record by URL or company+title."""
        items = records if records is not None else self.load()
        target_url = normalize_url(job_url)
        target_role = (normalize_text(company), normalize_text(title))

        for rec in items:
            if target_url and normalize_url(rec.job_url) == target_url:
                return True
            if (normalize_text(rec.company), normalize_text(rec.title)) == target_role:
                return True
        return False

    def mark_applied(
        self,
        company: str,
        title: str,
        job_url: str = "",
        notes: str = "",
    ) -> AppliedJobRecord:
        """Record a job as applied (idempotent if already tracked)."""
        records = self.load()
        key = make_job_key(company, title, job_url)
        if self.is_applied(company, title, job_url, records=records):
            for rec in records:
                if rec.job_key == key or (
                    normalize_text(rec.company) == normalize_text(company)
                    and normalize_text(rec.title) == normalize_text(title)
                ):
                    return rec

        record = AppliedJobRecord(
            job_key=key,
            company=company.strip(),
            title=title.strip(),
            job_url=job_url.strip(),
            notes=notes.strip(),
        )
        records.insert(0, record)
        self.save(records)
        return record

    def remove(self, job_key: str) -> bool:
        """Remove an applied job record by its job_key. Returns True if removed."""
        records = self.load()
        remaining = [r for r in records if r.job_key != job_key]
        if len(remaining) == len(records):
            return False
        self.save(remaining)
        return True

    def filter_report(self, report: FullRunReport) -> int:
        """Remove already-applied jobs from a FullRunReport in place; returns skipped count."""
        records = self.load()
        if not records:
            return 0

        skipped = 0
        for comp_report in report.company_reports:
            if not comp_report.result:
                continue
            kept: list[JobEvaluation] = []
            for job in comp_report.result.jobs:
                if self.is_applied(job.company, job.title, job.job_url, records=records):
                    skipped += 1
                else:
                    kept.append(job)
            comp_report.result.jobs = kept
            comp_report.result.jobs_found_count = len(kept)
        return skipped
