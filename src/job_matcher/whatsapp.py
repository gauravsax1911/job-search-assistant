"""FastAPI webhook server for Meta WhatsApp Cloud API integration."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from job_matcher.agent import JobSearchAgent
from job_matcher.config import filter_companies, load_companies
from job_matcher.models import FullRunReport

logger = logging.getLogger(__name__)

HELP_TEXT = (
    "*Job Search Assistant*\n"
    "Send me any job search prompt and I'll find & rate matching roles:\n"
    '• Example: _"Java/Spring Boot SDE-2, 3.5 yrs exp in Bengaluru, 25-35 LPA, check Razorpay and Flipkart"_\n'
    '• Or send *"run"* to use your saved `config/profile.yaml` & `config/companies.yaml`\n'
    '• Or send *"run Razorpay, Swiggy"* to run specific saved companies.'
)


class WhatsAppSettings(BaseModel):
    """Runtime settings for Meta WhatsApp Cloud API."""

    verify_token: str = Field(default="")
    access_token: str = Field(default="")
    phone_number_id: str = Field(default="")
    graph_api_version: str = Field(default="v21.0")
    allowed_numbers: set[str] = Field(default_factory=set)
    min_rating: float = Field(default=6.0, ge=0.0, le=10.0)
    profile_path: Path = Field(default=Path("config/profile.yaml"))
    companies_path: Path = Field(default=Path("config/companies.yaml"))
    env_file: Path = Field(default=Path(".env"))


def load_whatsapp_settings(env_file: Optional[Path] = Path(".env")) -> WhatsAppSettings:
    """Load WhatsApp Cloud API settings from environment variables."""
    if env_file is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    raw_allowed = os.getenv("WHATSAPP_ALLOWED_NUMBERS", "")
    allowed = {
        _normalize_phone(n) for n in raw_allowed.split(",") if _normalize_phone(n)
    }

    return WhatsAppSettings(
        verify_token=os.getenv("WHATSAPP_VERIFY_TOKEN", "").strip(),
        access_token=os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip(),
        phone_number_id=os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip(),
        graph_api_version=os.getenv("WHATSAPP_GRAPH_API_VERSION", "v21.0").strip() or "v21.0",
        allowed_numbers=allowed,
        min_rating=float(os.getenv("WHATSAPP_MIN_RATING", "6.0")),
        env_file=env_file or Path(".env"),
    )


def _normalize_phone(phone: str) -> str:
    """Normalize phone numbers to digits-only for reliable allowlist matching."""
    return "".join(ch for ch in phone if ch.isdigit())


def chunk_whatsapp_message(text: str, max_length: int = 4000) -> list[str]:
    """Split a long message on line boundaries so each chunk fits WhatsApp's 4096-char limit."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_length:
        return [stripped]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in stripped.splitlines():
        addition = len(line) + (1 if current_lines else 0)
        if current_len + addition <= max_length:
            current_lines.append(line)
            current_len += addition
            continue

        if current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = []
            current_len = 0

        # Handle single lines longer than max_length
        while len(line) > max_length:
            chunks.append(line[:max_length])
            line = line[max_length:]
        if line:
            current_lines = [line]
            current_len = len(line)

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def format_report_for_whatsapp(
    report: FullRunReport,
    min_rating: float = 0.0,
    max_jobs: int = 8,
) -> str:
    """Format a FullRunReport into concise, WhatsApp-friendly markdown text."""
    jobs = report.all_jobs_sorted(min_rating=min_rating)[:max_jobs]
    failed = [r for r in report.company_reports if not r.success]

    if not jobs:
        lines = [f"No jobs matched with rating >= {min_rating:.1f}."]
        if failed:
            lines.append(
                "Failed portals: " + ", ".join(f"{r.company} ({r.error})" for r in failed)
            )
        return "\n".join(lines)

    lines = [f"*Top {len(jobs)} Job Match(es)* (rating >= {min_rating:.1f}):", ""]
    for idx, job in enumerate(jobs, start=1):
        lines.append(f"{idx}. *{job.title}* — {job.company} (*{job.overall_rating:.1f}/10*)")
        lines.append(f"   • Location: {job.location} ({job.remote_policy})")
        lines.append(f"   • Salary: {job.listed_salary} ({job.salary_match})")
        if job.posted_date and job.posted_date != "Unspecified":
            lines.append(f"   • Posted: {job.posted_date}")
        if job.summary:
            lines.append(f"   • {job.summary}")
        if job.job_url:
            lines.append(f"   • Apply: {job.job_url}")
        lines.append("")

    if failed:
        lines.append("Skipped/Failed: " + ", ".join(r.company for r in failed))
    return "\n".join(lines).strip()


def send_whatsapp_message(
    to: str,
    text: str,
    settings: WhatsAppSettings,
    http_client: Optional[httpx.Client] = None,
) -> None:
    """Send a text message (chunked if needed) via Meta WhatsApp Cloud API."""
    if not settings.access_token or not settings.phone_number_id:
        raise ValueError("WHATSAPP_ACCESS_TOKEN and WHATSAPP_PHONE_NUMBER_ID must be configured.")

    url = (
        f"https://graph.facebook.com/{settings.graph_api_version}/"
        f"{settings.phone_number_id}/messages"
    )
    headers = {
        "Authorization": f"Bearer {settings.access_token}",
        "Content-Type": "application/json",
    }

    chunks = chunk_whatsapp_message(text)
    if not chunks:
        return

    def _post_all(client: httpx.Client) -> None:
        for chunk in chunks:
            payload = {
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"preview_url": True, "body": chunk},
            }
            resp = client.post(url, headers=headers, json=payload, timeout=30.0)
            resp.raise_for_status()

    if http_client is not None:
        _post_all(http_client)
    else:
        with httpx.Client() as client:
            _post_all(client)


def extract_incoming_text_messages(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (sender_wa_id, text_body) pairs from a Meta Cloud API webhook payload."""
    extracted: list[tuple[str, str]] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                if msg.get("type") != "text":
                    continue
                sender = str(msg.get("from", "")).strip()
                body = str((msg.get("text") or {}).get("body", "")).strip()
                if sender and body:
                    extracted.append((sender, body))
    return extracted


def handle_user_message(
    sender: str,
    text: str,
    settings: WhatsAppSettings,
    http_client: Optional[httpx.Client] = None,
) -> None:
    """Process a WhatsApp command or dynamic job-search prompt and reply to the sender."""
    cleaned = text.strip()
    lower = cleaned.lower()

    if lower in {"help", "/help", "hi", "hello", "start", "/start"}:
        send_whatsapp_message(sender, HELP_TEXT, settings, http_client=http_client)
        return

    send_whatsapp_message(
        sender,
        "Searching job portals for you... This usually takes 15-30 seconds.",
        settings,
        http_client=http_client,
    )

    try:
        if lower == "run" or lower.startswith("run "):
            only_raw = cleaned[3:].strip()
            only_names = [n.strip() for n in only_raw.split(",") if n.strip()] if only_raw else None
            agent = JobSearchAgent.from_configs(
                profile_path=settings.profile_path,
                env_file=settings.env_file,
            )
            companies = load_companies(settings.companies_path, only_names=only_names)
        else:
            agent, generated_companies = JobSearchAgent.from_prompt(
                prompt=cleaned,
                env_file=settings.env_file,
            )
            if generated_companies:
                companies = filter_companies(generated_companies)
            else:
                companies = load_companies(settings.companies_path)

        if not companies:
            send_whatsapp_message(
                sender,
                "No enabled companies matched your request.",
                settings,
                http_client=http_client,
            )
            return

        report = agent.run(companies=companies)
        reply = format_report_for_whatsapp(report, min_rating=settings.min_rating)
        send_whatsapp_message(sender, reply, settings, http_client=http_client)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed handling WhatsApp job search for %s", sender)
        send_whatsapp_message(
            sender,
            f"Sorry, something went wrong while searching: {exc}",
            settings,
            http_client=http_client,
        )


def create_app(settings: Optional[WhatsAppSettings] = None) -> FastAPI:
    """Create the FastAPI application for the Meta WhatsApp Cloud API webhook."""
    resolved_settings = settings or load_whatsapp_settings()
    fastapi_app = FastAPI(title="Job Search Assistant WhatsApp Bot", version="0.1.0")

    @fastapi_app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.get("/webhook")
    def verify_webhook(
        hub_mode: str = Query(default="", alias="hub.mode"),
        hub_verify_token: str = Query(default="", alias="hub.verify_token"),
        hub_challenge: str = Query(default="", alias="hub.challenge"),
    ) -> Response:
        if (
            hub_mode == "subscribe"
            and resolved_settings.verify_token
            and hub_verify_token == resolved_settings.verify_token
        ):
            return Response(content=hub_challenge, media_type="text/plain", status_code=200)
        raise HTTPException(status_code=403, detail="Webhook verification failed.")

    @fastapi_app.post("/webhook")
    async def receive_webhook(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> dict[str, str]:
        payload = await request.json()
        for sender, body in extract_incoming_text_messages(payload):
            if resolved_settings.allowed_numbers:
                if _normalize_phone(sender) not in resolved_settings.allowed_numbers:
                    logger.warning("Ignored message from unauthorized number: %s", sender)
                    continue
            background_tasks.add_task(handle_user_message, sender, body, resolved_settings)
        return {"status": "accepted"}

    return fastapi_app


app = create_app()
