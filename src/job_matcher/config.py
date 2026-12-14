"""Configuration loading from .env and YAML files."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from job_matcher.models import (
    AppSettings,
    CandidateProfile,
    CompaniesConfig,
    CompanyPortal,
    DynamicSearchConfig,
)

PROMPT_CONFIG_SYSTEM_INSTRUCTION = (
    "You convert a user's natural-language job search request into a structured "
    "candidate profile and optional list of target companies with their official "
    "careers/job portal URLs. Always provide realistic defaults for any omitted fields "
    "(for example, minimum and target salary >= 0, currency, and a clear prompt_template). "
    "Only include companies with valid https:// career portal URLs if the user mentions "
    "specific companies or asks for target companies; otherwise return an empty companies list."
)


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_yaml_file(path: Path) -> dict:
    """Read and parse a YAML file into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {path}")
    return data


def load_profile(path: Path) -> CandidateProfile:
    """Load and validate candidate profile from YAML."""
    data = load_yaml_file(path)
    return CandidateProfile.model_validate(data)


def filter_companies(
    companies: list[CompanyPortal],
    only_names: Optional[list[str]] = None,
) -> list[CompanyPortal]:
    """Filter companies to enabled entries and optional case-insensitive name matches."""
    filtered = [c for c in companies if c.enabled]
    if only_names:
        targets = {name.strip().lower() for name in only_names if name.strip()}
        filtered = [c for c in filtered if c.name.lower() in targets]
    return filtered


def load_companies(path: Path, only_names: Optional[list[str]] = None) -> list[CompanyPortal]:
    """Load target companies from YAML, filtering to enabled and optional name matches."""
    data = load_yaml_file(path)
    config = CompaniesConfig.model_validate(data)
    return filter_companies(config.companies, only_names=only_names)


def generate_config_from_prompt(
    prompt: str,
    client: genai.Client,
    settings: AppSettings,
) -> DynamicSearchConfig:
    """Use Gemini to dynamically populate CandidateProfile and CompanyPortal list from a prompt."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ValueError("Prompt cannot be empty when generating dynamic configuration.")

    if settings.use_structured_output:
        config = types.GenerateContentConfig(
            system_instruction=PROMPT_CONFIG_SYSTEM_INSTRUCTION,
            temperature=settings.temperature,
            response_mime_type="application/json",
            response_schema=DynamicSearchConfig,
        )
        try:
            response = client.models.generate_content(
                model=settings.model,
                contents=cleaned_prompt,
                config=config,
            )
            return _parse_dynamic_config_response(response)
        except errors.ClientError as exc:
            if exc.code != 400:
                raise

    fallback_prompt = (
        f"{cleaned_prompt}\n\n"
        "Return ONLY valid JSON matching DynamicSearchConfig with top-level keys "
        '"profile" (CandidateProfile) and "companies" (list of {name, portal_url, enabled, notes}).'
    )
    fallback_config = types.GenerateContentConfig(
        system_instruction=PROMPT_CONFIG_SYSTEM_INSTRUCTION,
        temperature=settings.temperature,
    )
    response = client.models.generate_content(
        model=settings.model,
        contents=fallback_prompt,
        config=fallback_config,
    )
    return _parse_dynamic_config_response(response)


def _parse_dynamic_config_response(
    response: types.GenerateContentResponse,
) -> DynamicSearchConfig:
    """Parse DynamicSearchConfig from response.parsed or raw JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, DynamicSearchConfig):
        return parsed
    if isinstance(parsed, dict):
        return DynamicSearchConfig.model_validate(parsed)

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ValueError("Model returned an empty response while generating config.")

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not locate JSON object in config response: {text[:300]}")
        payload = json.loads(match.group(0))

    return DynamicSearchConfig.model_validate(payload)


def load_settings(env_file: Optional[Path] = None) -> AppSettings:
    """Load AppSettings from environment variables (and optional .env file)."""
    if env_file is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    raw_search_tool = os.getenv("GEMINI_SEARCH_TOOL", "enterprise_web_search").strip()
    default_enterprise = raw_search_tool == "enterprise_web_search"

    env_enterprise = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE")
    if env_enterprise is None:
        env_enterprise = os.getenv("GOOGLE_GENAI_USE_VERTEXAI")

    use_enterprise = _parse_bool(env_enterprise, default=default_enterprise)

    exclude_domains_raw = os.getenv("ENTERPRISE_SEARCH_EXCLUDE_DOMAINS", "")
    exclude_domains = [d.strip() for d in exclude_domains_raw.split(",") if d.strip()]

    temperature_raw = os.getenv("GEMINI_TEMPERATURE", "0.2")
    structured_raw = os.getenv("GEMINI_STRUCTURED_OUTPUT", "true")

    return AppSettings(
        use_enterprise=use_enterprise,
        project=os.getenv("GOOGLE_CLOUD_PROJECT") or None,
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip() or "global",
        api_key=os.getenv("GEMINI_API_KEY") or None,
        api_version=os.getenv("GEMINI_API_VERSION") or None,
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        search_tool=raw_search_tool,  # type: ignore[arg-type]
        exclude_domains=exclude_domains,
        blocking_confidence=os.getenv("ENTERPRISE_SEARCH_BLOCKING_CONFIDENCE") or None,
        temperature=float(temperature_raw),
        use_structured_output=_parse_bool(structured_raw, default=True),
    )
