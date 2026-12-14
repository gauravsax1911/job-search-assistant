"""Google GenAI client and tool configuration (URL Context + Enterprise Web Search)."""

from __future__ import annotations

from google import genai
from google.genai import types

from job_matcher.models import AppSettings


def create_genai_client(settings: AppSettings) -> genai.Client:
    """Create a configured google-genai Client for Vertex AI Enterprise or API-key usage."""
    http_options = (
        types.HttpOptions(api_version=settings.api_version)
        if settings.api_version
        else None
    )

    if settings.use_enterprise:
        if settings.api_key and not settings.project:
            return genai.Client(
                enterprise=True,
                api_key=settings.api_key,
                http_options=http_options,
            )
        if not settings.project:
            raise ValueError(
                "Either GOOGLE_CLOUD_PROJECT (with ADC) or GEMINI_API_KEY (Vertex AI API key) "
                "must be set when enterprise/Vertex AI mode is enabled."
            )
        return genai.Client(
            enterprise=True,
            project=settings.project,
            location=settings.location,
            http_options=http_options,
        )

    if not settings.api_key:
        raise ValueError(
            "GEMINI_API_KEY must be set when enterprise mode is disabled."
        )
    return genai.Client(
        enterprise=False,
        api_key=settings.api_key,
        http_options=http_options,
    )


def build_tools(settings: AppSettings) -> list[types.Tool]:
    """Build the Gemini tool list combining UrlContext with EnterpriseWebSearch (or GoogleSearch)."""
    tools: list[types.Tool] = [
        types.Tool(url_context=types.UrlContext()),
    ]

    if settings.search_tool == "enterprise_web_search":
        if not settings.use_enterprise:
            raise ValueError(
                "enterprise_web_search requires enterprise/Vertex AI mode "
                "(set GOOGLE_GENAI_USE_ENTERPRISE=true and GOOGLE_CLOUD_PROJECT)."
            )
        blocking = (
            types.PhishBlockThreshold(settings.blocking_confidence)
            if settings.blocking_confidence
            else None
        )
        enterprise_search = types.EnterpriseWebSearch(
            exclude_domains=settings.exclude_domains or None,
            blocking_confidence=blocking,
        )
        tools.append(types.Tool(enterprise_web_search=enterprise_search))
    else:
        tools.append(types.Tool(google_search=types.GoogleSearch()))

    return tools
