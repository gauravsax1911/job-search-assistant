"""Unit tests for the Meta WhatsApp Cloud API webhook and message formatting."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from job_matcher.models import (
    CompanyPortal,
    CompanyRunReport,
    CompanySearchResult,
    FullRunReport,
    JobEvaluation,
)
from job_matcher.whatsapp import (
    WhatsAppSettings,
    chunk_whatsapp_message,
    create_app,
    extract_incoming_text_messages,
    format_report_for_whatsapp,
    handle_user_message,
)


def test_webhook_verification() -> None:
    settings = WhatsAppSettings(verify_token="secret-token")
    client = TestClient(create_app(settings))

    ok = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "secret-token",
            "hub.challenge": "123456",
        },
    )
    assert ok.status_code == 200
    assert ok.text == "123456"

    bad = client.get(
        "/webhook",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "wrong-token",
            "hub.challenge": "123456",
        },
    )
    assert bad.status_code == 403


def test_extract_incoming_text_messages() -> None:
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": "919548082392",
                                    "type": "text",
                                    "text": {"body": "run Razorpay"},
                                },
                                {
                                    "from": "919548082392",
                                    "type": "image",
                                },
                            ]
                        }
                    }
                ]
            }
        ]
    }
    assert extract_incoming_text_messages(payload) == [("919548082392", "run Razorpay")]


def test_post_webhook_enforces_allowed_numbers() -> None:
    settings = WhatsAppSettings(
        verify_token="secret",
        allowed_numbers={"919548082392"},
    )
    client = TestClient(create_app(settings))

    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": "911111111111",
                                    "type": "text",
                                    "text": {"body": "help"},
                                }
                            ]
                        }
                    }
                ]
            }
        ]
    }
    with patch("job_matcher.whatsapp.handle_user_message") as mock_handler:
        resp = client.post("/webhook", json=payload)
        assert resp.status_code == 200
        mock_handler.assert_not_called()

        payload["entry"][0]["changes"][0]["value"]["messages"][0]["from"] = "919548082392"
        resp2 = client.post("/webhook", json=payload)
        assert resp2.status_code == 200
        mock_handler.assert_called_once_with("919548082392", "help", settings)


def test_chunk_and_format_whatsapp_message() -> None:
    report = FullRunReport(
        generated_at=datetime.now(timezone.utc),
        model="gemini-2.5-flash",
        search_tool="google_search",
        use_enterprise=False,
        company_reports=[
            CompanyRunReport(
                company="Razorpay",
                portal_url="https://razorpay.com/jobs/",
                success=True,
                result=CompanySearchResult(
                    company="Razorpay",
                    portal_url="https://razorpay.com/jobs/",
                    jobs_found_count=1,
                    jobs=[
                        JobEvaluation(
                            title="SDE-2 Backend",
                            company="Razorpay",
                            job_url="https://razorpay.com/jobs/123",
                            location="Bengaluru",
                            remote_policy="Hybrid",
                            listed_salary="30-38 LPA",
                            salary_match="meets",
                            overall_rating=9.0,
                            summary="Strong Java/Spring Boot match.",
                        )
                    ],
                ),
            )
        ],
    )
    formatted = format_report_for_whatsapp(report, min_rating=7.0)
    assert "*SDE-2 Backend*" in formatted
    assert "9.0/10" in formatted
    assert "https://razorpay.com/jobs/123" in formatted

    long_text = "\n".join(f"Line {i} " + ("x" * 40) for i in range(150))
    chunks = chunk_whatsapp_message(long_text, max_length=1000)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)


def test_handle_user_message_dynamic_prompt() -> None:
    settings = WhatsAppSettings(
        access_token="tok",
        phone_number_id="123",
        min_rating=7.0,
    )
    mock_http = MagicMock()
    mock_agent = MagicMock()
    mock_agent.run.return_value = FullRunReport(
        generated_at=datetime.now(timezone.utc),
        model="gemini-2.5-flash",
        search_tool="google_search",
        use_enterprise=False,
        company_reports=[],
    )
    companies = [CompanyPortal(name="Flipkart", portal_url="https://www.flipkartcareers.com/")]

    with patch(
        "job_matcher.whatsapp.JobSearchAgent.from_prompt",
        return_value=(mock_agent, companies),
    ):
        handle_user_message(
            "919548082392",
            "Java SDE-2 roles at Flipkart",
            settings,
            http_client=mock_http,
        )

    assert mock_http.post.call_count == 2


def test_twilio_webhook_and_sender() -> None:
    settings = WhatsAppSettings(
        allowed_numbers={"919548082392"},
        twilio_account_sid="AC123",
        twilio_auth_token="secret",
        twilio_whatsapp_from="whatsapp:+17372508034",
    )
    client = TestClient(create_app(settings))

    with patch("job_matcher.whatsapp.handle_user_message") as mock_handler:
        resp = client.post(
            "/twilio-webhook",
            data={
                "From": "whatsapp:+919548082392",
                "To": "whatsapp:+17372508034",
                "Body": "help",
            },
        )
        assert resp.status_code == 200
        assert resp.text == "<Response></Response>"
        mock_handler.assert_called_once()

    from job_matcher.whatsapp import send_twilio_whatsapp_message

    mock_http = MagicMock()
    send_twilio_whatsapp_message(
        to="whatsapp:+919548082392",
        text="Hello from Twilio!",
        settings=settings,
        http_client=mock_http,
    )
    mock_http.post.assert_called_once()
