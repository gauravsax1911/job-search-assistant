# AI Job Search Assistant (`job-matcher`)

A Python CLI project powered by the **`google-genai`** SDK that fetches the latest job openings from your list of company job portals, matches them against your skills, location preferences, and salary expectations, and scores each role from **1 to 10**.

It enables both Gemini built-in tools on every evaluation:
- **`UrlContext` (`url_context`)** — inspects each company's job portal URL directly.
- **`EnterpriseWebSearch` (`enterprise_web_search`)** — grounds and discovers current job listings, direct ATS links, and compensation data via Vertex AI Enterprise Web Search.

---

## Project Structure

```text
job-search-assistant/
├── agent.py               # Top-level agent entrypoint (`python agent.py`)
├── config/
│   ├── companies.yaml     # Your list of companies & job portal URLs
│   └── profile.yaml       # Your salary expectations, skills, and custom prompt
├── output/                # Generated JSON & Markdown reports (git-ignored)
├── src/job_matcher/
│   ├── agent.py           # JobSearchAgent class orchestrating the pipeline
│   ├── cli.py             # CLI entrypoint (`job-matcher`)
│   ├── client.py          # GenAI client & UrlContext + EnterpriseWebSearch setup
│   ├── config.py          # .env and YAML configuration loader
│   ├── matcher.py         # Prompt builder, Gemini execution, metadata extraction
│   ├── models.py          # Pydantic schemas for config, outputs, and reports
│   └── reporter.py        # Rich console tables + JSON/Markdown report writers
├── tests/                 # Offline unit tests (pytest)
├── .env.example           # Environment template
└── pyproject.toml
```

---

## Setup Instructions

### 1. Install the package in editable mode (`.venv` is already created)

```powershell
cd C:\Users\acer\.gemini\antigravity\scratch\job-search-assistant
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure Google Cloud / Vertex AI Authentication

`EnterpriseWebSearch` runs through the Vertex AI / Gemini Enterprise endpoints (`enterprise=True`).

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` and set your GCP project ID:
   ```env
   GOOGLE_GENAI_USE_ENTERPRISE=true
   GOOGLE_CLOUD_PROJECT=your-gcp-project-id
   GOOGLE_CLOUD_LOCATION=global
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_SEARCH_TOOL=enterprise_web_search
   ```
3. Ensure Vertex AI API is enabled in your GCP project and authenticate with Application Default Credentials:
   ```powershell
   gcloud auth application-default login
   ```
   *(Alternatively, set `GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\service-account.json`.)*

> **Note on `google_search` fallback:** If you only have a Google AI Studio `GEMINI_API_KEY` and haven't set up a GCP project yet, you can temporarily set `GOOGLE_GENAI_USE_ENTERPRISE=false`, `GEMINI_SEARCH_TOOL=google_search`, and `GEMINI_API_KEY=...` in `.env`. Switching back to `enterprise_web_search` only requires updating `.env`.

### 3. Customize Your Companies & Profile (or Use a Dynamic Prompt)

- **Option A — Zero-YAML dynamic prompt (easiest for new users):**
  Pass a single natural-language prompt and Gemini will dynamically populate your profile and target companies:
  ```powershell
  python agent.py --from-prompt "Senior Python/FastAPI backend engineer with 4 yrs exp in Bengaluru, 30-40 LPA INR, check Razorpay and Swiggy"
  # Or read from a file (e.g. a pasted resume + preferences):
  python agent.py --from-prompt-file .\my_resume_prompt.txt
  ```
- **Option B — YAML configuration:**
  - Copy `config/profile.example.yaml` to `config/profile.yaml` (or pass `--profile path/to/your_profile.yaml`) and fill in your target roles, salary expectations, skills, dealbreakers, and `prompt_template`.
  - Edit `config/companies.yaml` with the companies and job portal URLs you want to track.

---

## Usage

### Validate config and inspect generated prompt (`--dry-run`)

```powershell
python agent.py --dry-run
# or:
job-matcher --dry-run
```

### Run job search across all enabled companies

```powershell
python agent.py
# or:
job-matcher
```

### Useful options

```powershell
# Run for specific companies only
job-matcher --company Stripe --company Linear

# Override the prompt inline or from a file
job-matcher --prompt "Find remote Python backend roles paying >= $180k and rate them."
job-matcher --prompt-file .\my_prompt.txt

# Filter output to jobs rated 7.5+
job-matcher --min-rating 7.5
```

Reports are saved to `output/jobs_report_<timestamp>.json` and `output/jobs_report_<timestamp>.md`, including a full audit section listing which URLs `url_context` retrieved and which search queries `enterprise_web_search` executed.

---

## Running Tests

```powershell
pytest
```

---

## WhatsApp Bot (Meta Cloud API + Google Cloud Run)

You can run this project as a WhatsApp bot using `src/job_matcher/whatsapp.py`:

### 1. Local Testing
Set `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` (and optionally `WHATSAPP_ALLOWED_NUMBERS`) in `.env`, then start the server:
```powershell
uvicorn job_matcher.whatsapp:app --host 0.0.0.0 --port 8080
```
Expose port `8080` with `ngrok` or `cloudflared` and point your Meta App's **Webhook Callback URL** to `https://<your-url>/webhook`.

### 2. Deploy to Google Cloud Run
```powershell
gcloud run deploy job-search-whatsapp `
  --source . `
  --region asia-south1 `
  --allow-unauthenticated `
  --set-env-vars "GOOGLE_GENAI_USE_ENTERPRISE=true,GOOGLE_CLOUD_PROJECT=your-gcp-project-id,WHATSAPP_VERIFY_TOKEN=...,WHATSAPP_ACCESS_TOKEN=...,WHATSAPP_PHONE_NUMBER_ID=...,WHATSAPP_ALLOWED_NUMBERS=919548082392"
```

### Bot Commands
- Send any natural-language prompt (e.g. `"SDE-2 Java/Python roles in Bengaluru, 25-35 LPA, check Razorpay and Flipkart"`) to dynamically build your profile and search.
- Send `run` to search using your saved `config/profile.yaml` and `config/companies.yaml`.
- Send `run Razorpay, Swiggy` to search specific saved companies.
- Send `help` for usage instructions.
