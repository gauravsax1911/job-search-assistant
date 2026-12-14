"""Simple Web UI and Markdown API routes for the Job Search Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from job_matcher.agent import JobSearchAgent
from job_matcher.config import filter_companies, load_companies
from job_matcher.reporter import format_markdown_report

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Job Search Assistant</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --secondary: #334155;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
      padding: 24px 16px;
    }
    .container { max-width: 920px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.75rem; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 0.95rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 20px;
    }
    label { display: block; font-weight: 600; margin-bottom: 8px; font-size: 0.9rem; }
    textarea, input {
      width: 100%;
      background: #0b1120;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-size: 0.95rem;
      font-family: inherit;
    }
    textarea { min-height: 110px; resize: vertical; }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 12px;
    }
    @media (max-width: 600px) { .row { grid-template-columns: 1fr; } }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 16px;
    }
    button {
      border: none;
      border-radius: 8px;
      padding: 10px 18px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .btn-primary { background: var(--accent); color: #082f49; }
    .btn-primary:hover { background: var(--accent-hover); }
    .btn-secondary { background: var(--secondary); color: var(--text); }
    .btn-secondary:hover { background: #475569; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .status { margin-top: 14px; color: var(--accent); font-size: 0.9rem; display: none; }
    .error { margin-top: 14px; color: #f87171; font-size: 0.9rem; display: none; }
    .result-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
    }
    .markdown-body h1, .markdown-body h2, .markdown-body h3 { color: #e2e8f0; }
    .markdown-body a { color: var(--accent); word-break: break-all; }
    .markdown-body code {
      background: #0b1120;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.88em;
    }
    .markdown-body table {
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0;
      font-size: 0.9rem;
    }
    .markdown-body th, .markdown-body td {
      border: 1px solid var(--border);
      padding: 8px;
      text-align: left;
    }
    .markdown-body th { background: #0b1120; }
    pre.raw-md {
      background: #0b1120;
      padding: 14px;
      border-radius: 8px;
      overflow-x: auto;
      white-space: pre-wrap;
      font-size: 0.85rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>AI Job Search Assistant</h1>
    <p class="subtitle">Describe your skills, experience, target compensation, and companies — or run the default search — to get a scored Markdown report.</p>

    <div class="card">
      <label for="prompt">Job Search Prompt</label>
      <textarea id="prompt" placeholder="Example: Java/Spring Boot SDE-2 with 3.5 years experience in Bengaluru, 25-35 LPA INR, check Razorpay and Flipkart for roles posted in the last 7 days."></textarea>

      <div class="row">
        <div>
          <label for="minRating">Minimum Rating (0 - 10)</label>
          <input id="minRating" type="number" min="0" max="10" step="0.5" value="6.0" />
        </div>
        <div>
          <label for="companies">Optional Company Filter (comma-separated, for default search)</label>
          <input id="companies" type="text" placeholder="e.g. Razorpay, Swiggy, PhonePe" />
        </div>
      </div>

      <div class="actions">
        <button id="btnPrompt" class="btn-primary" onclick="runSearch(false)">Search with Prompt</button>
        <button id="btnDefault" class="btn-secondary" onclick="runSearch(true)">Run Default Search</button>
      </div>

      <div id="status" class="status">Searching company portals with Gemini... this usually takes 15-30 seconds.</div>
      <div id="error" class="error"></div>
    </div>

    <div id="resultCard" class="card" style="display:none;">
      <div class="result-header">
        <strong>Markdown Report</strong>
        <div style="display:flex; gap:8px;">
          <button class="btn-secondary" onclick="toggleRaw()">Toggle Raw Markdown</button>
          <button class="btn-secondary" onclick="copyMarkdown()">Copy Markdown</button>
          <button class="btn-secondary" onclick="downloadMarkdown()">Download .md</button>
        </div>
      </div>
      <div id="renderedMd" class="markdown-body"></div>
      <pre id="rawMd" class="raw-md" style="display:none;"></pre>
    </div>
  </div>

  <script>
    let latestMarkdown = "";
    let showRaw = false;

    async function runSearch(useDefault) {
      const prompt = document.getElementById("prompt").value.trim();
      const minRating = parseFloat(document.getElementById("minRating").value || "0");
      const companiesRaw = document.getElementById("companies").value.trim();
      const companies = companiesRaw ? companiesRaw.split(",").map(s => s.trim()).filter(Boolean) : null;

      const statusEl = document.getElementById("status");
      const errorEl = document.getElementById("error");
      const resultCard = document.getElementById("resultCard");
      errorEl.style.display = "none";

      if (!useDefault && !prompt) {
        errorEl.textContent = "Please enter a job search prompt, or click 'Run Default Search'.";
        errorEl.style.display = "block";
        return;
      }

      document.getElementById("btnPrompt").disabled = true;
      document.getElementById("btnDefault").disabled = true;
      statusEl.style.display = "block";
      resultCard.style.display = "none";

      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, use_default: useDefault, min_rating: minRating, companies }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Search failed.");
        }
        latestMarkdown = data.markdown || "";
        document.getElementById("rawMd").textContent = latestMarkdown;
        document.getElementById("renderedMd").innerHTML = window.marked
          ? window.marked.parse(latestMarkdown)
          : `<pre>${latestMarkdown}</pre>`;
        resultCard.style.display = "block";
      } catch (err) {
        errorEl.textContent = err.message || String(err);
        errorEl.style.display = "block";
      } finally {
        statusEl.style.display = "none";
        document.getElementById("btnPrompt").disabled = false;
        document.getElementById("btnDefault").disabled = false;
      }
    }

    function toggleRaw() {
      showRaw = !showRaw;
      document.getElementById("renderedMd").style.display = showRaw ? "none" : "block";
      document.getElementById("rawMd").style.display = showRaw ? "block" : "none";
    }

    async function copyMarkdown() {
      if (!latestMarkdown) return;
      await navigator.clipboard.writeText(latestMarkdown);
    }

    function downloadMarkdown() {
      if (!latestMarkdown) return;
      const blob = new Blob([latestMarkdown], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "job_search_report.md";
      a.click();
      URL.revokeObjectURL(url);
    }
  </script>
</body>
</html>
"""


class WebSearchRequest(BaseModel):
    """Payload for POST /api/search."""

    prompt: str = Field(default="")
    use_default: bool = Field(default=False)
    min_rating: float = Field(default=6.0, ge=0.0, le=10.0)
    companies: Optional[list[str]] = Field(default=None)


class WebSearchResponse(BaseModel):
    """Markdown report response for POST /api/search."""

    markdown: str
    jobs_count: int
    model: str


def build_web_router(
    profile_path: Path = Path("config/profile.yaml"),
    companies_path: Path = Path("config/companies.yaml"),
    env_file: Optional[Path] = Path(".env"),
) -> APIRouter:
    """Create FastAPI router serving the Web UI (GET /) and Markdown search API (POST /api/search)."""
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_PAGE)

    @router.post("/api/search", response_model=WebSearchResponse)
    def api_search(req: WebSearchRequest) -> WebSearchResponse:
        if not req.use_default and not req.prompt.strip():
            raise HTTPException(
                status_code=400,
                detail="Provide a prompt or set use_default=true.",
            )

        if req.use_default:
            agent = JobSearchAgent.from_configs(
                profile_path=profile_path,
                env_file=env_file,
            )
            companies = load_companies(companies_path, only_names=req.companies)
        else:
            agent, generated_companies = JobSearchAgent.from_prompt(
                prompt=req.prompt,
                env_file=env_file,
            )
            if generated_companies:
                companies = filter_companies(generated_companies, only_names=req.companies)
            else:
                companies = load_companies(companies_path, only_names=req.companies)

        if not companies:
            raise HTTPException(
                status_code=404,
                detail="No enabled companies matched your selection.",
            )

        max_workers = int(os.getenv("WEB_MAX_WORKERS", "3"))
        report = agent.run(companies=companies, max_workers=max_workers)
        markdown = format_markdown_report(report, min_rating=req.min_rating)
        jobs = report.all_jobs_sorted(min_rating=req.min_rating)
        return WebSearchResponse(
            markdown=markdown,
            jobs_count=len(jobs),
            model=report.model,
        )

    return router
