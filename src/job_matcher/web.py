"""Personalized light-theme A2UI Web UI, Applied Tracker, and Application Helper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from job_matcher.agent import JobSearchAgent
from job_matcher.config import filter_companies, load_companies, load_profile, load_settings
from job_matcher.models import FullRunReport, JobEvaluation
from job_matcher.reporter import format_markdown_report
from job_matcher.tracker import DEFAULT_APPLIED_PATH, AppliedJobRecord, AppliedJobsTracker


def build_a2ui_messages(
    report: FullRunReport,
    min_rating: float = 0.0,
    skipped_applied: int = 0,
    surface_id: str = "job-results",
) -> list[dict[str, Any]]:
    """Build A2UI surfaceUpdate, dataModelUpdate, and beginRendering messages."""
    jobs = report.all_jobs_sorted(min_rating=min_rating)
    components: list[dict[str, Any]] = []
    root_children: list[str] = ["header-row"]

    top_rating = f"{jobs[0].overall_rating:.1f}/10" if jobs else "-"
    meta_parts = [f"Top: {top_rating}", report.model]
    if skipped_applied:
        meta_parts.append(f"Skipped {skipped_applied} applied")

    components.extend(
        [
            {
                "id": "header-row",
                "component": {
                    "Row": {
                        "distribution": "spaceBetween",
                        "alignment": "center",
                        "children": {"explicitList": ["header-title", "header-meta"]},
                    }
                },
            },
            {
                "id": "header-title",
                "component": {
                    "Text": {
                        "text": {"literalString": f"Fresh Matches ({len(jobs)})"},
                        "usageHint": "h2",
                    }
                },
            },
            {
                "id": "header-meta",
                "component": {
                    "Text": {
                        "text": {"literalString": " · ".join(meta_parts)},
                        "usageHint": "caption",
                    }
                },
            },
        ]
    )

    if not jobs:
        root_children.append("empty-text")
        components.append(
            {
                "id": "empty-text",
                "component": {
                    "Text": {
                        "text": {
                            "literalString": (
                                f"No new un-applied jobs met minimum rating {min_rating:.1f}. "
                                "Try lowering the rating slider or unchecking Skip Applied."
                            )
                        },
                        "usageHint": "body",
                    }
                },
            }
        )

    for idx, job in enumerate(jobs):
        prefix = f"job-{idx}"
        card_id = f"{prefix}-card"
        col_id = f"{prefix}-col"
        root_children.append(card_id)

        card_children = [f"{prefix}-top", f"{prefix}-meta"]
        if job.summary:
            card_children.append(f"{prefix}-summary")
        if job.strengths:
            card_children.append(f"{prefix}-strengths")
        if job.gaps_or_risks:
            card_children.append(f"{prefix}-gaps")
        card_children.append(f"{prefix}-actions")

        action_ids = [f"{prefix}-prepare-btn", f"{prefix}-apply-btn", f"{prefix}-open-btn"]

        components.extend(
            [
                {"id": card_id, "component": {"Card": {"child": col_id}}},
                {
                    "id": col_id,
                    "component": {"Column": {"children": {"explicitList": card_children}}},
                },
                {
                    "id": f"{prefix}-top",
                    "component": {
                        "Row": {
                            "distribution": "spaceBetween",
                            "alignment": "start",
                            "children": {"explicitList": [f"{prefix}-title-col", f"{prefix}-rating"]},
                        }
                    },
                },
                {
                    "id": f"{prefix}-title-col",
                    "component": {
                        "Column": {
                            "children": {"explicitList": [f"{prefix}-title", f"{prefix}-company"]}
                        }
                    },
                },
                {
                    "id": f"{prefix}-title",
                    "component": {
                        "Text": {"text": {"literalString": job.title}, "usageHint": "h3"}
                    },
                },
                {
                    "id": f"{prefix}-company",
                    "component": {
                        "Text": {
                            "text": {"literalString": f"{job.company} · {job.verdict}"},
                            "usageHint": "caption",
                        }
                    },
                },
                {
                    "id": f"{prefix}-rating",
                    "component": {
                        "Text": {
                            "text": {"literalString": f"{job.overall_rating:.1f} / 10"},
                            "usageHint": "badge",
                        }
                    },
                },
                {
                    "id": f"{prefix}-meta",
                    "component": {
                        "Text": {
                            "text": {
                                "literalString": (
                                    f"📍 {job.location} ({job.remote_policy})  ·  "
                                    f"💰 {job.listed_salary} ({job.salary_match})"
                                    + (
                                        f"  ·  🗓️ {job.posted_date}"
                                        if job.posted_date and job.posted_date != "Unspecified"
                                        else ""
                                    )
                                )
                            },
                            "usageHint": "caption",
                        }
                    },
                },
            ]
        )

        if job.summary:
            components.append(
                {
                    "id": f"{prefix}-summary",
                    "component": {
                        "Text": {"text": {"literalString": job.summary}, "usageHint": "body"}
                    },
                }
            )
        if job.strengths:
            components.append(
                {
                    "id": f"{prefix}-strengths",
                    "component": {
                        "Text": {
                            "text": {
                                "literalString": "✓ Strengths: " + " | ".join(job.strengths[:3])
                            },
                            "usageHint": "strength",
                        }
                    },
                }
            )
        if job.gaps_or_risks:
            components.append(
                {
                    "id": f"{prefix}-gaps",
                    "component": {
                        "Text": {
                            "text": {
                                "literalString": "△ Gaps: " + " | ".join(job.gaps_or_risks[:3])
                            },
                            "usageHint": "gap",
                        }
                    },
                }
            )

        job_ctx = [
            {"key": "company", "value": {"literalString": job.company}},
            {"key": "title", "value": {"literalString": job.title}},
            {"key": "url", "value": {"literalString": job.job_url}},
            {"key": "summary", "value": {"literalString": job.summary}},
        ]
        components.extend(
            [
                {
                    "id": f"{prefix}-actions",
                    "component": {
                        "Row": {
                            "distribution": "end",
                            "children": {"explicitList": action_ids},
                        }
                    },
                },
                {
                    "id": f"{prefix}-prepare-btn",
                    "component": {
                        "Button": {
                            "child": f"{prefix}-prepare-label",
                            "primary": False,
                            "action": {"name": "prepare_application", "context": job_ctx},
                        }
                    },
                },
                {
                    "id": f"{prefix}-prepare-label",
                    "component": {
                        "Text": {"text": {"literalString": "✨ Prepare Pitch"}, "usageHint": "body"}
                    },
                },
                {
                    "id": f"{prefix}-apply-btn",
                    "component": {
                        "Button": {
                            "child": f"{prefix}-apply-label",
                            "primary": False,
                            "action": {"name": "mark_applied", "context": job_ctx},
                        }
                    },
                },
                {
                    "id": f"{prefix}-apply-label",
                    "component": {
                        "Text": {"text": {"literalString": "✓ Mark Applied"}, "usageHint": "body"}
                    },
                },
            ]
        )

        effective_url = job.job_url or (
            f"https://www.google.com/search?q={quote_plus(f'{job.company} {job.title} careers apply')}"
        )
        open_label = "Open Posting ↗" if job.job_url else "Find Posting ↗"
        open_ctx = [
            {"key": "company", "value": {"literalString": job.company}},
            {"key": "title", "value": {"literalString": job.title}},
            {"key": "url", "value": {"literalString": effective_url}},
            {"key": "summary", "value": {"literalString": job.summary}},
        ]
        components.extend(
            [
                {
                    "id": f"{prefix}-open-btn",
                    "component": {
                        "Button": {
                            "child": f"{prefix}-open-label",
                            "primary": True,
                            "action": {"name": "open_url", "context": open_ctx},
                        }
                    },
                },
                {
                    "id": f"{prefix}-open-label",
                    "component": {
                        "Text": {"text": {"literalString": open_label}, "usageHint": "body"}
                    },
                },
            ]
        )

    components.insert(
        0,
        {
            "id": "root-col",
            "component": {"Column": {"children": {"explicitList": root_children}}},
        },
    )

    return [
        {"surfaceUpdate": {"surfaceId": surface_id, "components": components}},
        {
            "dataModelUpdate": {
                "surfaceId": surface_id,
                "path": "/summary",
                "contents": [
                    {"key": "jobsCount", "valueNumber": len(jobs)},
                    {"key": "skippedApplied", "valueNumber": skipped_applied},
                    {"key": "topRating", "valueString": top_rating},
                    {"key": "model", "valueString": report.model},
                ],
            }
        },
        {"beginRendering": {"surfaceId": surface_id, "root": "root-col"}},
    ]


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gaurav's Job Search Assistant</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-soft: #f8fafc;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-secondary: #475569;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --primary-soft: #eff6ff;
      --emerald: #059669;
      --emerald-soft: #ecfdf5;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --rose: #be123c;
      --rose-soft: #fff1f2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 10% 0%, rgba(37, 99, 235, 0.06), transparent 36%),
        radial-gradient(circle at 90% 10%, rgba(5, 150, 105, 0.05), transparent 36%),
        var(--bg);
      line-height: 1.6;
      padding: 28px 16px 64px;
    }
    .container { max-width: 980px; margin: 0 auto; }
    .hero {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 22px;
    }
    h1 { margin: 0 0 4px; font-size: clamp(1.55rem, 3vw, 2.05rem); letter-spacing: -0.02em; color: var(--text); }
    .subtitle { color: var(--text-secondary); margin: 0; font-size: 0.94rem; }
    .profile-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 7px 13px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border-strong);
      color: var(--text);
      font-size: 0.82rem;
      font-weight: 600;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--emerald); }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 20px;
      box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
    }
    label { display: block; font-weight: 600; margin-bottom: 6px; font-size: 0.88rem; color: var(--text); }
    textarea, input[type="text"] {
      width: 100%;
      background: var(--surface-soft);
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 10px;
      padding: 11px 13px;
      font-size: 0.94rem;
      font-family: inherit;
    }
    textarea:focus, input[type="text"]:focus {
      outline: none;
      border-color: var(--primary);
      background: #ffffff;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }
    textarea { min-height: 78px; resize: vertical; }
    .controls-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 14px;
      align-items: end;
    }
    @media (max-width: 640px) { .controls-grid { grid-template-columns: 1fr; } }
    .range-wrap {
      display: flex;
      align-items: center;
      gap: 12px;
      background: var(--surface-soft);
      border: 1px solid var(--border-strong);
      border-radius: 10px;
      padding: 9px 13px;
    }
    input[type="range"] { flex: 1; accent-color: var(--primary); cursor: pointer; }
    .range-pill {
      min-width: 44px;
      text-align: center;
      font-weight: 700;
      font-size: 0.9rem;
      color: var(--primary);
      font-family: "JetBrains Mono", monospace;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 18px;
    }
    .toggle-label {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.88rem;
      font-weight: 500;
      color: var(--text-secondary);
      cursor: pointer;
      margin: 0;
    }
    button.btn {
      border: 1px solid transparent;
      border-radius: 10px;
      padding: 10px 18px;
      font-size: 0.93rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .btn-primary {
      background: var(--primary);
      color: #ffffff;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
    }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-secondary {
      background: var(--surface-soft);
      border-color: var(--border-strong) !important;
      color: var(--text);
    }
    .btn-secondary:hover { background: #e2e8f0; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .loader {
      display: none;
      align-items: center;
      gap: 12px;
      margin-top: 16px;
      padding: 12px 14px;
      border-radius: 10px;
      background: var(--primary-soft);
      border: 1px solid #bfdbfe;
      color: #1e40af;
      font-size: 0.9rem;
      font-weight: 500;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid #bfdbfe;
      border-top-color: var(--primary);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error {
      display: none;
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 10px;
      background: var(--rose-soft);
      border: 1px solid #fecdd3;
      color: var(--rose);
      font-size: 0.9rem;
    }
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 16px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .tabs {
      display: inline-flex;
      background: var(--surface-soft);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--border);
      gap: 4px;
      flex-wrap: wrap;
    }
    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-secondary);
      padding: 7px 14px;
      border-radius: 7px;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: #ffffff; color: var(--primary); box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); }

    /* High-Contrast Light A2UI Components */
    .a2ui-col { display: flex; flex-direction: column; gap: 12px; }
    .a2ui-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .a2ui-row-between { justify-content: space-between; }
    .a2ui-row-end { justify-content: flex-end; }
    .a2ui-card {
      background: #ffffff;
      border: 1px solid var(--border-strong);
      border-radius: 12px;
      padding: 18px;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .a2ui-card:hover { border-color: var(--primary); box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06); }
    .a2ui-h2 { font-size: 1.2rem; font-weight: 700; margin: 0; color: var(--text); }
    .a2ui-h3 { font-size: 1.05rem; font-weight: 700; margin: 0; color: var(--text); }
    .a2ui-caption { font-size: 0.85rem; color: var(--text-secondary); }
    .a2ui-body { font-size: 0.93rem; color: #1e293b; }
    .a2ui-badge {
      font-family: "JetBrains Mono", monospace;
      font-weight: 700;
      font-size: 0.86rem;
      padding: 4px 10px;
      border-radius: 8px;
      background: var(--emerald-soft);
      color: var(--emerald);
      border: 1px solid #a7f3d0;
    }
    .a2ui-strength {
      font-size: 0.86rem;
      color: #065f46;
      background: var(--emerald-soft);
      border: 1px solid #a7f3d0;
      padding: 8px 12px;
      border-radius: 8px;
    }
    .a2ui-gap {
      font-size: 0.86rem;
      color: #92400e;
      background: var(--amber-soft);
      border: 1px solid #fde68a;
      padding: 8px 12px;
      border-radius: 8px;
    }
    .a2ui-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      border-radius: 8px;
      background: var(--surface-soft);
      border: 1px solid var(--border-strong);
      color: var(--text);
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
    }
    .a2ui-btn:hover { background: #e2e8f0; }
    .a2ui-btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #ffffff;
    }
    .a2ui-btn-primary:hover { background: var(--primary-hover); }

    .applied-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 12px 14px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--surface-soft);
      margin-bottom: 10px;
    }
    .markdown-body a { color: var(--primary); word-break: break-all; }
    .markdown-body table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.88rem; }
    .markdown-body th, .markdown-body td { border: 1px solid var(--border-strong); padding: 8px; text-align: left; }
    .markdown-body th { background: var(--surface-soft); }
    pre.raw-code {
      background: var(--surface-soft);
      border: 1px solid var(--border-strong);
      padding: 16px;
      border-radius: 10px;
      overflow-x: auto;
      white-space: pre-wrap;
      font-family: "JetBrains Mono", monospace;
      font-size: 0.82rem;
      color: var(--text);
    }

    /* Application Pitch Modal */
    .modal-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.45);
      align-items: center;
      justify-content: center;
      padding: 16px;
      z-index: 50;
    }
    .modal {
      background: #ffffff;
      border-radius: 14px;
      max-width: 680px;
      width: 100%;
      max-height: 85vh;
      overflow-y: auto;
      padding: 22px;
      box-shadow: 0 24px 60px rgba(15, 23, 42, 0.25);
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <div>
        <h1>Gaurav's Job Search Assistant</h1>
        <p class="subtitle">Personalized to your Deutsche Bank SDE-2 resume &amp; 25–35 LPA INR targets · Auto-skips jobs you've already applied to.</p>
      </div>
      <div class="profile-pill"><span class="dot"></span> SDE-2 · 3.5 yrs · A2UI</div>
    </div>

    <div class="card">
      <label for="prompt">Optional Extra Instructions (leave blank to run your saved profile &amp; companies)</label>
      <textarea id="prompt" placeholder="Optional: e.g. 'Focus only on AI Engineer or Backend Java roles in Pune or Bengaluru' (leave blank to use your full profile.yaml)."></textarea>

      <div class="controls-grid">
        <div>
          <label for="minRating">Minimum Fit Rating</label>
          <div class="range-wrap">
            <input id="minRating" type="range" min="0" max="10" step="0.5" value="6.0" oninput="document.getElementById('ratingVal').textContent = parseFloat(this.value).toFixed(1)" />
            <span id="ratingVal" class="range-pill">6.0</span>
          </div>
        </div>
        <div>
          <label for="companies">Company Filter (comma-separated, optional)</label>
          <input id="companies" type="text" placeholder="e.g. Razorpay, Swiggy, PhonePe (blank = all 10)" />
        </div>
      </div>

      <div class="actions">
        <button id="btnSearch" class="btn btn-primary" onclick="runMySearch()">Find My Jobs</button>
        <button class="btn btn-secondary" onclick="openAppliedTab()">Applied History (<span id="appliedCount">0</span>)</button>
        <label class="toggle-label">
          <input id="skipApplied" type="checkbox" checked />
          Skip already-applied jobs
        </label>
      </div>

      <div id="loader" class="loader">
        <div class="spinner"></div>
        <span id="loaderText">Searching your target company portals... 0.0s</span>
      </div>
      <div id="error" class="error"></div>
    </div>

    <div id="resultCard" class="card">
      <div class="toolbar">
        <div class="tabs">
          <button id="tabA2ui" class="tab-btn active" onclick="switchTab('a2ui')">A2UI Surface</button>
          <button id="tabMd" class="tab-btn" onclick="switchTab('md')">Markdown View</button>
          <button id="tabRaw" class="tab-btn" onclick="switchTab('raw')">Raw Markdown</button>
          <button id="tabApplied" class="tab-btn" onclick="switchTab('applied')">Applied History</button>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button id="copyBtn" class="btn btn-secondary" onclick="copyMarkdown()">Copy Markdown</button>
          <button class="btn btn-secondary" onclick="downloadMarkdown()">Download .md</button>
        </div>
      </div>

      <div id="a2uiSurface"><div class="a2ui-caption">Click <strong>Find My Jobs</strong> above to fetch fresh roles tailored to your resume.</div></div>
      <div id="renderedMd" class="markdown-body" style="display:none;"></div>
      <pre id="rawMd" class="raw-code" style="display:none;"></pre>
      <div id="appliedView" style="display:none;"></div>
    </div>
  </div>

  <div id="pitchModal" class="modal-backdrop">
    <div class="modal">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
        <strong id="pitchTitle" style="font-size:1.05rem;">Tailored Application Pitch</strong>
        <button class="btn btn-secondary" onclick="closePitchModal()">Close</button>
      </div>
      <div id="pitchBody" class="markdown-body">Generating tailored cover note &amp; talking points...</div>
      <div style="display:flex; gap:8px; justify-content:flex-end; margin-top:14px;">
        <button class="btn btn-secondary" onclick="copyPitch()">Copy Pitch</button>
        <a id="pitchOpenLink" class="btn btn-primary" href="#" target="_blank" rel="noopener noreferrer" style="text-decoration:none; display:none;">Open Portal ↗</a>
      </div>
    </div>
  </div>

  <script>
    let latestMarkdown = "";
    let latestPitch = "";
    let timerId = null;

    function switchTab(tab) {
      document.getElementById("tabA2ui").classList.toggle("active", tab === "a2ui");
      document.getElementById("tabMd").classList.toggle("active", tab === "md");
      document.getElementById("tabRaw").classList.toggle("active", tab === "raw");
      document.getElementById("tabApplied").classList.toggle("active", tab === "applied");
      document.getElementById("a2uiSurface").style.display = tab === "a2ui" ? "block" : "none";
      document.getElementById("renderedMd").style.display = tab === "md" ? "block" : "none";
      document.getElementById("rawMd").style.display = tab === "raw" ? "block" : "none";
      document.getElementById("appliedView").style.display = tab === "applied" ? "block" : "none";
    }

    function openAppliedTab() {
      switchTab("applied");
      loadAppliedJobs();
    }

    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function ctxMap(contextList) {
      const out = {};
      for (const item of contextList || []) {
        out[item.key] = item.value?.literalString || "";
      }
      return out;
    }

    function renderA2UIMessages(messages, mountEl) {
      const surfaces = {};
      let renderTarget = null;
      for (const msg of messages || []) {
        if (msg.surfaceUpdate) {
          const { surfaceId, components } = msg.surfaceUpdate;
          surfaces[surfaceId] = surfaces[surfaceId] || { components: {} };
          for (const item of components || []) {
            surfaces[surfaceId].components[item.id] = item.component;
          }
        } else if (msg.beginRendering) {
          renderTarget = msg.beginRendering;
        }
      }
      mountEl.innerHTML = "";
      if (!renderTarget || !surfaces[renderTarget.surfaceId]) return;
      const compMap = surfaces[renderTarget.surfaceId].components;

      function buildNode(id) {
        const def = compMap[id];
        if (!def) return document.createTextNode("");

        if (def.Column) {
          const el = document.createElement("div");
          el.className = "a2ui-col";
          for (const childId of (def.Column.children?.explicitList || [])) el.appendChild(buildNode(childId));
          return el;
        }
        if (def.Row) {
          const el = document.createElement("div");
          el.className = "a2ui-row";
          if (def.Row.distribution === "spaceBetween") el.classList.add("a2ui-row-between");
          if (def.Row.distribution === "end") el.classList.add("a2ui-row-end");
          for (const childId of (def.Row.children?.explicitList || [])) el.appendChild(buildNode(childId));
          return el;
        }
        if (def.Card) {
          const el = document.createElement("div");
          el.className = "a2ui-card";
          if (def.Card.child) el.appendChild(buildNode(def.Card.child));
          return el;
        }
        if (def.Text) {
          const el = document.createElement("div");
          el.className = `a2ui-${def.Text.usageHint || "body"}`;
          el.textContent = def.Text.text?.literalString || "";
          return el;
        }
        if (def.Button) {
          const btn = document.createElement("button");
          btn.className = def.Button.primary ? "a2ui-btn a2ui-btn-primary" : "a2ui-btn";
          if (def.Button.child) btn.appendChild(buildNode(def.Button.child));
          const action = def.Button.action;
          const ctx = ctxMap(action?.context);
          if (action?.name === "open_url" && ctx.url) {
            btn.onclick = () => window.open(ctx.url, "_blank", "noopener,noreferrer");
          } else if (action?.name === "mark_applied") {
            btn.onclick = () => markJobApplied(ctx.company, ctx.title, ctx.url, btn);
          } else if (action?.name === "prepare_application") {
            btn.onclick = () => prepareApplication(ctx.company, ctx.title, ctx.url, ctx.summary);
          }
          return btn;
        }
        return document.createTextNode("");
      }

      mountEl.appendChild(buildNode(renderTarget.root));
    }

    async function runMySearch() {
      const prompt = document.getElementById("prompt").value.trim();
      const minRating = parseFloat(document.getElementById("minRating").value || "0");
      const companiesRaw = document.getElementById("companies").value.trim();
      const companies = companiesRaw ? companiesRaw.split(",").map(s => s.trim()).filter(Boolean) : null;
      const skipApplied = document.getElementById("skipApplied").checked;

      const loader = document.getElementById("loader");
      const loaderText = document.getElementById("loaderText");
      const errorEl = document.getElementById("error");
      errorEl.style.display = "none";

      document.getElementById("btnSearch").disabled = true;
      loader.style.display = "flex";
      const start = performance.now();
      timerId = setInterval(() => {
        loaderText.textContent = `Searching your target company portals... ${((performance.now() - start) / 1000).toFixed(1)}s`;
      }, 100);

      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            use_default: true,
            min_rating: minRating,
            companies,
            skip_applied: skipApplied,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Search failed.");

        latestMarkdown = data.markdown || "";
        renderA2UIMessages(data.a2ui || [], document.getElementById("a2uiSurface"));
        document.getElementById("rawMd").textContent = latestMarkdown;
        document.getElementById("renderedMd").innerHTML = window.marked
          ? window.marked.parse(latestMarkdown)
          : `<pre>${escapeHtml(latestMarkdown)}</pre>`;
        switchTab("a2ui");
      } catch (err) {
        errorEl.textContent = err.message || String(err);
        errorEl.style.display = "block";
      } finally {
        clearInterval(timerId);
        loader.style.display = "none";
        document.getElementById("btnSearch").disabled = false;
      }
    }

    async function markJobApplied(company, title, job_url, btn) {
      btn.disabled = true;
      await fetch("/api/applied", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ company, title, job_url }),
      });
      btn.textContent = "✓ Applied (Saved)";
      const card = btn.closest(".a2ui-card");
      if (card) card.style.opacity = "0.55";
      loadAppliedJobs();
    }

    async function loadAppliedJobs() {
      const res = await fetch("/api/applied");
      const items = await res.json();
      document.getElementById("appliedCount").textContent = String(items.length);
      const container = document.getElementById("appliedView");
      if (!items.length) {
        container.innerHTML = '<div class="a2ui-caption">No applied jobs recorded yet. Click <strong>✓ Mark Applied</strong> on any job card to track &amp; skip it in future searches.</div>';
        return;
      }
      container.innerHTML = items.map(item => `
        <div class="applied-item">
          <div>
            <strong>${escapeHtml(item.title)}</strong> — ${escapeHtml(item.company)}
            <div class="a2ui-caption">Applied ${new Date(item.applied_at).toLocaleDateString()}${item.job_url ? ` · <a href="${escapeHtml(item.job_url)}" target="_blank" rel="noopener noreferrer">Posting ↗</a>` : ""}</div>
          </div>
          <button class="btn btn-secondary" onclick="removeApplied('${escapeHtml(item.job_key)}')">Remove</button>
        </div>
      `).join("");
    }

    async function removeApplied(jobKey) {
      await fetch(`/api/applied?job_key=${encodeURIComponent(jobKey)}`, { method: "DELETE" });
      loadAppliedJobs();
    }

    async function prepareApplication(company, title, job_url, summary) {
      document.getElementById("pitchTitle").textContent = `${title} — ${company}`;
      document.getElementById("pitchBody").innerHTML = "Generating tailored pitch from your resume...";
      const openLink = document.getElementById("pitchOpenLink");
      if (job_url) {
        openLink.href = job_url;
        openLink.style.display = "inline-flex";
      } else {
        openLink.style.display = "none";
      }
      document.getElementById("pitchModal").style.display = "flex";

      const res = await fetch("/api/prepare-application", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ company, title, job_url, summary }),
      });
      const data = await res.json();
      latestPitch = data.pitch_markdown || data.detail || "Could not generate pitch.";
      document.getElementById("pitchBody").innerHTML = window.marked
        ? window.marked.parse(latestPitch)
        : `<pre>${escapeHtml(latestPitch)}</pre>`;
    }

    function closePitchModal() { document.getElementById("pitchModal").style.display = "none"; }
    async function copyPitch() { if (latestPitch) await navigator.clipboard.writeText(latestPitch); }

    async function copyMarkdown() {
      if (!latestMarkdown) return;
      await navigator.clipboard.writeText(latestMarkdown);
      const btn = document.getElementById("copyBtn");
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => { btn.textContent = orig; }, 1500);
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

    loadAppliedJobs();
  </script>
</body>
</html>
"""


class WebSearchRequest(BaseModel):
    """Payload for POST /api/search."""

    prompt: str = Field(default="")
    use_default: bool = Field(default=True)
    min_rating: float = Field(default=6.0, ge=0.0, le=10.0)
    companies: Optional[list[str]] = Field(default=None)
    skip_applied: bool = Field(default=True)


class WebSearchResponse(BaseModel):
    """Markdown, job cards, and A2UI surface messages for POST /api/search."""

    markdown: str
    jobs_count: int
    skipped_applied: int = 0
    model: str
    jobs: list[JobEvaluation] = Field(default_factory=list)
    a2ui: list[dict[str, Any]] = Field(default_factory=list)


class MarkAppliedRequest(BaseModel):
    """Payload for POST /api/applied."""

    company: str
    title: str
    job_url: str = ""
    notes: str = ""


class PrepareApplicationRequest(BaseModel):
    """Payload for POST /api/prepare-application."""

    company: str
    title: str
    job_url: str = ""
    summary: str = ""


class PrepareApplicationResponse(BaseModel):
    """Response with tailored cover note and talking points."""

    pitch_markdown: str


def build_web_router(
    profile_path: Path = Path("config/profile.yaml"),
    companies_path: Path = Path("config/companies.yaml"),
    env_file: Optional[Path] = Path(".env"),
    applied_path: Path = DEFAULT_APPLIED_PATH,
) -> APIRouter:
    """Create FastAPI router serving the personalized light-theme A2UI Web UI."""
    router = APIRouter()
    tracker = AppliedJobsTracker(applied_path)

    @router.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_PAGE)

    @router.get("/api/applied", response_model=list[AppliedJobRecord])
    def list_applied() -> list[AppliedJobRecord]:
        return tracker.load()

    @router.post("/api/applied", response_model=AppliedJobRecord)
    def add_applied(req: MarkAppliedRequest) -> AppliedJobRecord:
        return tracker.mark_applied(
            company=req.company,
            title=req.title,
            job_url=req.job_url,
            notes=req.notes,
        )

    @router.delete("/api/applied")
    def remove_applied(job_key: str = Query(...)) -> dict[str, bool]:
        return {"removed": tracker.remove(job_key)}

    @router.post("/api/prepare-application", response_model=PrepareApplicationResponse)
    def prepare_application(req: PrepareApplicationRequest) -> PrepareApplicationResponse:
        settings = load_settings(env_file)
        profile = load_profile(profile_path)
        agent = JobSearchAgent(settings=settings, profile=profile)
        prompt = (
            f"Write a concise, high-impact application note / recruiter message and 3 tailored "
            f"resume bullet talking points for:\n"
            f"- Role: {req.title}\n- Company: {req.company}\n"
            f"- URL: {req.job_url or 'N/A'}\n- Summary: {req.summary or 'N/A'}\n\n"
            f"Candidate background:\n{profile.prompt_template}"
        )
        resp = agent.client.models.generate_content(model=settings.model, contents=prompt)
        return PrepareApplicationResponse(pitch_markdown=(getattr(resp, "text", None) or "").strip())

    @router.post("/api/search", response_model=WebSearchResponse)
    def api_search(req: WebSearchRequest) -> WebSearchResponse:
        extra_prompt = req.prompt.strip()
        if req.use_default:
            agent = JobSearchAgent.from_configs(
                profile_path=profile_path,
                env_file=env_file,
            )
            companies = load_companies(companies_path, only_names=req.companies)
            custom_prompt = (
                f"{agent.profile.prompt_template}\n\nAdditional user focus: {extra_prompt}"
                if extra_prompt
                else None
            )
        else:
            if not extra_prompt:
                raise HTTPException(status_code=400, detail="Provide a prompt or set use_default=true.")
            agent, generated_companies = JobSearchAgent.from_prompt(
                prompt=extra_prompt,
                env_file=env_file,
            )
            companies = (
                filter_companies(generated_companies, only_names=req.companies)
                if generated_companies
                else load_companies(companies_path, only_names=req.companies)
            )
            custom_prompt = None

        if not companies:
            raise HTTPException(status_code=404, detail="No enabled companies matched your selection.")

        max_workers = int(os.getenv("WEB_MAX_WORKERS", "3"))
        report = agent.run(companies=companies, custom_prompt=custom_prompt, max_workers=max_workers)
        skipped_applied = tracker.filter_report(report) if req.skip_applied else 0
        markdown = format_markdown_report(report, min_rating=req.min_rating)
        jobs = report.all_jobs_sorted(min_rating=req.min_rating)
        a2ui_messages = build_a2ui_messages(
            report,
            min_rating=req.min_rating,
            skipped_applied=skipped_applied,
        )
        return WebSearchResponse(
            markdown=markdown,
            jobs_count=len(jobs),
            skipped_applied=skipped_applied,
            model=report.model,
            jobs=jobs,
            a2ui=a2ui_messages,
        )

    return router
