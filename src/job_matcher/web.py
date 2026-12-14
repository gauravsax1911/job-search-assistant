"""Modern A2UI-powered Web UI and Markdown API routes for the Job Search Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from job_matcher.agent import JobSearchAgent
from job_matcher.config import filter_companies, load_companies
from job_matcher.models import FullRunReport, JobEvaluation
from job_matcher.reporter import format_markdown_report


def build_a2ui_messages(
    report: FullRunReport,
    min_rating: float = 0.0,
    surface_id: str = "job-results",
) -> list[dict[str, Any]]:
    """Build A2UI v0.8-style surfaceUpdate, dataModelUpdate, and beginRendering messages."""
    jobs = report.all_jobs_sorted(min_rating=min_rating)
    components: list[dict[str, Any]] = []
    root_children: list[str] = ["header-row"]

    top_rating = f"{jobs[0].overall_rating:.1f}/10" if jobs else "-"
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
                        "text": {"literalString": f"Matched Roles ({len(jobs)})"},
                        "usageHint": "h2",
                    }
                },
            },
            {
                "id": "header-meta",
                "component": {
                    "Text": {
                        "text": {"literalString": f"Top: {top_rating} · {report.model}"},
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
                                f"No jobs met minimum rating {min_rating:.1f}. "
                                "Try lowering the rating slider or broadening your prompt."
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
        if job.job_url:
            card_children.append(f"{prefix}-actions")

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
        if job.job_url:
            components.extend(
                [
                    {
                        "id": f"{prefix}-actions",
                        "component": {
                            "Row": {
                                "distribution": "end",
                                "children": {"explicitList": [f"{prefix}-btn"]},
                            }
                        },
                    },
                    {
                        "id": f"{prefix}-btn",
                        "component": {
                            "Button": {
                                "child": f"{prefix}-btn-label",
                                "primary": True,
                                "action": {
                                    "name": "open_url",
                                    "context": [
                                        {"key": "url", "value": {"literalString": job.job_url}}
                                    ],
                                },
                            }
                        },
                    },
                    {
                        "id": f"{prefix}-btn-label",
                        "component": {
                            "Text": {"text": {"literalString": "Open Posting ↗"}, "usageHint": "body"}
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
  <title>AI Job Search Assistant · A2UI</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #070b14;
      --card: rgba(17, 24, 39, 0.78);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --emerald: #34d399;
      --amber: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.14), transparent 38%),
        radial-gradient(circle at 85% 15%, rgba(129, 140, 248, 0.15), transparent 40%),
        radial-gradient(circle at 50% 90%, rgba(52, 211, 153, 0.08), transparent 45%),
        var(--bg);
      line-height: 1.6;
      padding: 32px 16px 64px;
    }
    .container { max-width: 980px; margin: 0 auto; }
    .hero {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 24px;
    }
    .badge-live {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 12px;
      border-radius: 999px;
      background: rgba(52, 211, 153, 0.1);
      border: 1px solid rgba(52, 211, 153, 0.28);
      color: var(--emerald);
      font-size: 0.8rem;
      font-weight: 600;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--emerald);
      box-shadow: 0 0 10px var(--emerald);
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.85); }
    }
    h1 {
      margin: 0 0 6px;
      font-size: clamp(1.6rem, 3vw, 2.2rem);
      letter-spacing: -0.02em;
      background: linear-gradient(135deg, #f8fafc 20%, #38bdf8 65%, #a5b4fc 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .subtitle { color: var(--muted); margin: 0; font-size: 0.96rem; max-width: 660px; }
    .card {
      background: var(--card);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 22px;
      margin-bottom: 22px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .preset-chip {
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid var(--border);
      color: #cbd5e1;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.8rem;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .preset-chip:hover { border-color: var(--accent); color: var(--text); transform: translateY(-1px); }
    label { display: block; font-weight: 600; margin-bottom: 8px; font-size: 0.88rem; color: #e2e8f0; }
    textarea, input[type="text"] {
      width: 100%;
      background: rgba(7, 11, 20, 0.8);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 0.95rem;
      font-family: inherit;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    textarea:focus, input[type="text"]:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.15);
    }
    textarea { min-height: 112px; resize: vertical; }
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
      background: rgba(7, 11, 20, 0.8);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
    }
    input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
    .range-pill {
      min-width: 48px;
      text-align: center;
      font-weight: 700;
      font-size: 0.9rem;
      color: var(--accent);
      font-family: "JetBrains Mono", monospace;
    }
    .actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 18px; }
    button.btn {
      border: none;
      border-radius: 10px;
      padding: 11px 18px;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .btn-primary {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      color: #04101f;
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.25);
    }
    .btn-primary:hover { filter: brightness(1.08); transform: translateY(-1px); }
    .btn-secondary {
      background: rgba(51, 65, 85, 0.65);
      border: 1px solid var(--border) !important;
      color: var(--text);
    }
    .btn-secondary:hover { background: rgba(71, 85, 105, 0.85); }
    button:disabled { opacity: 0.55; cursor: not-allowed; transform: none !important; }
    .hint { color: var(--muted); font-size: 0.8rem; margin-left: auto; }
    .loader {
      display: none;
      align-items: center;
      gap: 12px;
      margin-top: 16px;
      padding: 12px 14px;
      border-radius: 10px;
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.22);
      color: #bae6fd;
      font-size: 0.9rem;
    }
    .spinner {
      width: 18px;
      height: 18px;
      border: 2.5px solid rgba(56, 189, 248, 0.25);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .error {
      display: none;
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 10px;
      background: rgba(251, 113, 133, 0.1);
      border: 1px solid rgba(251, 113, 133, 0.3);
      color: #fecdd3;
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
      background: rgba(7, 11, 20, 0.8);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--border);
      gap: 4px;
      flex-wrap: wrap;
    }
    .tab-btn {
      background: transparent;
      border: none;
      color: var(--muted);
      padding: 7px 14px;
      border-radius: 7px;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: rgba(56, 189, 248, 0.18); color: var(--accent); }

    /* Native A2UI Component Styles */
    .a2ui-col { display: flex; flex-direction: column; gap: 12px; }
    .a2ui-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    .a2ui-row-between { justify-content: space-between; }
    .a2ui-row-end { justify-content: flex-end; }
    .a2ui-card {
      background: rgba(7, 11, 20, 0.72);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }
    .a2ui-card:hover { border-color: rgba(56, 189, 248, 0.42); transform: translateY(-1px); }
    .a2ui-h2 { font-size: 1.25rem; font-weight: 700; margin: 0; }
    .a2ui-h3 { font-size: 1.06rem; font-weight: 700; margin: 0; color: var(--text); }
    .a2ui-caption { font-size: 0.85rem; color: var(--muted); }
    .a2ui-body { font-size: 0.93rem; color: #e2e8f0; }
    .a2ui-badge {
      font-family: "JetBrains Mono", monospace;
      font-weight: 700;
      font-size: 0.88rem;
      padding: 5px 11px;
      border-radius: 8px;
      background: rgba(52, 211, 153, 0.15);
      color: var(--emerald);
      border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .a2ui-strength {
      font-size: 0.86rem;
      color: #a7f3d0;
      background: rgba(16, 185, 129, 0.08);
      border: 1px solid rgba(16, 185, 129, 0.22);
      padding: 8px 12px;
      border-radius: 8px;
    }
    .a2ui-gap {
      font-size: 0.86rem;
      color: #fde68a;
      background: rgba(245, 158, 11, 0.08);
      border: 1px solid rgba(245, 158, 11, 0.22);
      padding: 8px 12px;
      border-radius: 8px;
    }
    .a2ui-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 15px;
      border-radius: 8px;
      background: rgba(56, 189, 248, 0.15);
      border: 1px solid rgba(56, 189, 248, 0.38);
      color: var(--accent);
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .a2ui-btn:hover { background: rgba(56, 189, 248, 0.26); }

    .markdown-body h1, .markdown-body h2, .markdown-body h3 { color: #e2e8f0; }
    .markdown-body a { color: var(--accent); word-break: break-all; }
    .markdown-body code {
      background: rgba(7, 11, 20, 0.9);
      padding: 2px 6px;
      border-radius: 4px;
      font-family: "JetBrains Mono", monospace;
      font-size: 0.86em;
    }
    .markdown-body table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.88rem; }
    .markdown-body th, .markdown-body td { border: 1px solid var(--border); padding: 8px; text-align: left; }
    .markdown-body th { background: rgba(7, 11, 20, 0.9); }
    pre.raw-code {
      background: rgba(7, 11, 20, 0.9);
      border: 1px solid var(--border);
      padding: 16px;
      border-radius: 10px;
      overflow-x: auto;
      white-space: pre-wrap;
      font-family: "JetBrains Mono", monospace;
      font-size: 0.82rem;
      color: #cbd5e1;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <div>
        <h1>AI Job Search Assistant</h1>
        <p class="subtitle">Powered by Gemini Web Grounding &amp; rendered via <strong>A2UI</strong> (Agent-to-User Interface) + Markdown.</p>
      </div>
      <div class="badge-live"><span class="dot"></span> A2UI · Gemini Grounding</div>
    </div>

    <div class="card">
      <div class="presets">
        <span class="preset-chip" onclick="usePreset('Java / Spring Boot SDE-2 with 3.5 years experience in Bengaluru or Pune, 25-35 LPA INR, check Razorpay and Flipkart for roles posted in the last 7 days.')">SDE-2 Java · Fintech</span>
        <span class="preset-chip" onclick="usePreset('AI Engineer / Agentic Systems (Google ADK, FastAPI, Python) with 3.5 years experience in Bengaluru or Remote, 28-40 LPA INR, check Swiggy, Postman, and Groww.')">AI / Agentic Systems</span>
        <span class="preset-chip" onclick="usePreset('Full-Stack Software Engineer (TypeScript, Angular, Java, GCP) in India, 25-35 LPA INR, check PhonePe and Freshworks.')">Full-Stack · India</span>
      </div>

      <label for="prompt">Your Job Search Prompt</label>
      <textarea id="prompt" placeholder="Example: Java/Spring Boot SDE-2 with 3.5 years experience in Bengaluru, 25-35 LPA INR, check Razorpay and Flipkart for roles posted in the last 7 days."></textarea>

      <div class="controls-grid">
        <div>
          <label for="minRating">Minimum Fit Rating</label>
          <div class="range-wrap">
            <input id="minRating" type="range" min="0" max="10" step="0.5" value="6.0" oninput="document.getElementById('ratingVal').textContent = parseFloat(this.value).toFixed(1)" />
            <span id="ratingVal" class="range-pill">6.0</span>
          </div>
        </div>
        <div>
          <label for="companies">Optional Company Filter (comma-separated)</label>
          <input id="companies" type="text" placeholder="e.g. Razorpay, Swiggy, PhonePe" />
        </div>
      </div>

      <div class="actions">
        <button id="btnPrompt" class="btn btn-primary" onclick="runSearch(false)">Search with Prompt</button>
        <button id="btnDefault" class="btn btn-secondary" onclick="runSearch(true)">Run Default Search</button>
        <span class="hint">Tip: Press Ctrl + Enter to search</span>
      </div>

      <div id="loader" class="loader">
        <div class="spinner"></div>
        <span id="loaderText">Searching company portals with Gemini... 0.0s</span>
      </div>
      <div id="error" class="error"></div>
    </div>

    <div id="resultCard" class="card" style="display:none;">
      <div class="toolbar">
        <div class="tabs">
          <button id="tabA2ui" class="tab-btn active" onclick="switchTab('a2ui')">A2UI Surface</button>
          <button id="tabMd" class="tab-btn" onclick="switchTab('md')">Markdown View</button>
          <button id="tabRaw" class="tab-btn" onclick="switchTab('raw')">Raw Markdown</button>
          <button id="tabJson" class="tab-btn" onclick="switchTab('json')">A2UI JSON</button>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button id="copyBtn" class="btn btn-secondary" onclick="copyMarkdown()">Copy Markdown</button>
          <button class="btn btn-secondary" onclick="downloadMarkdown()">Download .md</button>
        </div>
      </div>

      <div id="a2uiSurface"></div>
      <div id="renderedMd" class="markdown-body" style="display:none;"></div>
      <pre id="rawMd" class="raw-code" style="display:none;"></pre>
      <pre id="rawA2ui" class="raw-code" style="display:none;"></pre>
    </div>
  </div>

  <script>
    let latestMarkdown = "";
    let timerId = null;

    function usePreset(text) {
      document.getElementById("prompt").value = text;
    }

    document.getElementById("prompt").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runSearch(false);
    });

    function switchTab(tab) {
      document.getElementById("tabA2ui").classList.toggle("active", tab === "a2ui");
      document.getElementById("tabMd").classList.toggle("active", tab === "md");
      document.getElementById("tabRaw").classList.toggle("active", tab === "raw");
      document.getElementById("tabJson").classList.toggle("active", tab === "json");
      document.getElementById("a2uiSurface").style.display = tab === "a2ui" ? "block" : "none";
      document.getElementById("renderedMd").style.display = tab === "md" ? "block" : "none";
      document.getElementById("rawMd").style.display = tab === "raw" ? "block" : "none";
      document.getElementById("rawA2ui").style.display = tab === "json" ? "block" : "none";
    }

    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    // Lightweight A2UI Client Renderer (processes surfaceUpdate, dataModelUpdate, beginRendering)
    function renderA2UIMessages(messages, mountEl) {
      const surfaces = {};
      let renderTarget = null;

      for (const msg of messages || []) {
        if (msg.surfaceUpdate) {
          const { surfaceId, components } = msg.surfaceUpdate;
          surfaces[surfaceId] = surfaces[surfaceId] || { components: {}, data: {} };
          for (const item of components || []) {
            surfaces[surfaceId].components[item.id] = item.component;
          }
        } else if (msg.dataModelUpdate) {
          const { surfaceId, contents } = msg.dataModelUpdate;
          surfaces[surfaceId] = surfaces[surfaceId] || { components: {}, data: {} };
          surfaces[surfaceId].data[msg.dataModelUpdate.path || "/"] = contents || [];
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
          for (const childId of (def.Column.children?.explicitList || [])) {
            el.appendChild(buildNode(childId));
          }
          return el;
        }
        if (def.Row) {
          const el = document.createElement("div");
          el.className = "a2ui-row";
          if (def.Row.distribution === "spaceBetween") el.classList.add("a2ui-row-between");
          if (def.Row.distribution === "end") el.classList.add("a2ui-row-end");
          for (const childId of (def.Row.children?.explicitList || [])) {
            el.appendChild(buildNode(childId));
          }
          return el;
        }
        if (def.Card) {
          const el = document.createElement("div");
          el.className = "a2ui-card";
          if (def.Card.child) el.appendChild(buildNode(def.Card.child));
          return el;
        }
        if (def.Text) {
          const textVal = def.Text.text?.literalString || "";
          const hint = def.Text.usageHint || "body";
          const el = document.createElement("div");
          el.className = `a2ui-${hint}`;
          el.textContent = textVal;
          return el;
        }
        if (def.Button) {
          const btn = document.createElement("button");
          btn.className = "a2ui-btn";
          if (def.Button.child) btn.appendChild(buildNode(def.Button.child));
          const action = def.Button.action;
          if (action?.name === "open_url") {
            const urlEntry = (action.context || []).find(c => c.key === "url");
            const url = urlEntry?.value?.literalString;
            if (url) btn.onclick = () => window.open(url, "_blank", "noopener,noreferrer");
          }
          return btn;
        }
        return document.createTextNode("");
      }

      mountEl.appendChild(buildNode(renderTarget.root));
    }

    async function runSearch(useDefault) {
      const prompt = document.getElementById("prompt").value.trim();
      const minRating = parseFloat(document.getElementById("minRating").value || "0");
      const companiesRaw = document.getElementById("companies").value.trim();
      const companies = companiesRaw ? companiesRaw.split(",").map(s => s.trim()).filter(Boolean) : null;

      const loader = document.getElementById("loader");
      const loaderText = document.getElementById("loaderText");
      const errorEl = document.getElementById("error");
      const resultCard = document.getElementById("resultCard");
      errorEl.style.display = "none";

      if (!useDefault && !prompt) {
        errorEl.textContent = "Please enter a job search prompt, pick a preset above, or click 'Run Default Search'.";
        errorEl.style.display = "block";
        return;
      }

      document.getElementById("btnPrompt").disabled = true;
      document.getElementById("btnDefault").disabled = true;
      loader.style.display = "flex";
      resultCard.style.display = "none";

      const start = performance.now();
      timerId = setInterval(() => {
        const secs = ((performance.now() - start) / 1000).toFixed(1);
        loaderText.textContent = `Searching company portals with Gemini... ${secs}s`;
      }, 100);

      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, use_default: useDefault, min_rating: minRating, companies }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Search failed.");

        latestMarkdown = data.markdown || "";
        renderA2UIMessages(data.a2ui || [], document.getElementById("a2uiSurface"));
        document.getElementById("rawMd").textContent = latestMarkdown;
        document.getElementById("rawA2ui").textContent = JSON.stringify(data.a2ui || [], null, 2);
        document.getElementById("renderedMd").innerHTML = window.marked
          ? window.marked.parse(latestMarkdown)
          : `<pre>${escapeHtml(latestMarkdown)}</pre>`;

        switchTab("a2ui");
        resultCard.style.display = "block";
      } catch (err) {
        errorEl.textContent = err.message || String(err);
        errorEl.style.display = "block";
      } finally {
        clearInterval(timerId);
        loader.style.display = "none";
        document.getElementById("btnPrompt").disabled = false;
        document.getElementById("btnDefault").disabled = false;
      }
    }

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
    """Markdown, job cards, and A2UI surface messages for POST /api/search."""

    markdown: str
    jobs_count: int
    model: str
    jobs: list[JobEvaluation] = Field(default_factory=list)
    a2ui: list[dict[str, Any]] = Field(default_factory=list)


def build_web_router(
    profile_path: Path = Path("config/profile.yaml"),
    companies_path: Path = Path("config/companies.yaml"),
    env_file: Optional[Path] = Path(".env"),
) -> APIRouter:
    """Create FastAPI router serving the A2UI Web UI (GET /) and search API (POST /api/search)."""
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
        a2ui_messages = build_a2ui_messages(report, min_rating=req.min_rating)
        return WebSearchResponse(
            markdown=markdown,
            jobs_count=len(jobs),
            model=report.model,
            jobs=jobs,
            a2ui=a2ui_messages,
        )

    return router
