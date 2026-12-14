"""Console and file reporting (JSON + Markdown) for job evaluation results."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from job_matcher.models import FullRunReport


def _rating_style(rating: float) -> str:
    if rating >= 8.0:
        return "bold green"
    if rating >= 6.0:
        return "bold yellow"
    return "red"


def print_console_report(
    report: FullRunReport,
    min_rating: float = 0.0,
    console: Console | None = None,
) -> None:
    """Render a summary table and per-company status to the terminal."""
    out = console or Console()

    out.print(
        Panel.fit(
            f"[bold]Job Search Report[/bold]\n"
            f"Model: [cyan]{report.model}[/cyan] | "
            f"Tools: [cyan]url_context + {report.search_tool}[/cyan] | "
            f"Enterprise Mode: [cyan]{report.use_enterprise}[/cyan]",
            border_style="blue",
        )
    )

    jobs = report.all_jobs_sorted(min_rating=min_rating)
    if jobs:
        table = Table(title=f"Matched Jobs (rating >= {min_rating:g})", show_lines=True)
        table.add_column("Rating", justify="center", width=8)
        table.add_column("Company", style="bold")
        table.add_column("Role")
        table.add_column("Salary & Match")
        table.add_column("Location / Remote")
        table.add_column("URL", overflow="fold")

        for job in jobs:
            rating_str = f"[{_rating_style(job.overall_rating)}]{job.overall_rating:.1f}/10[/]"
            salary_str = f"{job.listed_salary}\n({job.salary_match})"
            loc_str = f"{job.location}\n[{job.remote_policy}]"
            table.add_row(
                rating_str,
                job.company,
                f"{job.title}\n[dim]{job.summary}[/dim]",
                salary_str,
                loc_str,
                job.job_url or "-",
            )
        out.print(table)
    else:
        out.print("[yellow]No jobs met the rating threshold.[/yellow]")

    status_table = Table(title="Company Portal Audit")
    status_table.add_column("Company", style="bold")
    status_table.add_column("Status")
    status_table.add_column("URLs Retrieved")
    status_table.add_column("Search Queries")
    status_table.add_column("Notes / Error", overflow="fold")

    for comp in report.company_reports:
        if comp.success:
            status_cell = "[green]OK[/green]"
            note_cell = comp.result.portal_notes if comp.result else ""
        else:
            status_cell = "[red]FAILED[/red]"
            note_cell = comp.error or "Unknown error"

        url_summary = ", ".join(
            f"{u.retrieved_url} ({u.status})" for u in comp.retrieved_urls
        ) or "-"
        query_summary = "; ".join(comp.web_search_queries) or "-"
        status_table.add_row(comp.company, status_cell, url_summary, query_summary, note_cell)

    out.print(status_table)


def format_markdown_report(report: FullRunReport, min_rating: float = 0.0) -> str:
    """Build a human-readable Markdown report sorted by job rating descending."""
    lines: list[str] = [
        "# Job Search Evaluation Report",
        "",
        f"- **Generated (UTC):** {report.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Model:** `{report.model}`",
        f"- **Tools Enabled:** `url_context`, `{report.search_tool}`",
        f"- **Enterprise / Vertex AI Mode:** `{report.use_enterprise}`",
        "",
    ]

    jobs = report.all_jobs_sorted(min_rating=min_rating)
    lines.append(f"## Top Matched Jobs ({len(jobs)} matching rating >= {min_rating:g})")
    lines.append("")

    if not jobs:
        lines.append("_No jobs matched the minimum rating threshold._")
        lines.append("")
    else:
        for idx, job in enumerate(jobs, start=1):
            lines.append(
                f"### {idx}. {job.title} — {job.company} ({job.overall_rating:.1f}/10 | {job.verdict})"
            )
            lines.append(f"- **URL:** {job.job_url or 'Not provided'}")
            lines.append(f"- **Location / Remote:** {job.location} ({job.remote_policy})")
            lines.append(f"- **Posted:** {job.posted_date}")
            lines.append(
                f"- **Salary:** {job.listed_salary} — **Match:** `{job.salary_match}`"
            )
            if job.salary_assessment:
                lines.append(f"- **Salary Assessment:** {job.salary_assessment}")
            if job.summary:
                lines.append(f"- **Summary:** {job.summary}")
            if job.strengths:
                lines.append("- **Strengths:**")
                for item in job.strengths:
                    lines.append(f"  - {item}")
            if job.gaps_or_risks:
                lines.append("- **Gaps / Risks:**")
                for item in job.gaps_or_risks:
                    lines.append(f"  - {item}")
            lines.append("")

    lines.append("## Company Portal & Grounding Audit")
    lines.append("")
    for comp in report.company_reports:
        lines.append(f"### {comp.company} (`{comp.portal_url}`)")
        if not comp.success:
            lines.append(f"- **Status:** Failed — `{comp.error}`")
            lines.append("")
            continue

        count = comp.result.jobs_found_count if comp.result else 0
        lines.append(f"- **Status:** Success ({count} job(s) evaluated)")
        if comp.result and comp.result.portal_notes:
            lines.append(f"- **Portal Notes:** {comp.result.portal_notes}")
        if comp.retrieved_urls:
            lines.append("- **URL Context Retrievals:**")
            for u in comp.retrieved_urls:
                lines.append(f"  - `{u.retrieved_url}` -> `{u.status}`")
        if comp.web_search_queries:
            lines.append(
                "- **Search Queries:** " + ", ".join(f"`{q}`" for q in comp.web_search_queries)
            )
        if comp.grounding_sources:
            lines.append("- **Grounding Web Sources:**")
            for src in comp.grounding_sources[:10]:
                label = src.title or src.domain or src.uri
                lines.append(f"  - [{label}]({src.uri})")
        lines.append("")

    return "\n".join(lines)


def save_reports(
    report: FullRunReport,
    output_dir: Path,
    min_rating: float = 0.0,
) -> tuple[Path, Path]:
    """Persist JSON and Markdown reports to output_dir and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.generated_at.strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"jobs_report_{stamp}.json"
    md_path = output_dir / f"jobs_report_{stamp}.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(
        format_markdown_report(report, min_rating=min_rating),
        encoding="utf-8",
    )
    return json_path, md_path
