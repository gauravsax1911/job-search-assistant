"""Command-line interface for the Job Search Assistant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel

from job_matcher.agent import JobSearchAgent
from job_matcher.config import filter_companies, load_companies
from job_matcher.reporter import print_console_report, save_reports
from job_matcher.tracker import DEFAULT_APPLIED_PATH, AppliedJobsTracker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-matcher",
        description="Fetch and rate jobs from company portals using Gemini URL Context & Enterprise Web Search.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("config/profile.yaml"),
        help="Path to candidate profile YAML (default: config/profile.yaml).",
    )
    parser.add_argument(
        "--companies",
        type=Path,
        default=Path("config/companies.yaml"),
        help="Path to companies YAML (default: config/companies.yaml).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Optional path to .env file (default: .env).",
    )
    parser.add_argument(
        "--company",
        action="append",
        dest="only_companies",
        help="Filter to specific company name (repeatable).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Inline prompt override for job fetching & matching.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Read prompt override from a text/markdown file.",
    )
    parser.add_argument(
        "--from-prompt",
        type=str,
        default=None,
        help="Dynamically generate candidate profile (and target companies) from a natural-language prompt instead of YAML.",
    )
    parser.add_argument(
        "--from-prompt-file",
        type=Path,
        default=None,
        help="Read the dynamic config prompt from a text/markdown file instead of YAML.",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=0.0,
        help="Minimum rating (1-10) to include in displayed/saved matched jobs.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Max parallel company evaluations (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory to write JSON and Markdown reports (default: output).",
    )
    parser.add_argument(
        "--no-structured-output",
        action="store_true",
        help="Disable response_schema and parse JSON from text response instead.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs, print tool setup and generated prompts without calling Gemini.",
    )
    parser.add_argument(
        "--applied-file",
        type=Path,
        default=DEFAULT_APPLIED_PATH,
        help="Path to applied jobs JSON tracker (default: data/applied_jobs.json).",
    )
    parser.add_argument(
        "--include-applied",
        action="store_true",
        help="Include jobs already marked as applied instead of skipping them.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    console = Console()
    args = build_parser().parse_args(argv)

    try:
        use_structured = False if args.no_structured_output else None
        dynamic_prompt = args.from_prompt
        if args.from_prompt_file is not None:
            dynamic_prompt = args.from_prompt_file.read_text(encoding="utf-8")

        if dynamic_prompt is not None:
            console.print("[cyan]Generating profile and target companies from prompt...[/cyan]")
            agent, generated_companies = JobSearchAgent.from_prompt(
                prompt=dynamic_prompt,
                env_file=args.env_file,
                use_structured_output=use_structured,
            )
            if generated_companies:
                companies = filter_companies(generated_companies, only_names=args.only_companies)
            else:
                companies = load_companies(args.companies, only_names=args.only_companies)
        else:
            agent = JobSearchAgent.from_configs(
                profile_path=args.profile,
                env_file=args.env_file,
                use_structured_output=use_structured,
            )
            companies = load_companies(args.companies, only_names=args.only_companies)

        settings = agent.settings
        if not companies:
            console.print("[red]No enabled companies matched your selection.[/red]")
            return 1

        custom_prompt = args.prompt
        if args.prompt_file is not None:
            custom_prompt = args.prompt_file.read_text(encoding="utf-8")

        tools = agent.tools()

        if args.dry_run:
            console.print(
                Panel.fit(
                    f"[bold green]Dry Run Validated[/bold green]\n"
                    f"Model: {settings.model}\n"
                    f"Enterprise Mode: {settings.use_enterprise} "
                    f"(project={settings.project}, location={settings.location})\n"
                    f"Tools: {[k for t in tools for k, v in t.model_dump(exclude_none=True).items()]}\n"
                    f"Companies ({len(companies)}): {', '.join(c.name for c in companies)}",
                    border_style="green",
                )
            )
            sample_prompt = agent.build_prompt(companies[0], custom_prompt=custom_prompt)
            console.print(Panel(sample_prompt, title=f"Sample Prompt ({companies[0].name})"))
            return 0

        # Validate client creation before fanning out across companies
        _ = agent.client
        console.print(
            f"[cyan]Evaluating {len(companies)} company portal(s) with {settings.model} "
            f"(url_context + {settings.search_tool})...[/cyan]"
        )
        report = agent.run(
            companies=companies,
            custom_prompt=custom_prompt,
            max_workers=args.max_workers,
        )
        if not args.include_applied:
            tracker = AppliedJobsTracker(args.applied_file)
            skipped = tracker.filter_report(report)
            if skipped:
                console.print(f"[dim]Skipped {skipped} already-applied job(s).[/dim]")
        print_console_report(report, min_rating=args.min_rating, console=console)
        json_path, md_path = save_reports(
            report, output_dir=args.output_dir, min_rating=args.min_rating
        )
        console.print(
            f"\n[bold green]Reports saved:[/bold green]\n"
            f"  JSON: {json_path}\n"
            f"  Markdown: {md_path}"
        )
        any_failed = any(not r.success for r in report.company_reports)
        return 2 if any_failed and not any(r.success for r in report.company_reports) else 0
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
