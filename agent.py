"""Top-level agent entrypoint for the Job Search Assistant.

Usage:
    python agent.py --dry-run
    python agent.py
    python agent.py --company Stripe --min-rating 7.5
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly with `python agent.py` even without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from job_matcher.agent import JobSearchAgent  # noqa: E402
from job_matcher.cli import main  # noqa: E402

__all__ = ["JobSearchAgent", "main"]

if __name__ == "__main__":
    sys.exit(main())
