"""Guards against committing machine-specific or secret material."""

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Patterns that should never appear in tracked text files.
FORBIDDEN = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),  # GitHub tokens
    re.compile(r"hf_[A-Za-z0-9]{30,}"),  # Hugging Face tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"[A-Za-z]:\\?Users\\?[A-Za-z0-9_.-]+"),  # Windows home paths
    re.compile(r"/home/[a-z_][a-z0-9_-]+/"),  # Linux home paths
]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".json", ".sh"}


def _tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [REPO / line for line in out.splitlines() if line]


def test_no_secrets_or_machine_paths_in_tracked_files() -> None:
    offenders = []
    for path in _tracked_files():
        if path.suffix not in TEXT_SUFFIXES or path.name == "test_repo_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN:
            if pat.search(text):
                offenders.append(f"{path.relative_to(REPO)}: {pat.pattern}")
    assert not offenders, "forbidden content found:\n" + "\n".join(offenders)


def test_no_large_files_tracked() -> None:
    limit = 1_000_000  # 1 MB; datasets and weights never go in git
    big = [
        str(p.relative_to(REPO))
        for p in _tracked_files()
        if p.is_file() and p.stat().st_size > limit
    ]
    assert not big, f"files over 1 MB are tracked: {big}"
