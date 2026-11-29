#!/usr/bin/env python3
"""Static privacy and secret scanner run before every commit and in CI."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("GitHub classic/fine-grained token", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("Windows user absolute path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+", re.IGNORECASE)),
    ("POSIX home path", re.compile(r"/(Users|home)/[A-Za-z0-9._-]+/")),
    (
        "Non-noreply email address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)(?!example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
]

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".yml", ".yaml", ".toml", ".json", ".cfg", ".ini",
    ".html", ".css", ".js", ".bat", ".sh", ".ps1", "",
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build", "data"}


def scan_files() -> list[str]:
    findings: list[str] = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        if path.resolve() == pathlib.Path(__file__).resolve():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for line_no, line in enumerate(content.splitlines(), start=1):
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    findings.append(f"[FILE] {rel}:{line_no} matched {label}")
    return findings


def scan_git_metadata() -> list[str]:
    findings: list[str] = []
    if not (ROOT / ".git").exists():
        return findings

    proc = subprocess.run(
        ["git", "log", "--format=%H %an <%ae>"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        for line in proc.stdout.strip().splitlines():
            for label, pattern in FORBIDDEN_PATTERNS:
                if pattern.search(line):
                    findings.append(f"[GIT-LOG] {line[:12]} matched {label}")

    rem = subprocess.run(
        ["git", "remote", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if rem.returncode == 0:
        for line in rem.stdout.splitlines():
            if "@" in line and "https://" in line:
                findings.append("[GIT-REMOTE] HTTPS remote URL embeds credentials")
    return findings


def main() -> int:
    issues = scan_files() + scan_git_metadata()
    if issues:
        print("PRIVACY AUDIT FAILED:")
        for item in issues:
            print(f"  - {item}")
        return 1
    print("Privacy & secret audit passed cleanly (0 findings).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
