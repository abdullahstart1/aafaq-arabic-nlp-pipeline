"""Fail when common secrets, virtual environments, or oversized files are present."""

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_SIZE = 95 * 1024 * 1024
IGNORED_SCAN_PARTS = {".git", ".venv", "__pycache__", ".ipynb_checkpoints"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".html", ".env", ".cff", ".ipynb"}
PATTERNS = {
    "OpenRouter key": re.compile(r"sk-or-v1-[A-Za-z0-9_-]{20,}"),
    "OpenAI key": re.compile(r"sk-[A-Za-z0-9_-]{30,}"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def main():
    problems = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in IGNORED_SCAN_PARTS for part in path.parts):
            continue
        relative = path.relative_to(ROOT)
        if path.stat().st_size > MAX_FILE_SIZE:
            problems.append(f"oversized file: {relative} ({path.stat().st_size / 1024**2:.1f} MiB)")
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore", ".env.example"}:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for label, pattern in PATTERNS.items():
                if pattern.search(content):
                    problems.append(f"possible {label}: {relative}")
            if path.suffix.lower() == ".md":
                for target in MARKDOWN_LINK.findall(content):
                    clean_target = target.strip().split("#", 1)[0]
                    if not clean_target or "://" in clean_target or clean_target.startswith("mailto:"):
                        continue
                    linked = (path.parent / clean_target).resolve()
                    if not linked.exists():
                        problems.append(f"broken local link in {relative}: {target}")

    forbidden_directories = [ROOT / "nlp_env", ROOT / ".venv", ROOT / "venv"]
    problems.extend(f"forbidden environment directory: {p.name}" for p in forbidden_directories if p.exists())

    if problems:
        print("Public-repository checks failed:")
        print("\n".join(f"- {problem}" for problem in problems))
        return 1
    print("Public-repository checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
