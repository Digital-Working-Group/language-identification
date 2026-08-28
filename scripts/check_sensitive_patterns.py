"""Pre-commit hook: block staged content that matches org-specific sensitive
identifier patterns (e.g. participant IDs) that generic secret scanners can't
recognize since they aren't shaped like credentials.

Usage (as a pre-commit hook, receives staged file paths as argv):
    python scripts/check_sensitive_patterns.py <file> [<file> ...]
"""

import re
import sys
from pathlib import Path

# Edit this to match your actual participant ID format before relying on
# this hook. Placeholder: 2-4 uppercase letters followed by 3-6 digits,
# e.g. HV1023 (matched case-insensitively so hv1023 is also caught).  # pragma: allowlist secret
PARTICIPANT_ID_PATTERN = re.compile(r"\b[A-Z]{2,4}\d{3,6}\b", re.IGNORECASE)

# Tokens that match the shape above but are known non-identifiers (package
# names, standards, etc.) rather than participant IDs. Extend as new false
# positives turn up.
EXCLUDED_TOKENS = {
    "iso639",  # python-iso639 dependency / ISO 639 language-code standard
}

# Add additional org-specific regexes here as (name, compiled pattern) pairs.
SENSITIVE_PATTERNS = [
    ("participant ID", PARTICIPANT_ID_PATTERN),
]

# Sample/ground-truth data is de-identified and intentionally checked in.
EXEMPT_PATHS = (
    "sample_files/",
    "ground_truth_files/",
    "data_dictionary/",
)


def is_exempt(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return any(exempt in normalized for exempt in EXEMPT_PATHS)


def check_file(path: str) -> list[str]:
    if is_exempt(path):
        return []

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeDecodeError):
        return []

    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "pragma: allowlist secret" in line:
            continue
        for name, pattern in SENSITIVE_PATTERNS:
            match = pattern.search(line)
            if match and match.group().lower() not in EXCLUDED_TOKENS:
                findings.append(
                    f"{path}:{lineno}: possible {name} ({match.group()!r})"
                )
    return findings


def main(argv: list[str]) -> int:
    all_findings = []
    for path in argv:
        all_findings.extend(check_file(path))

    if all_findings:
        print("check-sensitive-patterns: blocked commit, possible sensitive identifiers found:")
        for finding in all_findings:
            print(f"  {finding}")
        print(
            "\nIf this is a real identifier, remove it. If it's a false positive, "
            "add '# pragma: allowlist secret' on that line or adjust "
            "SENSITIVE_PATTERNS/EXEMPT_PATHS in scripts/check_sensitive_patterns.py."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
