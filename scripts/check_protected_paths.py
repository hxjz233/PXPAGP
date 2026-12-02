from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TextIO


ROOT_DIR = Path(__file__).resolve().parents[1]
PROTECTED_PREFIXES = ("src/PXP_infra/",)
ALLOW_ENV = "AGP_ALLOW_PROTECTED_CHANGES"
REASON_ENV = "AGP_PROTECTED_CHANGE_REASON"


def normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def find_protected_paths(paths: Iterable[str]) -> list[str]:
    protected: set[str] = set()
    folded_prefixes = tuple(prefix.casefold() for prefix in PROTECTED_PREFIXES)
    for raw_path in paths:
        path = normalize_repo_path(raw_path)
        folded_path = path.casefold()
        if any(folded_path == prefix.rstrip("/") or folded_path.startswith(prefix) for prefix in folded_prefixes):
            protected.add(path)
    return sorted(protected)


def staged_paths(repo_root: Path = ROOT_DIR) -> list[str]:
    result = subprocess.run(
        [
            "git",
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACDMRTUXB",
            "-z",
            "--",
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    return [os.fsdecode(item) for item in result.stdout.split(b"\0") if item]


def check_paths(
    paths: Iterable[str],
    *,
    environ: Mapping[str, str] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    protected = find_protected_paths(paths)
    if not protected:
        return 0

    environment = os.environ if environ is None else environ
    allow = environment.get(ALLOW_ENV, "").strip().casefold() in {"1", "true", "yes"}
    reason = environment.get(REASON_ENV, "").strip()
    if allow and reason:
        print(f"Protected-path override accepted: {reason}", file=stdout)
        for path in protected:
            print(f"  {path}", file=stdout)
        return 0

    print("Commit blocked: staged changes touch protected existing code:", file=stderr)
    for path in protected:
        print(f"  {path}", file=stderr)
    print(
        "Proceed only after explicit user authorization by setting both "
        f"{ALLOW_ENV}=1 and {REASON_ENV}=<authorization reason> for that commit.",
        file=stderr,
    )
    if allow and not reason:
        print(f"The override flag was set, but {REASON_ENV} was empty.", file=stderr)
    return 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reject staged changes to protected AGP repository paths.")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Check paths currently staged in Git. This is the pre-commit hook mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.staged:
        print("No check selected; pass --staged.", file=sys.stderr)
        return 2
    try:
        paths = staged_paths()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Unable to inspect staged paths: {error}", file=sys.stderr)
        return 2
    return check_paths(paths)


if __name__ == "__main__":
    raise SystemExit(main())
