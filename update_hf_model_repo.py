#!/usr/bin/env python3
"""Update the Hugging Face model card, license, and streaming analysis.

Uploads only documentation and license files. Model weights and evaluation
JSON files already in the repo are left untouched.

Usage:
    uv run --all-extras python update_hf_model_repo.py --dry-run
    uv run --all-extras python update_hf_model_repo.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ID = "obadx/muaalem-fastconformer-base-v1"
DEFAULT_TEMPLATE = SCRIPT_DIR / "docs/hf_model_card_append.md"
DEFAULT_ANALYSIS = SCRIPT_DIR / "docs/streaming_analysis.md"
DEFAULT_LICENSE = SCRIPT_DIR.parent / "quran-muaalem" / "LICENSE"
DEFAULT_NOTICE = SCRIPT_DIR.parent / "quran-muaalem" / "NOTICE"
DEFAULT_OUTPUT = SCRIPT_DIR / "README.hf.generated.md"
SECTION_START = "<!-- QML-STREAMING-SECTIONS:START -->"
SECTION_END = "<!-- QML-STREAMING-SECTIONS:END -->"


def load_token() -> str | None:
    """Load HF_TOKEN from the repository .env file."""
    from dotenv import load_dotenv

    load_dotenv(SCRIPT_DIR / ".env")
    return os.environ.get("HF_TOKEN")


def split_frontmatter(text: str) -> tuple[dict, str]:
    """Return the YAML frontmatter and the README body."""
    if text.startswith("---\n"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            frontmatter = yaml.safe_load(parts[1]) or {}
            return frontmatter, parts[2]
    return {}, text


def prepare_frontmatter(frontmatter: dict) -> dict:
    """Keep the existing metadata and add the QML/model-card fields."""
    frontmatter = dict(frontmatter)
    tags = list(frontmatter.get("tags") or [])
    for tag in ("streaming", "litert", "quran", "arabic", "fastconformer"):
        if tag not in tags:
            tags.append(tag)
    frontmatter["tags"] = tags
    frontmatter["license"] = "other"
    frontmatter["license_name"] = "qml-1.0"
    frontmatter["license_link"] = "LICENSE"
    return frontmatter


def build_readme(
    template: str,
    analysis: str,
    existing_readme: str,
) -> str:
    """Build the final README with preserved YAML frontmatter."""
    if "{{STREAMING_ANALYSIS}}" not in template:
        raise ValueError("The README template is missing {{STREAMING_ANALYSIS}}.")

    frontmatter, body = split_frontmatter(existing_readme)
    frontmatter = prepare_frontmatter(frontmatter)
    yaml_text = yaml.safe_dump(
        frontmatter,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).strip()

    # Keep everything the auto-generated model card already has, including the
    # training-loss table, but replace only our previous appended block.
    if SECTION_START in body:
        body = body.split(SECTION_START, 1)[0].rstrip()
    body = body.strip()

    # The analysis file is a standalone document with its own h1.  Demote its
    # headings by one level when embedding it in the model card.
    embedded = "\n".join(
        f"#{line}" if line.startswith("#") else line
        for line in analysis.strip().splitlines()
    )
    section = template.replace("{{STREAMING_ANALYSIS}}", embedded).strip()
    appended = f"{SECTION_START}\n\n{section}\n\n{SECTION_END}"

    if body:
        body = f"{body}\n\n{appended}"
    else:
        body = appended
    return f"---\n{yaml_text}\n---\n\n{body}\n"


def fetch_existing_readme(repo_id: str, token: str | None) -> str:
    """Fetch the current README so its frontmatter can be preserved."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename="README.md",
            token=token,
        )
        return Path(path).read_text(encoding="utf-8")
    except Exception as exc:
        print(f"Could not fetch existing README ({exc}); using new frontmatter.")
        return ""


def upload_files(
    repo_id: str,
    public: bool,
    readme: str,
    license_path: Path,
    notice_path: Path,
    analysis_path: Path,
    token: str,
) -> None:
    """Upload the generated README, license, notice, and analysis."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    user = api.whoami()
    print(f"Authenticated as: {user.get('name') or user.get('email')}")
    api.create_repo(repo_id=repo_id, private=not public, exist_ok=True)
    print(f"Repo: https://huggingface.co/{repo_id}")

    uploads = [
        ("README.md", readme.encode("utf-8")),
        ("LICENSE", license_path),
        ("NOTICE", notice_path),
        ("STREAMING_ANALYSIS.md", analysis_path),
    ]
    for name, source in uploads:
        print(f"Uploading {name}...")
        api.upload_file(
            path_or_fileobj=source,
            path_in_repo=name,
            repo_id=repo_id,
        )
        print(f"  https://huggingface.co/{repo_id}/blob/main/{name}")

    files = api.list_repo_files(repo_id=repo_id)
    if "model.safetensors" not in files:
        raise RuntimeError("model.safetensors is missing after the update.")
    print("Verified: model.safetensors is still present.")


def main() -> None:
    """Generate and optionally upload the HF model documentation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--license", type=Path, default=DEFAULT_LICENSE)
    parser.add_argument("--notice", type=Path, default=DEFAULT_NOTICE)
    parser.add_argument("--output-readme", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the README locally without uploading.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create the repo as public if it does not exist.",
    )
    args = parser.parse_args()

    for path in (args.template, args.analysis, args.license, args.notice):
        if not path.exists():
            raise FileNotFoundError(path)

    token = load_token()
    existing = fetch_existing_readme(args.repo_id, token)
    readme = build_readme(
        args.template.read_text(encoding="utf-8"),
        args.analysis.read_text(encoding="utf-8"),
        existing,
    )
    args.output_readme.write_text(readme, encoding="utf-8")
    print(f"Wrote {args.output_readme}")

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        print(f"  license: {args.license} ({args.license.stat().st_size} bytes)")
        print(f"  notice:  {args.notice} ({args.notice.stat().st_size} bytes)")
        print(
            f"  analysis: {args.analysis} "
            f"({args.analysis.stat().st_size} bytes)"
        )
        return

    if not token:
        raise SystemExit("HF_TOKEN not found in .env; cannot upload.")
    upload_files(
        repo_id=args.repo_id,
        public=args.public,
        readme=readme,
        license_path=args.license,
        notice_path=args.notice,
        analysis_path=args.analysis,
        token=token,
    )


if __name__ == "__main__":
    main()
