#!/usr/bin/env python3
"""Zero-dependency CLI search for the ChromBERT Engineering Handbook.

Supports combining structured frontmatter filters (--task, --status, --tag, --type)
with case-insensitive multi-keyword full-text matching (including unspaced CJK text).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

HANDBOOK_ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_frontmatter(text: str) -> dict[str, object]:
    """Extract simple scalar and inline-list YAML frontmatter fields."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}

    data: dict[str, object] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, raw_val = stripped.split(":", 1)
        val = raw_val.split("#", 1)[0].strip()
        if val.startswith("[") and val.endswith("]"):
            items = [
                item.strip().strip("'\"")
                for item in val[1:-1].split(",")
                if item.strip()
            ]
            data[key.strip()] = items
        else:
            data[key.strip()] = val.strip("'\"")
    return data


def classify_doc(rel: pathlib.Path) -> str:
    name = rel.name
    if rel.parts[0] == "contributing" and "templates" in rel.parts:
        return "template"
    if rel.parts[0] == "experiments" and name.startswith("EXP-"):
        return "exp"
    if rel.parts[0] == "postmortems" and name.startswith("PM-"):
        return "pm"
    if rel.parts[0] == "decisions" and name.startswith("ADR-"):
        return "adr"
    return "guide"


def extract_title(text: str, meta: dict[str, object], rel: pathlib.Path) -> str:
    if isinstance(meta.get("title"), str) and meta["title"]:
        return str(meta["title"])
    for line in text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            return m.group(1)
    return str(rel)


def task_matches(task_filter: str, tasks: object) -> bool:
    if not isinstance(tasks, list):
        return False
    tf = task_filter.lower()
    for t in tasks:
        tl = str(t).lower()
        if tl == tf or tl.startswith(f"{tf}-"):
            return True
    return False


def tag_matches(tag_filter: str, tags: object) -> bool:
    if not isinstance(tags, list):
        return False
    tf = tag_filter.lower()
    return any(tf in str(tag).lower() for tag in tags)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search ChromBERT Engineering Handbook by metadata and keywords."
    )
    parser.add_argument(
        "queries",
        nargs="*",
        help="Case-insensitive substring keywords (all must match within a document).",
    )
    parser.add_argument(
        "--task",
        help="Filter by frontmatter task (e.g. gep, ezh2, cistrome, eqtl, starr).",
    )
    parser.add_argument(
        "--status",
        help="Filter by exact frontmatter status (e.g. open, adopted, accepted, mitigated).",
    )
    parser.add_argument(
        "--tag",
        help="Filter by frontmatter tag substring (e.g. layernorm, bf16, dead-relu).",
    )
    parser.add_argument(
        "--type",
        choices=["exp", "pm", "adr", "guide"],
        help="Filter by document category.",
    )
    parser.add_argument(
        "--include-templates",
        action="store_true",
        help="Include contributing/templates/ files in results.",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=3,
        help="Maximum matching snippet lines shown per document (default: 3).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    md_files = sorted(HANDBOOK_ROOT.rglob("*.md"))
    queries = [q.lower() for q in args.queries if q]
    matches_found = 0

    for md_path in md_files:
        rel = md_path.relative_to(HANDBOOK_ROOT)
        doc_type = classify_doc(rel)
        if doc_type == "template" and not args.include_templates:
            continue
        if args.type and doc_type != args.type:
            continue

        text = md_path.read_text(encoding="utf-8")
        meta = parse_frontmatter(text)

        if args.task and not task_matches(args.task, meta.get("tasks")):
            continue
        if args.status and str(meta.get("status", "")).lower() != args.status.lower():
            continue
        if args.tag and not tag_matches(args.tag, meta.get("tags")):
            continue

        text_lower = text.lower()
        if queries and not all(q in text_lower for q in queries):
            continue

        matches_found += 1
        doc_id = str(meta.get("id", doc_type.upper()))
        title = extract_title(text, meta, rel)
        parts = [f"[{doc_id}] {rel}"]
        if meta.get("status"):
            parts.append(f"status={meta['status']}")
        if meta.get("git_commit"):
            parts.append(f"commit={meta['git_commit']}")
        if isinstance(meta.get("tasks"), list) and meta["tasks"]:
            parts.append(f"tasks={','.join(str(x) for x in meta['tasks'])}")
        print(" | ".join(parts))
        print(f"  {title}")

        if queries and args.max_lines > 0:
            shown = 0
            for lineno, line in enumerate(text.splitlines(), 1):
                ll = line.lower()
                if any(q in ll for q in queries):
                    snippet = line.strip()
                    if len(snippet) > 140:
                        snippet = snippet[:137] + "..."
                    print(f"  L{lineno}: {snippet}")
                    shown += 1
                    if shown >= args.max_lines:
                        break
        print()

    print(f"Matched {matches_found} document(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
