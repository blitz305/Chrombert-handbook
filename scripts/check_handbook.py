#!/usr/bin/env python3
"""Zero-dependency linter for the ChromBERT Engineering Handbook.

Checks:
1. All internal relative Markdown links and #heading anchors resolve within handbook/.
2. Required YAML frontmatter keys, ID prefixes, and enum values for EXP / PM / ADR files.
3. Orphan record check: every EXP / PM / ADR record is linked from both its directory README.md and root README.md.
4. Unused asset check: every file in handbook/assets/ is referenced by at least one Markdown file.
5. Accidental leakage of secrets (tokens, private keys) or non-local public IPv4 addresses.
"""

from __future__ import annotations

import pathlib
import re
import sys
import urllib.parse

HANDBOOK_ROOT = pathlib.Path(__file__).resolve().parent.parent

EXP_STATUS = {"proposed", "running", "adopted", "partial", "rejected", "superseded"}
PM_STATUS = {"open", "mitigated", "resolved", "wontfix"}
PM_SEVERITY = {"high", "medium", "low"}
ADR_STATUS = {"proposed", "accepted", "deprecated", "superseded"}

SECRET_PATTERNS = [
    ("GitHub classic PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained PAT", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("API secret key (sk-)", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
]

IPV4_PATTERN = re.compile(r"(?:^|(?<![\d.]))(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])")
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def strip_fenced_code(text: str) -> str:
    """Replace fenced code blocks with empty lines while preserving line count."""
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        m = re.match(r"^(`{3,}|~{3,})", stripped)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append("")
                continue
            if marker[0] == fence_char and len(marker) >= fence_len and stripped[len(marker) :].strip() == "":
                in_fence = False
                out_lines.append("")
                continue
        out_lines.append("" if in_fence else line)
    return "\n".join(out_lines)


def github_slug(heading: str) -> str:
    """Approximate GitHub Markdown heading anchor slugification."""
    clean = re.sub(r"`([^`]*)`", r"\1", heading)
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = clean.strip().lower()
    chars: list[str] = []
    for ch in clean:
        if ch in (" ", "-"):
            chars.append("-")
        elif ch == "_" or ch.isalnum():
            chars.append(ch)
    return "".join(chars)


def collect_headings(md_path: pathlib.Path) -> set[str]:
    text = strip_fenced_code(md_path.read_text(encoding="utf-8"))
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    for line in text.splitlines():
        m = HEADING_PATTERN.match(line)
        if not m:
            continue
        base = github_slug(m.group(1))
        if not base:
            continue
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def parse_frontmatter(text: str) -> tuple[dict[str, str] | None, str | None]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, "missing opening YAML frontmatter '---'"
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return None, "unclosed YAML frontmatter '---'"
    data: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        val = val.split("#", 1)[0].strip().strip("'\"")
        data[key.strip()] = val
    return data, None


def is_nonlocal_public_ipv4(match: re.Match[str]) -> bool:
    octets = [int(match.group(i)) for i in range(1, 5)]
    if any(o < 0 or o > 255 for o in octets):
        return False
    a, b, _, _ = octets
    if a in (0, 10, 127):
        return False
    if a == 172 and 16 <= b <= 31:
        return False
    if a == 192 and b == 168:
        return False
    return True


def is_indexed_record(rel: pathlib.Path) -> bool:
    name = rel.name
    if rel.parts[0] == "experiments" and name.startswith("EXP-") and name.endswith(".md"):
        return True
    if rel.parts[0] == "postmortems" and name.startswith("PM-") and name.endswith(".md"):
        return True
    if rel.parts[0] == "decisions" and name.startswith("ADR-") and name.endswith(".md"):
        return True
    return False


def check_frontmatter(md_path: pathlib.Path, rel: pathlib.Path, errors: list[str]) -> int:
    name = md_path.name
    if rel.parts[0] == "contributing" and "templates" in rel.parts:
        return 0
    if rel.parts[0] == "experiments" and name.startswith("EXP-") and name.endswith(".md"):
        required = {"id", "title", "date", "status", "tasks", "variant", "git_commit"}
        kind = "EXP"
    elif rel.parts[0] == "postmortems" and name.startswith("PM-") and name.endswith(".md"):
        required = {"id", "title", "date", "status", "severity", "tasks"}
        kind = "PM"
    elif rel.parts[0] == "decisions" and name.startswith("ADR-") and name.endswith(".md"):
        required = {"id", "title", "date", "status"}
        kind = "ADR"
    else:
        return 0

    meta, err = parse_frontmatter(md_path.read_text(encoding="utf-8"))
    if err or meta is None:
        errors.append(f"{rel}: {err}")
        return 1

    missing = sorted(k for k in required if not meta.get(k))
    if missing:
        errors.append(f"{rel}: missing required frontmatter keys: {', '.join(missing)}")

    doc_id = meta.get("id", "")
    if doc_id and not name.startswith(f"{doc_id}-"):
        errors.append(f"{rel}: frontmatter id '{doc_id}' does not match filename prefix '{name}'")

    status = meta.get("status", "")
    if kind == "EXP" and status not in EXP_STATUS:
        errors.append(f"{rel}: invalid EXP status '{status}' (expected one of {sorted(EXP_STATUS)})")
    elif kind == "PM":
        if status not in PM_STATUS:
            errors.append(f"{rel}: invalid PM status '{status}' (expected one of {sorted(PM_STATUS)})")
        sev = meta.get("severity", "")
        if sev not in PM_SEVERITY:
            errors.append(f"{rel}: invalid PM severity '{sev}' (expected one of {sorted(PM_SEVERITY)})")
    elif kind == "ADR" and status not in ADR_STATUS:
        errors.append(f"{rel}: invalid ADR status '{status}' (expected one of {sorted(ADR_STATUS)})")

    return 1


def main() -> int:
    root_resolved = HANDBOOK_ROOT.resolve()
    md_files = sorted(HANDBOOK_ROOT.rglob("*.md"))
    heading_cache: dict[pathlib.Path, set[str]] = {}
    links_by_source: dict[pathlib.Path, set[pathlib.Path]] = {}
    referenced_assets: set[pathlib.Path] = set()
    errors: list[str] = []
    warnings: list[str] = []
    total_links = 0
    total_records = 0

    for md_path in md_files:
        heading_cache[md_path.resolve()] = collect_headings(md_path)

    for md_path in md_files:
        src_resolved = md_path.resolve()
        links_by_source[src_resolved] = set()
        rel = md_path.relative_to(HANDBOOK_ROOT)
        raw_text = md_path.read_text(encoding="utf-8")
        clean_text = strip_fenced_code(raw_text)

        total_records += check_frontmatter(md_path, rel, errors)

        for lineno, line in enumerate(clean_text.splitlines(), 1):
            for match in LINK_PATTERN.finditer(line):
                target = match.group(1)
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                total_links += 1
                if target.startswith("#"):
                    anchor = urllib.parse.unquote(target[1:])
                    if anchor not in heading_cache[src_resolved]:
                        errors.append(f"{rel}:{lineno}: broken internal anchor '{target}'")
                    continue

                path_part, _, anchor_part = target.partition("#")
                resolved = (md_path.parent / urllib.parse.unquote(path_part)).resolve()
                try:
                    resolved_rel = resolved.relative_to(root_resolved)
                except ValueError:
                    errors.append(f"{rel}:{lineno}: link escapes handbook root: '{target}'")
                    continue

                if not resolved.exists():
                    errors.append(f"{rel}:{lineno}: broken relative link '{target}'")
                    continue

                links_by_source[src_resolved].add(resolved)
                if resolved_rel.parts and resolved_rel.parts[0] == "assets":
                    referenced_assets.add(resolved)

                if anchor_part:
                    anchor = urllib.parse.unquote(anchor_part)
                    target_headings = heading_cache.get(resolved)
                    if target_headings is None:
                        target_headings = collect_headings(resolved)
                        heading_cache[resolved] = target_headings
                    if anchor not in target_headings:
                        errors.append(f"{rel}:{lineno}: anchor '#{anchor}' not found in '{path_part}'")

        for lineno, line in enumerate(raw_text.splitlines(), 1):
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    warnings.append(f"{rel}:{lineno}: potential secret matched ({label})")
            for ip_match in IPV4_PATTERN.finditer(line):
                if is_nonlocal_public_ipv4(ip_match):
                    warnings.append(f"{rel}:{lineno}: potential public IPv4 '{ip_match.group(0)}'")

    # Orphan record check: every EXP / PM / ADR must be linked from both its directory README and root README
    root_readme = (HANDBOOK_ROOT / "README.md").resolve()
    root_links = links_by_source.get(root_readme, set())
    for md_path in md_files:
        rel = md_path.relative_to(HANDBOOK_ROOT)
        if not is_indexed_record(rel):
            continue
        target_resolved = md_path.resolve()
        dir_readme = (md_path.parent / "README.md").resolve()
        dir_links = links_by_source.get(dir_readme, set())
        if target_resolved not in dir_links:
            errors.append(f"{rel}: orphan record not linked in {rel.parts[0]}/README.md")
        if target_resolved not in root_links:
            errors.append(f"{rel}: orphan record not linked in root README.md")

    # Unused asset check
    assets_dir = HANDBOOK_ROOT / "assets"
    asset_files: list[pathlib.Path] = []
    if assets_dir.exists():
        asset_files = sorted(p for p in assets_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
        for asset in asset_files:
            if asset.resolve() not in referenced_assets:
                asset_rel = asset.relative_to(HANDBOOK_ROOT)
                errors.append(f"{asset_rel}: unused asset file not referenced in any markdown document")

    print(
        f"Scanned {len(md_files)} markdown files, verified {total_links} internal links, "
        f"{total_records} frontmatter records, {len(asset_files)} assets, {len(warnings)} secret/IP warnings."
    )
    for err in errors:
        print(f"[ERROR] {err}", file=sys.stderr)
    for warn in warnings:
        print(f"[WARN] {warn}", file=sys.stderr)

    return 1 if (errors or warnings) else 0


if __name__ == "__main__":
    sys.exit(main())
