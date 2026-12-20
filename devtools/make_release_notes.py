"""
Draft the release notes for the version in pyproject.toml, and print them.

Lists the pull requests merged since the latest GitHub release, in the format of
release_notes.md. Labels choose the section: `enhancement` and `bug` have their own, and the rest
go under Miscellaneous. Anyone but the repository's owner is thanked. Edit the draft, then put it at
the top of release_notes.md.

Needs the GitHub CLI, `gh`, signed in. Run it with::

    pixi run release-notes
"""

import json
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = {"enhancement": "New Features", "bug": "Bug Fixes"}
OTHER = "Miscellaneous"


def gh(*args):
    """Run a GitHub CLI command that prints JSON."""
    result = subprocess.run(["gh", *args], cwd=ROOT, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise SystemExit(result.stderr.strip())
    return json.loads(result.stdout)


def merged_since(when):
    """Return the pull requests merged into main after an ISO time, oldest first."""
    fields = "number,title,url,labels,mergedAt,author"
    search = ["--base", "main", "--search", f"merged:>{when}", "--limit", "1000"]
    found = gh("pr", "list", "--state", "merged", *search, "--json", fields)
    return sorted(found, key=lambda pr: pr["mergedAt"])


def thanks(pulls):
    """Return a line thanking everyone but the repository's owner and bots, or None."""
    people = {
        pr["author"]["login"]: None
        for pr in pulls
        if not pr["author"].get("is_bot") and pr["author"]["login"] != pr["url"].split("/")[3]
    }
    if not people:
        return None
    names = [f"[{name}](https://github.com/{name})" for name in people]
    listed = " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)
    return f"Thank you to {listed} for contributing to this release."


def draft(version, pulls, today):
    """Return the notes as Markdown."""
    entries = {name: [] for name in (*SECTIONS.values(), OTHER)}
    for pr in pulls:
        labels = {label["name"] for label in pr["labels"]}
        section = next((name for label, name in SECTIONS.items() if label in labels), OTHER)
        entries[section].append(f"- {pr['title']} [#{pr['number']}]({pr['url']})")

    lines = [
        "*" * 35,
        f"# Release Notes for tacitax {version}",
        "",
        f"{today:%b} {today.day}, {today.year}",
        "",
        f"tacitax {version} TODO: summarize the release.",
    ]
    if credit := thanks(pulls):
        lines += ["", credit]
    for name, items in entries.items():
        lines += ["", f"## {name}", "", *(items or ["N/A"])]
    return "\n".join(lines)


def main():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    latest = gh("release", "view", "--json", "tagName,publishedAt")
    if latest["tagName"] == project["version"]:
        print(f"Note: {project['version']} is already released. Bump the version.", file=sys.stderr)
    sys.stdout.reconfigure(encoding="utf-8")
    print(draft(project["version"], merged_since(latest["publishedAt"]), date.today()))


if __name__ == "__main__":
    main()
