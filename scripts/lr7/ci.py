#!/usr/bin/env python
"""Собирает журнал CI-запусков GitHub Actions для текущего коммита.

Публичный репозиторий читается через GitHub REST API без токена.
Результат — reports/lr7/ci.md со ссылками на успешный и неуспешный
запуски и перечнем шагов, которые упали.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import urllib.request
from pathlib import Path

from ai_agent import files

API = "https://api.github.com"
OUT = files.PROJECT_ROOT / "reports" / "lr7" / "ci.md"


def repo_slug() -> str:
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=files.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    match = re.search(r"github\.com[:/](.+?/.+?)(?:\.git)?$", url)
    if not match:
        raise SystemExit(f"не удалось разобрать remote: {url}")
    return match.group(1)


def get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "lr7-ci-report",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def head_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=files.PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def jobs_summary(repo: str, run_id: int) -> list[str]:
    data = get_json(f"{API}/repos/{repo}/actions/runs/{run_id}/jobs")
    lines = []
    for job in data.get("jobs", []):
        steps = job.get("steps") or []
        failed = [
            step["name"]
            for step in steps
            if step.get("conclusion") == "failure"
        ]
        details = f"`{job.get('name')}` — {job.get('conclusion')}"
        if failed:
            details += "; упали шаги: " + ", ".join(f"`{name}`" for name in failed)
        lines.append(details)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", default=None, help="коммит (по умолчанию HEAD)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    repo = repo_slug()
    sha = args.sha or head_sha()
    data = get_json(
        f"{API}/repos/{repo}/actions/runs?head_sha={sha}&per_page=100"
    )
    runs = sorted(
        data.get("workflow_runs", []),
        key=lambda run: run.get("name", ""),
    )
    if not runs:
        raise SystemExit(f"для коммита {sha} нет запусков CI")

    lines = [
        f"Коммит: `{sha}`. Репозиторий: `{repo}`.",
        "",
        "| workflow | статус | запуск |",
        "|---|---|---|",
    ]
    for run in runs:
        conclusion = run.get("conclusion") or run.get("status") or "—"
        lines.append(
            f"| `{run.get('name')}` | **{conclusion}** | "
            f"[#{run.get('run_number')}]({run.get('html_url')}) |"
        )
    lines.append("")
    for run in runs:
        lines.append(f"**{run.get('name')}** — {run.get('html_url')}")
        for detail in jobs_summary(repo, run["id"]):
            lines.append(f"- {detail}")
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"готово: {args.out}")
    for run in runs:
        print(
            f"{run.get('name')}: {run.get('conclusion')} "
            f"{run.get('html_url')}"
        )


if __name__ == "__main__":
    main()
