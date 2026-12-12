"""Архив артефактов ЛР7: каталоги запусков, mlflow.db и mlartifacts."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

from ai_agent import files, utils

ROOT = files.PROJECT_ROOT
OUT_DIR = ROOT / "reports" / "lr7" / "artifacts"
ARCHIVE = OUT_DIR / "lr7-artifacts.tar.gz"
MANIFEST = ROOT / "reports" / "lr7" / "ARTIFACTS.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(files.RUNS_DIR.glob("lr7-*"))
    paths.append(files.MLFLOW_DB)
    paths.append(files.MLFLOW_ARTIFACTS_DIR)
    existing = [path for path in paths if path.exists()]
    print("добавляю:", ", ".join(str(path.name) for path in existing))
    with tarfile.open(ARCHIVE, "w:gz") as archive:
        for path in existing:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    size_mb = ARCHIVE.stat().st_size / (1024 * 1024)
    digest = sha256(ARCHIVE)
    lines = [
        "# Артефакты ЛР7",
        "",
        f"Архив: `{ARCHIVE.relative_to(ROOT)}`",
        f"Размер: {size_mb:.1f} МиБ",
        f"SHA-256: `{digest}`",
        f"Создан: {utils.time_now()}",
        "",
        "Содержимое:",
        "",
    ]
    for path in existing:
        lines.append(f"- `{path.relative_to(ROOT)}`")
    lines.append("")
    lines.append(
        "Каталог `reports/lr7/artifacts/` исключён из git: архив большой, "
        "его сдают отдельно или по ссылке. Все числа отчёта пересчитываются "
        "из `eval/*/summary.json` и `runs/*/results.jsonl`."
    )
    lines.append("")
    lines.append(
        "В `mlflow.db` могли остаться совпадающие trace_id разных серий "
        "(общий PRNG до фикса); первичными считаются полные JSON-трейсы "
        "в `runs/*/traces/`, они уникальны и содержат шаги, вызовы и "
        "результаты инструментов."
    )
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"готово: {ARCHIVE} ({size_mb:.1f} МиБ), {digest}")


if __name__ == "__main__":
    main()
