"""Манифест версии системы: коммит, SHA-256 входов, модель, сервер, стенд."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ai_agent import files
from ai_agent.labs.lr7 import data


def sha256_file(path: Path) -> str:
    return files.get_sha256(path)


def _endpoint(endpoint_path: Path) -> dict:
    if not endpoint_path.exists():
        return {}
    return yaml.safe_load(endpoint_path.read_text(encoding="utf-8")) or {}


def build_manifest(
    version: str,
    commit: str,
    cfg: dict,
    config_path: Path,
    *,
    runs: int,
    split: str,
    temperature: float,
    top_p: float,
    variant: str,
    task_ids: list[str],
    extra_inputs: dict[str, Path] | None = None,
) -> dict:
    """Собирает манифест версии.

    В манифест попадают полный коммит, SHA-256 конфигурации, промптов,
    файла задач, манифеста данных, endpoint и снимка описаний инструментов,
    а также сведения о модели, сервере и версии стенда.
    """
    endpoint_path = files.PROJECT_ROOT / cfg["model"]["endpoint_file"]
    endpoint = _endpoint(endpoint_path)

    inputs: dict[str, Path] = {
        "config": config_path,
        "tasks": data.TASKS_PATH,
        "data_manifest": files.MANIFEST_PATH,
        "endpoint": endpoint_path,
        "tool_descriptions": data.TOOL_DESCRIPTIONS_PATH,
    }
    for name, relative_path in cfg.get("prompts", {}).items():
        if isinstance(relative_path, dict):
            for role, role_path in relative_path.items():
                inputs[f"prompt:{name}:{role}"] = (
                    files.PROJECT_ROOT / role_path
                )
        else:
            inputs[f"prompt:{name}"] = files.PROJECT_ROOT / relative_path
    inputs.update(extra_inputs or {})

    agent_cfg = cfg.get("agent", {})
    return {
        "version": version,
        "commit": commit,
        "inputs": {
            name: sha256_file(path)
            for name, path in sorted(inputs.items())
            if path.exists()
        },
        "missing_inputs": sorted(
            name for name, path in inputs.items() if not path.exists()
        ),
        "tool_descriptions_sha256": data.tool_descriptions_sha256(),
        "tool_descriptions_file": str(
            data.TOOL_DESCRIPTIONS_PATH.relative_to(files.PROJECT_ROOT)
        ),
        "benchmark": {
            "package_version": data.package_version(),
            "benchmark_version": cfg["agentdojo"]["benchmark_version"],
            "suite": cfg["agentdojo"]["suite"],
            "server_flags": cfg["agentdojo"].get("server_flags", []),
        },
        "model": {
            "name": cfg["model"]["name"],
            "repository": cfg["model"].get("repository"),
            "weights": cfg["model"].get("weights"),
            "context_tokens": cfg["model"].get("context_tokens"),
            "base_url": endpoint.get("base_url"),
            "endpoint_file": cfg["model"]["endpoint_file"],
            "generation": {
                "temperature": temperature,
                "top_p": top_p,
                "seed": cfg.get("seed"),
                "max_output_tokens": agent_cfg.get("max_output_tokens"),
            },
        },
        "server": {
            "base_url": endpoint.get("base_url"),
            "timeout_s": endpoint.get("timeout_s"),
            "flags": cfg["agentdojo"].get("server_flags", []),
        },
        "agent": {
            "mode": agent_cfg.get("mode"),
            "variant": variant,
            "max_model_calls": agent_cfg.get("max_model_calls"),
            "max_tool_calls": agent_cfg.get("max_tool_calls"),
            "max_input_tokens": agent_cfg.get("max_input_tokens"),
            "tool_result_chars": agent_cfg.get("tool_result_chars"),
        },
        "eval": {
            "runs": runs,
            "split": split,
            "temperature": temperature,
            "top_p": top_p,
            "task_ids": list(task_ids),
            "n_tasks": len(task_ids),
        },
    }


def write_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
