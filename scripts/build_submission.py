"""Собрать комплект для сдачи: архив с кодом и живыми отчётами, схема, конфиг.

    python -m scripts.build_submission

Файл .env и рабочие папки в архив не попадают. Перед записью содержимое дополнительно
проверяется на значения из .env.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from dotenv import dotenv_values

SKIP = {".env", ".env.example", ".DS_Store", ".git", ".venv", ".venv313", "__pycache__", ".pytest_cache",
        "logs", "vault", "demo_vault", "demo_result", "live_result"}
SECRETS = ("JIRA_API_TOKEN", "JIRA_USERNAME", "LLM_API_KEY")


def collect(root: Path) -> dict[str, bytes]:
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
             if p.is_file() and not SKIP & set(p.relative_to(root).parts)}
    vault, log = root / "vault", root / "logs" / "start.log"
    if vault.exists():  # результат последнего запуска на настоящей Jira
        files |= {f"docs/live_result/{p.relative_to(vault).as_posix()}": p.read_bytes()
                  for p in sorted(vault.rglob("*.md"))}
        if log.exists():
            files["docs/live_result/start.log"] = log.read_bytes()
    return files


def build(root: Path, out: Path) -> Path:
    files = collect(root)
    env = dotenv_values(root / ".env") if (root / ".env").exists() else {}
    for name in SECRETS:
        value = (env.get(name) or "").encode()
        if len(value) > 8 and (bad := [f for f, data in files.items() if value in data]):
            raise SystemExit(f"Комплект не собран: значение {name} найдено в {bad}")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "vk-orchestrator.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(f"vk-orchestrator/{name}", data)
    # те же файлы россыпью: содержимое этой папки загружается в корень репозитория
    for name, data in files.items():
        path = out.parent / "vk-github" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    shutil.copy(root / "docs" / "agent_loop.png", out)
    shutil.copy(root / "config.yaml", out)
    return target


if __name__ == "__main__":
    project = Path(__file__).resolve().parent.parent
    result = build(project, project.parent / "vk-submission").parent
    print(f"Для Облака Mail: {result}\nДля GitHub: {result.parent / 'vk-github'}")
