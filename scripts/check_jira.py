"""Проверка связи: сколько задач видит Jira напрямую и сколько приходит через MCP-сервер.

Поиск Jira Cloud обновляется с задержкой, поэтому после сидера немного ждём.
"""
from __future__ import annotations

import asyncio
import time

import httpx

from demo import dataset
from orchestrator.config import Config, env
from orchestrator.mcp_client import connect_jira


def direct(client: httpx.Client, jql: str) -> int:
    response = client.post("/rest/api/3/search/jql", json={
        "jql": jql, "fields": ["summary"], "maxResults": 100})
    print(f"  напрямую: HTTP {response.status_code}, задач {len(response.json().get('issues', []))}"
          if response.is_success else f"  напрямую: HTTP {response.status_code} {response.text[:300]}")
    return len(response.json().get("issues", [])) if response.is_success else 0


async def through_mcp(jql: str, project: str) -> int:
    names = ("JIRA_URL", "JIRA_USERNAME", "JIRA_API_TOKEN")
    async with connect_jira({k: env(k) for k in names}) as jira:
        try:
            page = await jira.call("jira_search", {"jql": jql, "fields": "summary,status", "limit": 50,
                                                   "expand": "changelog", "projects_filter": project})
        except Exception as exc:
            print(f"  через MCP: ошибка {str(exc)[:300]}")
            return 0
    print(f"  через MCP: задач {len(page.get('issues', []))}, поля ответа: {sorted(page)}")
    return len(page.get("issues", []))


def main() -> None:
    cfg = Config.load("config.yaml")
    project = cfg["jira"]["project"]
    jql = f"project = {project}"
    with httpx.Client(base_url=env("JIRA_URL").rstrip("/"), timeout=30,
                      auth=(env("JIRA_USERNAME"), env("JIRA_API_TOKEN"))) as client:
        for path in ("/rest/api/3/myself", f"/rest/api/3/project/{project}", "/rest/api/3/issue/"
                     f"{project}-1?fields=summary"):
            print(f"  {path}: HTTP {client.get(path).status_code}")
        expected = len(dataset.TASKS) + len(dataset.EPICS)
        for attempt in range(4):
            found = direct(client, jql)
            if found >= expected:
                break
            if attempt < 3:
                time.sleep(10)
    asyncio.run(through_mcp(jql, project))
    if not found:
        print("  Поиск Jira ещё не видит новые задачи, отчёты будут собраны по ключам")
    elif found < expected:
        raise SystemExit(f"Поиск видит только {found} из {expected} задач. Подождите и повторите запуск")


if __name__ == "__main__":
    main()
