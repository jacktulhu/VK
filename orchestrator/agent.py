"""Agent Loop (ReAct): LLM выбирает действие, оркестратор перехватывает и исполняет его."""
from __future__ import annotations

import json
import logging
from typing import Callable

from . import reports
from .analytics import SIM_RE, Issue, normalize

log = logging.getLogger("agent")
FIX = "Снова вызови submit_report, пришли только исправленные элементы, остальное сохранено. "
FIELDS = "summary,description,status,issuetype,assignee,labels,parent,created,updated"


class NoIssuesError(RuntimeError):
    """Jira ответила без ошибки, но задач нет. Пустой отчёт хуже, чем его отсутствие."""


def _tool(name: str, description: str, parameters: dict) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}


class Agent:
    def __init__(self, llm, jira, cfg):
        self.llm, self.jira, self.cfg = llm, jira, cfg
        self.by_key: list[dict] | None = None  # задачи, прочитанные по ключам за этот запуск

    async def run(self, kind: str, jql: str, analyze: Callable[[list[Issue]], dict],
                  today: str) -> tuple[dict, dict]:
        """Вернуть (отчёт LLM, факты). Без проверенного submit_report бросает исключение."""
        self.jql, self.analyze, self.kind = jql, analyze, kind
        self.issues: dict[str, Issue] | None = None
        self.facts: dict | None = None
        self.details_left = 3  # лимит запросов деталей, чтобы не раздувать контекст
        self.draft: dict | None = None
        self.text_retries = 2  # сколько раз просим модель исправить пояснения
        tools = await self.jira.tool_specs() + [
            _tool("analyze_issues", "Посчитать факты по задачам, найденным через jira_search",
                  {"type": "object", "properties": {}}),
            _tool("submit_report", "Сдать готовый отчёт", reports.SCHEMAS[kind])]
        messages = [
            {"role": "system", "content": reports.system_prompt(kind, jql, today)},
            {"role": "user", "content": "Собери контекст и сдай отчёт."}]

        for step in range(1, self.cfg["agent"]["max_steps"] + 1):
            answer = await self.llm.complete(messages, tools)
            calls = answer.get("tool_calls") or []
            messages.append({"role": "assistant", "content": answer.get("content") or "",
                             **({"tool_calls": calls} if calls else {})})
            if not calls:
                messages.append({"role": "user", "content":
                                 "Отчёт принимается только через инструмент submit_report."})
                continue
            for call in calls:
                name = call["function"]["name"]
                log.info("%s, шаг %d: %s", kind, step, name)
                try:
                    args = json.loads(call["function"].get("arguments") or "{}") or {}
                    if not isinstance(args, dict):
                        raise ValueError("Аргументы должны быть объектом JSON")
                    if name == "submit_report":
                        if self.facts is not None:
                            args = self.draft = reports.merge(kind, self.draft, args, self.facts)
                        self._check(args)
                        return args, self.facts
                    result = await self._execute(name, args)
                except NoIssuesError:
                    raise
                except Exception as exc:  # ошибка становится наблюдением для LLM
                    log.warning("%s: %s", name, exc)
                    result = {"error": str(exc)[:1500]}
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                                 "content": json.dumps(result, ensure_ascii=False)})
        raise RuntimeError(f"{kind}: лимит шагов исчерпан, файлы не изменены")

    def _check(self, report: dict) -> None:
        if self.facts is None:
            raise ValueError("Сначала вызови analyze_issues")
        if errors := reports.validate(self.kind, report, self.facts):
            raise ValueError(FIX + "; ".join(errors))
        if doubtful := reports.review(self.kind, report, self.facts):
            if self.text_retries > 0:
                self.text_retries -= 1
                raise ValueError(FIX + "; ".join(
                    f"{item.get('name') or item.get('key') or 'отчёт'}, {field}: {why}"
                    for item, field, why in doubtful))
            for item, field, why in doubtful:  # лучше без пояснения, чем с выдумкой
                log.warning("Скрыто пояснение %s: %s", item.get("name") or item.get("key") or field, why)
                item[field] = reports.fallback(self.kind, item, field, self.facts)

    async def _execute(self, name: str, args: dict) -> dict:
        if name == "jira_search":
            jql = args.get("jql", "")
            found = await self._search(jql)
            if " ".join(jql.split()) == " ".join(self.jql.split()):
                if not found and self.cfg["jira"].get("fallback_by_key"):
                    found = await self._read_by_key(jql)
                if not found:
                    raise NoIssuesError("Jira вернула 0 задач, прежний отчёт сохранён. "
                                        f"Проверьте доступ и запрос: {self.jql}")
                self.issues = found
            return {"count": len(found), "issues": [
                {"key": i.key, "summary": i.summary, "status": i.status} for i in found.values()]}
        if name == "jira_get_issue":
            key = str(args.get("issue_key", ""))
            if not key.startswith(self.cfg["jira"]["project"] + "-"):
                raise ValueError("Доступны только задачи проекта команды")
            if self.details_left <= 0:
                raise ValueError("Лимит деталей исчерпан. Используй факты и вызови submit_report")
            self.details_left -= 1
            raw = await self.jira.call(name, {"issue_key": key})
            return {"key": key, "summary": raw.get("summary"),
                    "description": SIM_RE.sub("", raw.get("description") or "").strip()}
        if name == "analyze_issues":
            if self.issues is None:
                raise ValueError(f"Сначала вызови jira_search ровно с этим jql: {self.jql}")
            self.facts = self.analyze(list(self.issues.values()))
            for goal in self.facts.get("goals", []):
                goal["task_keys"] = await self._link_goal(goal["goal"])
                done = {t["key"] for t in self.facts["done"]}
                goal["result"] = reports.goal_result(goal["task_keys"], done)
                for task in self.facts["carry_over"]:
                    if task["key"] in goal["task_keys"]:
                        task["for_goal"] = goal["number"]
            return self.facts
        raise ValueError(f"Неизвестный инструмент {name}")

    async def _search(self, jql: str) -> dict[str, Issue]:
        """Оркестратор сам добавляет историю, ограничивает проект и листает страницы."""
        found: dict[str, Issue] = {}
        limit, token, start = self.cfg["jira"]["max_issues"], None, 0
        while True:
            args = {"jql": jql, "fields": FIELDS, "limit": 50, "expand": "changelog",
                    "projects_filter": self.cfg["jira"]["project"]}
            args |= {"page_token": token} if token else {"start_at": start}
            page = await self.jira.call("jira_search", args)
            rows = page.get("issues", [])
            found |= {r["key"]: normalize(r, self.cfg) for r in rows}
            start += len(rows)
            token = page.get("next_page_token")
            if not rows or not (token or start < (page.get("total") or 0)):
                return found
            if len(found) >= limit:
                raise ValueError(f"Найдено больше {limit} задач. Сузь JQL или увеличь max_issues")

    async def _link_goal(self, goal: str) -> list[str]:
        """Найти задачи цели. Ключи, указанные человеком, важнее; иначе отдельный вопрос к LLM:
        на узкий вопрос небольшая модель отвечает заметно точнее, чем внутри большого отчёта."""
        known = {t["key"]: t["summary"] for t in self.facts["done"] + self.facts["carry_over"]}
        if manual := [k for k in dict.fromkeys(reports.KEY_RE.findall(goal)) if k in known]:
            return manual
        tasks = "\n".join(f"{key}: {name}" for key, name in known.items())
        for prompt in (reports.GOAL_PROMPT, reports.GOAL_PROMPT_WIDE):
            answer = await self.llm.complete([{"role": "user", "content": prompt.format(
                goal=goal, tasks=tasks)}], [])
            keys = dict.fromkeys(reports.KEY_RE.findall(answer.get("content") or ""))
            if found := [k for k in keys if k in known]:
                break
        log.info("Цель «%s»: %s", goal, ", ".join(found) or "задач нет")
        return found

    async def _read_by_key(self, jql: str) -> dict[str, Issue]:
        """Запасной путь: поиск Jira Cloud может часами не видеть новые задачи (JRACLOUD-97427),
        а чтение по ключу работает сразу. Идём по порядку, пока ключи не закончатся."""
        if self.by_key is None:
            log.warning("Поиск Jira вернул 0 задач, читаю задачи по ключам")
            self.by_key, misses, number = [], 0, 0
            while misses < 5 and number < self.cfg["jira"]["max_issues"]:
                number += 1
                try:
                    self.by_key.append(await self.jira.call("jira_get_issue", {
                        "issue_key": f"{self.cfg['jira']['project']}-{number}", "fields": FIELDS,
                        "expand": "changelog", "comment_limit": 0, "update_history": False}))
                    misses = 0
                except RuntimeError as exc:
                    if "not found" not in str(exc):  # обрыв связи нельзя принять за конец списка
                        raise NoIssuesError(f"Чтение задач прервано: {exc}") from exc
                    misses += 1
            log.info("Прочитано по ключам: %d", len(self.by_key))
        marker = self.cfg["jira"]["sprint_marker"]
        rows = [r for r in self.by_key if marker not in jql or marker in (r.get("labels") or [])]
        return {r["key"]: normalize(r, self.cfg) for r in rows}
