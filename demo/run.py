"""Демо: настоящий цикл агента и настоящий MCP-сервер, но локальные данные."""
from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta

from orchestrator.main import KINDS, session

from . import dataset, fake_jira


EVENTS = {"закрыта": "Закрыл", "передана на проверку": "Передал на проверку", "взята в работу": "Взял в работу"}


class ScriptedLLM:
    """Заглушка вместо LLM: делает те же вызовы инструментов, тексты собирает по шаблону."""
    label = "демо-режим, тексты без LLM"

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        if not tools:  # вопрос «какие задачи относятся к цели»: сравниваем начала слов
            text = messages[0]["content"]
            goal, tasks = text.split("\n", 1)[0], text.split("Задачи:\n", 1)[1].splitlines()[:-1]
            words = lambda s: {w[:6].casefold() for w in re.findall(r"\w{6,}", s)}
            return {"content": json.dumps([t.split(":")[0] for t in tasks if words(goal) & words(t)])}
        done = [m for m in messages if m["role"] == "tool"]
        if not done:
            system = messages[0]["content"]
            jql = system.split("jira_search с jql: ", 1)[1].split("\n", 1)[0]
            return self._call("jira_search", {"jql": jql})
        if len(done) == 1:
            return self._call("analyze_issues", {})
        return self._call("submit_report", self._report(json.loads(done[1]["content"])))

    @staticmethod
    def _call(name: str, args: dict) -> dict:
        return {"tool_calls": [{"id": f"call_{name}", "type": "function", "function": {
            "name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}

    @staticmethod
    def _report(f: dict) -> dict:
        if "developers" in f:
            bad = [a for d in f["developers"] for a in d["anomalies"]]
            return {"overview": f"Активных инженеров: {len(f['developers'])}. Требуют внимания: {len(bad)}.",
                    "developers": [{"name": d["name"], "summary":
                                    "; ".join(EVENTS.get(p["event"], p["event"]) + " " + p["summary"]
                                              for p in d["progress"]) or f"в работе задач: {len(d['focus'])}."}
                                   for d in f["developers"]],
                    "anomalies": [{"key": a["key"], "comment": "Причина в трекере не указана."}
                                  for a in bad]}
        if "epics" in f:
            return {"overview": f"Целевых эпиков: {len(f['epics'])}.",
                    "epics": [{"key": e["key"],
                               "closed_keys": [t["key"] for t in f["closed_stream"] if t["epic"] == e["key"]],
                               "progress": f"готово задач: {e['done_total']} из {e['total']}.",
                               "risk": f"заблокировано задач: {len(e['blocked'])}."} for e in f["epics"]]}
        return {"overview": f"Закрыто задач: {f['done_total']} из {f['total']}.",
                "goals": [{"number": g["number"], "comment": "Задачи подобраны по совпадению слов."}
                          for g in f["goals"]],
                "carry_over": [{"key": t["key"], "reason": "Нужно решение руководителя: перенести или закрыть."}
                               for t in f["carry_over"]]}


def run_demo(cfg, llm=None) -> bool:
    cfg["vault"]["path"] = "./demo_vault"
    cfg["analysis"]["use_simulated_history"] = True
    now = cfg.now()
    dataset.init_vault(cfg, now)
    # демо-данные всегда отсчитываются от сегодня, поэтому сдвигаем и даты спринта
    start, note = now.date() - timedelta(days=dataset.SPRINT_START_DAYS), cfg.note("sprint_file")
    text = re.sub(r"(?m)^start: .*$", f"start: {start}", note.read_text(encoding="utf-8"), count=1)
    text = re.sub(r"(?m)^end: .*$", f"end: {start + timedelta(days=14)}", text, count=1)
    note.write_text(text, encoding="utf-8")
    server = fake_jira.start(dataset.build(now), now.strftime("%Y-%m-%dT%H:%M:%S.000%z"))
    try:
        env = {"JIRA_URL": f"http://127.0.0.1:{server.server_port}", "JIRA_PERSONAL_TOKEN": "demo",
               "JIRA_USERNAME": "", "JIRA_API_TOKEN": "", "NO_PROXY": "127.0.0.1"}
        return asyncio.run(session(cfg, KINDS, llm or ScriptedLLM(), env))
    finally:
        server.shutdown()
