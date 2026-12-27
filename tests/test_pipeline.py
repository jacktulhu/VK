import asyncio
import json
import time
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from mcp_atlassian.models.jira import JiraIssue

from demo import dataset
from demo.run import ScriptedLLM, run_demo
from orchestrator import analytics, reports
from orchestrator.agent import Agent
from orchestrator.config import Config
from scripts import seed_jira

ROOT = Path(__file__).parent.parent


@pytest.fixture
def cfg(tmp_path):
    config = Config.load(ROOT / "config.yaml")
    config.root = tmp_path
    return config


def test_demo_end_to_end_through_real_mcp(cfg):
    assert run_demo(cfg)
    files = {p: p.read_text(encoding="utf-8") for p in cfg.vault.rglob("*.md")}
    daily = next(t for p, t in files.items() if p.parent.name == "Daily")
    epics, sprint = files[cfg.note("epics_file")], files[cfg.note("sprint_file")]
    assert daily.startswith("---\ndate:") and "Не забыть про отпуск Дарьи" in daily
    assert "API создания платежа" in daily and "без движения" in daily and "заблокирована" in daily
    assert "Новая система оплаты" in epics and "Обновление внутренней админки" not in epics
    assert "1. Запустить приём платежей" in sprint and "Срочная выгрузка" in sprint
    assert reports.REJECTED not in daily + epics + sprint
    links = [p.stem for p in files if p.parent.name == "Tasks"]
    assert links and all(f"[[{key}]]" in daily + epics + sprint for key in links)

    mine = next(p for p in files if p.parent.name == "Tasks")
    mine.write_text("моё", encoding="utf-8")
    assert run_demo(cfg)
    again = {p: p.read_text(encoding="utf-8") for p in cfg.vault.rglob("*.md")}
    assert set(again) == set(files) and again[mine] == "моё"
    assert all(t.count(":start -->") <= 1 for t in again.values())


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows не умеет менять TZ процесса")
def test_real_changelog_is_understood(cfg, monkeypatch):
    """Формат берём у самой библиотеки mcp-atlassian, а не придумываем."""
    monkeypatch.setenv("TZ", "UTC")  # так же, как оркестратор запускает MCP-сервер
    time.tzset()
    user = {"displayName": "Иван", "accountId": "1"}
    raw = {"id": "1", "key": "TEAM-1", "fields": {
        "summary": "Задача", "created": "2026-01-01T10:00:00.000+0000", "labels": ["sprint-12"],
        "assignee": user, "status": {"name": "Своя колонка", "statusCategory": {"name": "In Progress"}},
        "issuetype": {"name": "Task"}, "parent": {"key": "TEAM-9", "fields": {"summary": "Э"}}},
        "changelog": {"histories": [
            {"id": "2", "author": user, "created": "2026-01-05T10:00:00.000+0300", "items": [
                {"field": "labels", "fieldtype": "jira", "fromString": "", "toString": "sprint-12"}]},
            {"id": "1", "author": user, "created": "2026-01-03T10:00:00.000+0300", "items": [
                {"field": "status", "fieldtype": "jira", "fromString": "To Do", "toString": "Своя колонка"}]}]}}
    issue = analytics.normalize(
        JiraIssue.from_api_response(raw, requested_fields="*all").to_simplified_dict(), cfg)
    assert (issue.assignee, issue.parent, issue.category) == ("Иван", "TEAM-9", "in_progress")
    assert issue.history[0][2] == "Своя колонка"
    assert issue.last_move.isoformat() == "2026-01-03T10:00:00+03:00"
    assert issue.added_to_sprint.day == 5


def test_invented_task_is_rejected():
    facts = {"totals": {}, "developers": [{"name": "А", "team": "Т", "progress": [], "focus": [], "anomalies": []}]}
    report = {"overview": "x", "developers": [{"name": "А", "summary": "x"}],
              "anomalies": [{"key": "TEAM-999", "comment": "выдумка"}]}
    assert "TEAM-999" in reports.validate("standup", report, facts)[0]


def test_agent_without_report_fails(cfg):
    class Silent:
        async def complete(self, messages, tools):
            return {"content": "Вот отчёт текстом"}

    class NoJira:
        async def tool_specs(self):
            return []

    with pytest.raises(RuntimeError, match="лимит шагов"):
        asyncio.run(Agent(Silent(), NoJira(), cfg).run("standup", "q", lambda i: {}, "сегодня"))


def test_agent_recovers_after_bad_call(cfg):
    """Неверный JSON и ранняя сдача возвращаются модели как ошибка, цикл продолжается."""
    now = cfg.now()

    class Jira:
        async def tool_specs(self):
            return []

        async def call(self, name, args):
            return {"total": 1, "issues": [{"key": "TEAM-1", "summary": "З", "labels": [],
                    "created": (now - timedelta(days=9)).isoformat(), "status": {"name": "In Progress"}}]}

    script = [("jira_search", "{битый"), ("submit_report", "{}"), ("jira_search", '{"jql": "q"}'),
              ("analyze_issues", "{}"), ("submit_report", "{}"), ("submit_report", json.dumps({
                  "overview": "x", "developers": [{"name": "Не назначен", "summary": "x"}],
                  "anomalies": [{"key": "TEAM-1", "comment": "x"}]}))]

    class LLM:
        async def complete(self, messages, tools):
            name, args = script.pop(0)
            return {"tool_calls": [{"id": "1", "function": {"name": name, "arguments": args}}]}

    report, facts = asyncio.run(Agent(LLM(), Jira(), cfg).run(
        "standup", "q", lambda issues: analytics.standup(issues, now, cfg), "сегодня"))
    assert facts["developers"][0]["anomalies"][0]["stale"] and not script


def test_seeder_creates_epics_tasks_and_moves(cfg):
    created, moved = [], []

    def handler(request):
        path = request.url.path
        if path.endswith("/issuetypes"):
            return httpx.Response(200, json={"issueTypes": [
                {"id": "1", "name": "Эпик", "hierarchyLevel": 1}, {"id": "2", "name": "Задача"}]})
        if path.endswith("/transitions"):
            if request.method == "POST":
                moved.append(json.loads(request.content)["transition"]["id"])
                return httpx.Response(204)
            return httpx.Response(200, json={"transitions": [
                {"id": "p", "to": {"name": "В работе", "statusCategory": {"key": "indeterminate"}}},
                {"id": "d", "to": {"name": "Готово", "statusCategory": {"key": "done"}}}]})
        created.append(json.loads(request.content)["fields"])
        return httpx.Response(201, json={"key": f"TEAM-{len(created)}"})

    tickets = dataset.build(cfg.now())
    with httpx.Client(base_url="https://x.test", transport=httpx.MockTransport(handler)) as client:
        keys = seed_jira.seed(client, "TEAM", tickets)
    assert len(keys) == len(tickets) == len(created)
    assert created[0]["issuetype"]["id"] == "1" and created[4]["parent"] == {"key": "TEAM-1"}
    assert moved.count("d") == sum(t.status == "done" for t in tickets)
    assert len({n for names in dataset.TEAM.values() for n in names}) == 15


def test_epic_filter_is_done_by_llm_and_checked(cfg):
    """Лишняя или пропущенная закрытая задача возвращается модели на исправление."""
    facts = {"epics": [{"key": "TEAM-1"}], "closed_stream": [
        {"key": "TEAM-5", "summary": "да", "epic": "TEAM-1"},
        {"key": "TEAM-6", "summary": "нет", "epic": "TEAM-2"}]}

    def check(keys):
        return reports.validate("epics", {"overview": "x", "epics": [
            {"key": "TEAM-1", "progress": "x", "risk": "x", "closed_keys": keys}]}, facts)

    assert check(["TEAM-5"]) == []
    assert "TEAM-6" in check(["TEAM-5", "TEAM-6"])[0] and "TEAM-5" in check([])[0]
    assert check("TEAM-5")


def test_cloud_description_keeps_history(cfg, monkeypatch):
    """Jira Cloud отдаёт описание в формате ADF: строка simhist должна уцелеть."""
    ticket = dataset.build(cfg.now())[4]
    adf = {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": ticket.description}]}]}
    raw = {"id": "1", "key": "TEAM-5", "fields": {
        "summary": "З", "description": adf, "labels": ticket.labels, "issuetype": {"name": "Задача"},
        "created": "2026-01-01T10:00:00.000+0000",
        "status": {"name": "К выполнению", "statusCategory": {"name": "К выполнению"}}}}
    simple = JiraIssue.from_api_response(raw, requested_fields="*all").to_simplified_dict()
    simple["created"] = "2026-01-01 10:00:00 UTC"
    issue = analytics.normalize(simple, cfg)
    assert issue.category == "done" and len(issue.history) == 3
    assert (issue.assignee, issue.team) == ("Анна Смирнова", "Backend")


def test_llm_waits_for_rate_limit(monkeypatch):
    from orchestrator import llm
    pauses, replies = [], [httpx.Response(429, headers={"retry-after": "7"}, text="limit"),
                           httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})]

    async def sleep(seconds):
        pauses.append(seconds)

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.asyncio, "sleep", sleep)
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **k: real(
        transport=httpx.MockTransport(lambda request: replies.pop(0))))
    answer = asyncio.run(llm.LLMClient("https://x.test/v1", "k", "m").complete([], []))
    assert answer["content"] == "ok" and pauses == [8.0]


def test_seeder_creates_missing_project():
    sent = []

    def handler(request):
        if request.method == "POST":
            sent.append(json.loads(request.content))
            return httpx.Response(201, json={"key": "TEAM"})
        if request.url.path.endswith("/myself"):
            return httpx.Response(200, json={"accountId": "abc"})
        return httpx.Response(200 if sent else 404, json={})

    with httpx.Client(base_url="https://x.test", transport=httpx.MockTransport(handler)) as client:
        assert seed_jira.ensure_project(client, "TEAM") is True
        assert seed_jira.ensure_project(client, "TEAM") is False
    assert sent[0]["key"] == "TEAM" and sent[0]["leadAccountId"] == "abc"


def test_openrouter_gets_fallback_models(monkeypatch):
    from orchestrator import llm
    sent, real = [], httpx.AsyncClient

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm.httpx, "AsyncClient",
                        lambda **k: real(transport=httpx.MockTransport(handler)))
    for url in ("https://openrouter.ai/api/v1", "https://api.groq.com/openai/v1"):
        asyncio.run(llm.LLMClient(url, "k", "a:free, b:free").complete([], []))
    assert sent[0]["models"] == ["a:free", "b:free"] and sent[0]["model"] == "a:free"
    assert "models" not in sent[1]


def test_wrong_explanations_are_caught():
    """Ошибки, которые реально допустила небольшая модель при первом живом запуске."""
    task = {"key": "TEAM-6", "summary": "Возвраты", "status": "In Progress"}
    facts = {"done_names": ["Done"], "totals": {"in_progress": 14, "closed_last_period": 4}, "developers": [
        {"name": "Анна", "progress": [{**task, "moves": "To Do → In Progress", "event": "взята в работу"}],
         "focus": [task], "anomalies": []}]}

    def problems(overview, summary):
        found = [why for _, _, why in reports.review("standup", {
            "overview": overview, "anomalies": [],
            "developers": [{"name": "Анна", "summary": summary}]}, facts)]
        return ["; ".join(found)] if found else []

    assert problems("В работе 14 задач, закрыто 4.", "Взяла в работу возвраты (TEAM-6).") == []
    assert "чужие" in problems("Завершена TEAM-7.", "Взяла возвраты.")[0]
    assert "взята в работу" in problems("Всё идёт.", "Передала возвраты на проверку.")[0]
    assert "взята в работу" in problems("Всё идёт.", "Продолжает возвраты.")[0]
    assert "28" in problems("Всего 28 задач.", "Взяла возвраты.")[0]
    assert "простоя" in problems("Всё идёт.", "Задача стоит без изменений.")[0]
    assert "прогресс есть" in problems("Всё идёт.", "Прогресс не зафиксирован.")[0]
    assert "ничего не закрыто" in problems("Всё идёт.", "Завершила возвраты.")[0]
    assert "оценка человека" in problems("Всё идёт.", "Анна не работает.")[0]
    assert reports.fallback("standup", {"name": "Анна"}, "summary", facts) == (
        "Возвраты: взята в работу.")
    assert reports.goal_result(["A-1", "A-2"], {"A-1", "A-2"}) == "достигнута, готово 2 из 2"
    assert reports.goal_result(["A-1", "A-2"], {"A-1"}) == "частично, готово 1 из 2"


def test_seeder_resumes_after_lost_connection(cfg):
    """Обрыв посередине: второй запуск создаёт только недостающее и не плодит дубли."""
    issues, state = {}, {"calls": 0, "fail_at": 40}
    names = {"p": "indeterminate", "d": "done"}

    def handler(request):
        state["calls"] += 1
        if state["calls"] == state["fail_at"]:
            raise httpx.ConnectError("обрыв")
        path = request.url.path
        if path.endswith("/issuetypes"):
            return httpx.Response(200, json={"issueTypes": [
                {"id": "1", "name": "Epic", "hierarchyLevel": 1}, {"id": "2", "name": "Task"}]})
        if path.endswith("/search/jql"):
            return httpx.Response(200, json={"issues": [{"key": k, "fields": {
                "summary": v[0], "status": {"statusCategory": {"key": v[1]}}}} for k, v in issues.items()]})
        if path.endswith("/transitions"):
            if request.method == "POST":
                issues[path.split("/")[-2]][1] = names[json.loads(request.content)["transition"]["id"]]
                return httpx.Response(204)
            return httpx.Response(200, json={"transitions": [
                {"id": i, "to": {"name": i, "statusCategory": {"key": c}}} for i, c in names.items()]})
        key = f"TEAM-{len(issues) + 1}"
        issues[key] = [json.loads(request.content)["fields"]["summary"], "new"]
        return httpx.Response(201, json={"key": key})

    tickets = dataset.build(cfg.now())
    with httpx.Client(base_url="https://x.test", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.ConnectError):
            seed_jira.seed(client, "TEAM", tickets)
        assert 0 < len(issues) < len(tickets)
        seed_jira.seed(client, "TEAM", tickets, seed_jira.existing_issues(client, "TEAM"))
    assert sorted(v[0] for v in issues.values()) == sorted(t.summary for t in tickets)
    assert sum(v[1] == "done" for v in issues.values()) == sum(t.status == "done" for t in tickets)


def test_reads_by_key_when_search_index_lags(cfg, monkeypatch):
    """Поиск пуст, но задачи читаются по ключам через тот же MCP-сервер (случай из живой Jira)."""
    real = Agent._search

    async def lagging(self, jql):
        await real(self, jql)
        return {}

    monkeypatch.setattr(Agent, "_search", lagging)
    assert run_demo(cfg)
    sprint = cfg.note("sprint_file").read_text(encoding="utf-8")
    assert "закрыто 7 из 18" in sprint and "закрыто 9 из 22" in sprint


def test_empty_jira_keeps_previous_report(cfg):
    """Ноль задач без ошибки: отчёт не сдаётся, старая заметка остаётся."""
    class Empty:
        async def tool_specs(self):
            return []

        async def call(self, name, args):
            if name == "jira_get_issue":
                raise RuntimeError("Issue not found")
            return {"total": -1, "issues": []}

    class LLM(ScriptedLLM):
        pass

    now = cfg.now()
    with pytest.raises(RuntimeError, match="0 задач"):
        asyncio.run(Agent(LLM(), Empty(), cfg).run(
            "standup", "project = TEAM", lambda i: analytics.standup(i, now, cfg), "сегодня"))


def test_goal_links_from_human_win(cfg):
    """Задачи, указанные в цели человеком, берутся без LLM; чужие ключи от LLM отбрасываются."""
    class LLM:
        asked = 0

        async def complete(self, messages, tools):
            self.asked += 1
            assert not tools
            return {"content": '["TEAM-2", "TEAM-99"]'}

    agent = Agent(LLM(), None, cfg)
    agent.facts = {"done": [{"key": "TEAM-1", "summary": "А"}],
                   "carry_over": [{"key": "TEAM-2", "summary": "Б"}]}
    assert asyncio.run(agent._link_goal("Сделать А [[TEAM-1]]")) == ["TEAM-1"] and not agent.llm.asked
    assert asyncio.run(agent._link_goal("Сделать Б")) == ["TEAM-2"] and agent.llm.asked == 1
    assert analytics.split_goals("1. Один.\n\n- [ ] Два\n* Три") == ["Один", "Два", "Три"]


def test_partial_fix_is_merged_into_draft():
    """Модель может прислать только исправленное; выдуманные элементы отбрасываются."""
    facts = {"goals": [{"number": "1"}], "carry_over": [{"key": "TEAM-1"}, {"key": "TEAM-2"}]}
    draft = {"overview": "итог", "goals": [{"number": "1", "comment": "да"}], "carry_over": [
        {"key": "TEAM-1", "reason": "старое"}, {"key": "TEAM-2", "reason": "хорошо"},
        {"key": "TEAM-9", "reason": "выдумка"}]}
    fixed = reports.merge("retro", draft, {"overview": "", "carry_over": [
        {"key": "TEAM-1", "reason": "новое"}]}, facts)
    assert fixed == {"overview": "итог", "goals": draft["goals"], "carry_over": [
        {"key": "TEAM-1", "reason": "новое"}, {"key": "TEAM-2", "reason": "хорошо"}]}
    assert reports.validate("retro", fixed, facts) == []


@pytest.mark.parametrize("text, wrong", [
    ("Блокировок нет, осталась проверка.", False), ("Без блокировок, стоит перенести.", False),
    ("Не заблокирована, можно закрыть.", False), ("Нет блокировки и простоя.", False),
    ("Заблокирована, перенести.", True), ("Простаивает неделю.", True),
    ("Стоит уже неделю.", True)])
def test_true_negation_is_allowed(text, wrong):
    assert bool(reports._text_problems(text, {}, idle=False)) is wrong


def test_reports_stay_correct_hours_after_seeding(cfg):
    """Через два часа после сидера «простаивает 4 дня» остаётся верной фразой (случай из живого запуска)."""
    now = cfg.now()
    issues = [analytics.normalize({
        "key": f"TEAM-{n}", "summary": t.summary, "labels": t.labels, "description": t.description,
        "created": now.isoformat(), "issue_type": {"name": "Epic" if t.is_epic else "Task"},
        "parent": f"TEAM-{t.parent + 1}" if t.parent is not None else None}, cfg)
        for n, t in enumerate(dataset.build(now - timedelta(hours=2)), 1)]
    facts = analytics.standup(issues, now, cfg)
    days = {a["key"]: a["idle_days"] for d in facts["developers"] for a in d["anomalies"]}
    assert days == {"TEAM-7": 6, "TEAM-10": 5, "TEAM-17": 4, "TEAM-23": 4}
    report = {"overview": "Закрыто 4 задачи, внимания требуют 4.", "developers": [
        {"name": d["name"], "summary": f"Задача без движения {d['anomalies'][0]['idle_days']} дней."
         if d["anomalies"] else reports.fallback("standup", d, "summary", facts)} for d in facts["developers"]],
        "anomalies": [{"key": k, "comment": f"Простаивает {v} дня."} for k, v in days.items()]}
    assert reports.review("standup", report, facts) == []

    epic = analytics.epics(issues, now, cfg, "Мобильное приложение 3.0")
    assert [t["key"] for t in epic["epics"][0]["stale"]] == ["TEAM-17"]
    texts = {"key": "TEAM-2", "progress": "Готово 3 из 10 задач эпика.", "risk": "Нет рисков", "closed_keys": []}
    assert [f for _, f, _ in reports.review("epics", {"overview": "Итог.", "epics": [texts]}, epic)] == ["risk"]
    texts |= {"progress": "Готово 3 из 7 задач эпика.", "risk": "Экран оплаты без движения 4 дня."}
    assert [f for _, f, _ in reports.review("epics", {"overview": "Итог.", "epics": [texts]}, epic)] == ["progress"]


def test_events_match_status_changes(cfg):
    """Три ошибки из живого запуска: закрытую и взятую в работу задачи модель назвала переданными на проверку."""
    now = cfg.now()
    issues = [analytics.normalize({"key": f"TEAM-{n}", "summary": t.summary, "labels": t.labels,
                                   "description": t.description, "created": now.isoformat()}, cfg)
              for n, t in enumerate(dataset.build(now), 1)]
    facts = analytics.standup(issues, now, cfg)
    events = {p["key"]: p["event"] for d in facts["developers"] for p in d["progress"]}
    assert (events["TEAM-5"], events["TEAM-6"], events["TEAM-9"], events["TEAM-26"]) == (
        "закрыта", "взята в работу", "взята в работу", "передана на проверку")
    wrong = {"Анна Смирнова": "Передала API на проверку и взяла в работу возвраты.",
             "Олег Фомин": "Передал лимиты на проверку.", "Роман Дьяков": "Передал регресс на проверку."}
    report = {"overview": "Итог.", "anomalies": [], "developers": [
        {"name": d["name"], "summary": wrong.get(d["name"]) or reports.fallback("standup", d, "summary", facts)}
        for d in facts["developers"]]}
    assert {item["name"] for item, _, _ in reports.review("standup", report, facts)} == set(wrong)


def test_submission_has_no_secrets(tmp_path):
    from scripts import build_submission
    root = tmp_path / "project"
    for name, text in {".env": "JIRA_API_TOKEN='secret-token-123'\n", "config.yaml": "a: 1", "main.py": "x = 1",
                       "docs/agent_loop.png": "png", "vault/Daily/n.md": "Заметка", "logs/start.log": "ok",
                       ".venv313/lib.py": "нет", "demo_vault/n.md": "нет"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    out = build_submission.build(root, tmp_path / "out")
    names = {n.split("/", 1)[1] for n in build_submission.zipfile.ZipFile(out).namelist()}
    assert names == {"config.yaml", "main.py", "docs/agent_loop.png", "docs/live_result/Daily/n.md",
                     "docs/live_result/start.log"}
    (root / "main.py").write_text("t = 'secret-token-123'", encoding="utf-8")
    with pytest.raises(SystemExit, match="JIRA_API_TOKEN"):
        build_submission.build(root, tmp_path / "out")


def test_fallback_texts_pass_the_same_check(cfg):
    """Фразы, которыми код заменяет неудачные пояснения, сами проходят проверку фактов."""
    now = cfg.now()
    issues = [analytics.normalize({
        "key": f"TEAM-{n}", "summary": t.summary, "labels": t.labels, "description": t.description,
        "created": now.isoformat(), "issue_type": {"name": "Epic" if t.is_epic else "Task"},
        "parent": f"TEAM-{t.parent + 1}" if t.parent is not None else None}, cfg)
        for n, t in enumerate(dataset.build(now), 1)]
    cases = {"standup": (analytics.standup(issues, now, cfg), {"developers": "summary", "anomalies": "comment"}),
             "epics": (analytics.epics(issues, now, cfg, "Новая система оплаты, Мобильное приложение 3.0"),
                       {"epics": "progress"})}
    for kind, (facts, fields) in cases.items():
        report = {"overview": reports.fallback(kind, {}, "overview", facts)}
        for name, (key, ids) in reports.expected(kind, facts).items():
            report[name] = [{key: i, "closed_keys": []} for i in ids]
            for item in report[name]:
                for field in (fields[name], *(["risk"] if kind == "epics" else [])):
                    item[field] = reports.fallback(kind, item, field, facts)
        assert reports.review(kind, report, facts) == []


def test_carry_over_advice_agrees_with_goals():
    """Из живого запуска: задача входит в цель, а модель пишет, что не входит."""
    facts = {"goals": [{"number": "1", "goal": "Оплата", "task_keys": ["TEAM-1", "TEAM-2"], "result": "x"}],
             "sprint": "Спринт 12", "finished": True, "scope_creep": [], "done": [{"key": "TEAM-1", "summary": "API"}],
             "done_total": 1, "total": 3, "committed_done": 1, "committed": 3, "carry_over": [
                 {"key": "TEAM-2", "summary": "Экран", "status": "In Review", "blocked": False, "for_goal": "1"},
                 {"key": "TEAM-3", "summary": "Тема", "status": "To Do", "blocked": False}]}

    def bad(key, reason):
        report = {"overview": "Итог.", "goals": [], "carry_over": [{"key": key, "reason": reason}]}
        return bool(reports.review("retro", report, facts))

    assert bad("TEAM-2", "Вернуть в бэклог, так как задача не входит в цели текущего спринта.")
    assert not bad("TEAM-2", "Успеть закрыть: входит в цель 1, осталась проверка.")
    assert bad("TEAM-3", "Успеть закрыть, задача критична для цели 1.")
    assert not bad("TEAM-3", "Вернуть в бэклог, не связана с целями спринта.")
    for task in facts["carry_over"]:
        assert not bad(task["key"], reports.fallback("retro", {"key": task["key"]}, "reason", facts))
    assert reports.fallback("retro", {"number": "1"}, "comment", facts) == "Закрыто: API. Осталось: Экран."
