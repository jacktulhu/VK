"""Детерминированные расчёты. Даты, статусы и дельты считает код, а не LLM."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

REVIEW_RE = re.compile(r"review|проверк|ревью", re.I)
SIM_CODES = {"todo": "To Do", "progress": "In Progress", "review": "In Review", "done": "Done"}
SIM_RE = re.compile(r"(?:Тестов\w+ \w+\. )?simhist created (\d+)((?: then \d+ [a-z]+)*)")


@dataclass
class Issue:
    key: str
    summary: str
    type: str
    status: str
    category: str                       # todo, in_progress, done
    assignee: str
    team: str
    parent: str | None
    blocked: bool
    created: datetime
    history: list[tuple[datetime, str, str]] = field(default_factory=list)
    added_to_sprint: datetime | None = None

    @property
    def last_move(self) -> datetime:
        return self.history[-1][0] if self.history else self.created

    @property
    def done_at(self) -> datetime | None:
        return self.last_move if self.category == "done" else None


def _date(value: str) -> datetime:
    # mcp-atlassian отдаёт created как "2026-12-23 08:49:09 UTC": процессу задан TZ=UTC
    value = value.removesuffix(" UTC")
    value = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value.replace("Z", "+00:00"))
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def category_of(name: str, cfg) -> str | None:
    for category, names in cfg["analysis"]["statuses"].items():
        if name.casefold() in (n.casefold() for n in names):
            return category
    return None


def normalize(raw: dict, cfg) -> Issue:
    """Привести ответ MCP-сервера Jira к внутренней модели."""
    labels = raw.get("labels") or []
    tagged = {p: l[len(p):].replace("_", " ") for l in labels for p in ("dev_", "team_")
              if l.startswith(p)}
    status = raw.get("status") or {}
    status_name = status.get("name", "To Do")
    created = _date(raw["created"])
    history, added = [], None
    marker = cfg["jira"]["sprint_marker"].casefold()
    for change in raw.get("changelogs") or []:
        when = _date(change["created"])
        for item in change.get("items", []):
            name = (item.get("field") or "").casefold()
            if name == "status":
                history.append((when, item.get("from_string") or "", item.get("to_string") or ""))
            elif name in ("sprint", "labels"):
                was, now = ((item.get(k) or "").casefold() for k in ("from_string", "to_string"))
                if marker in now and marker not in was:
                    added = when
    # Jira Cloud не даёт задать даты задним числом, поэтому сидер кладёт
    # имитацию истории в описание задачи.
    match = SIM_RE.search(raw.get("description") or "")
    if match and cfg["analysis"]["use_simulated_history"]:
        def ts(value): return datetime.fromtimestamp(int(value), timezone.utc)
        created, added, history, current = ts(match[1]), None, [], "To Do"
        for when, code in re.findall(r"then (\d+) ([a-z]+)", match[2]):
            history.append((ts(when), current, SIM_CODES[code]))
            current = SIM_CODES[code]
        status_name, status = current, {}
    history.sort(key=lambda h: h[0])
    category = category_of(status_name, cfg)
    if category is None:
        text = (status.get("category") or "").casefold()
        category = ("done" if text in ("done", "готово", "выполнено")
                    else "todo" if text in ("to do", "new", "к выполнению") else "in_progress")
    assignee = raw.get("assignee") or {}
    name = assignee.get("display_name") if isinstance(assignee, dict) else str(assignee)
    parent = raw.get("parent")
    return Issue(
        key=raw["key"], summary=raw.get("summary", ""),
        type=(raw.get("issue_type") or {}).get("name", ""),
        status=status_name, category=category,
        assignee=tagged.get("dev_") or name or "Не назначен",
        team=tagged.get("team_", "Без направления"),
        parent=parent.get("key") if isinstance(parent, dict) else parent,
        blocked=cfg["analysis"]["blocked_label"] in labels,
        created=created, history=history, added_to_sprint=added or created)


def event_of(issue: Issue, moves: list, cfg) -> str:
    """Что произошло с задачей за период, готовыми словами: модель путала статусы."""
    if issue.category == "done":
        return "закрыта"
    if REVIEW_RE.search(issue.status):
        return "передана на проверку"
    if issue.category == "in_progress" and category_of(moves[0][1], cfg) == "todo":
        return "взята в работу"
    return f"переведена в статус {issue.status}"


def brief(issue: Issue) -> dict:
    return {"key": issue.key, "summary": issue.summary, "status": issue.status}


def split_epics(issues: list[Issue]) -> tuple[dict[str, Issue], list[Issue]]:
    parents = {i.parent for i in issues if i.parent}
    epics = {i.key: i for i in issues
             if i.key in parents or i.type.casefold() in ("epic", "эпик")}
    return epics, [i for i in issues if i.key not in epics]


def standup(issues: list[Issue], now: datetime, cfg) -> dict:
    since = now - timedelta(hours=cfg["analysis"]["delta_hours"])
    stale = timedelta(hours=cfg["analysis"]["stale_hours"])
    people: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"progress": [], "focus": [], "anomalies": []})
    for issue in split_epics(issues)[1]:
        person = people[issue.team, issue.assignee]
        moves = [h for h in issue.history if since <= h[0] <= now]
        if moves:
            chain = [moves[0][1]] + [m[2] for m in moves]
            person["progress"].append({**brief(issue), "moves": " → ".join(chain),
                                       "event": event_of(issue, moves, cfg)})
        if issue.category == "in_progress":
            person["focus"].append(brief(issue))
        idle = now - issue.last_move
        is_stale = issue.category == "in_progress" and idle > stale
        if issue.category != "done" and (issue.blocked or is_stale):
            person["anomalies"].append({
                **brief(issue), "blocked": issue.blocked, "stale": is_stale,
                "idle_days": idle.days})  # целые дни: так же пишет человек
    developers = [{"team": t, "name": n, **data}
                  for (t, n), data in sorted(people.items()) if any(data.values())]
    alerts = [a for d in developers for a in d["anomalies"]]
    return {"totals": {
                "date": f"{now:%Y-%m-%d}", "period_hours": cfg["analysis"]["delta_hours"],
                "active_developers": len(developers),
                "moved_last_period": sum(len(d["progress"]) for d in developers),
                "closed_last_period": sum(category_of(p["status"], cfg) == "done"
                                          for d in developers for p in d["progress"]),
                "in_progress": sum(len(d["focus"]) for d in developers),
                "need_attention": len(alerts),
                "blocked": sum(a["blocked"] for a in alerts),
                "stale": sum(a["stale"] for a in alerts)},
            "done_names": cfg["analysis"]["statuses"]["done"], "developers": developers}


def epics(issues: list[Issue], now: datetime, cfg, priorities: str) -> dict:
    since = now - timedelta(days=cfg["analysis"]["epics_period_days"])
    stale = timedelta(hours=cfg["analysis"]["stale_hours"])
    all_epics, tasks = split_epics(issues)
    low = priorities.casefold()
    target = {k: e for k, e in all_epics.items()
              if re.search(rf"\b{re.escape(k.casefold())}\b(?!-)", low) or e.summary.casefold() in low}
    result = []
    for key, epic in target.items():
        children = [t for t in tasks if t.parent == key]
        done = sum(t.category == "done" for t in children)
        result.append({
            "key": key, "summary": epic.summary, "total": len(children), "done_total": done,
            "percent": round(100 * done / len(children)) if children else 0,
            "not_started": sum(t.category == "todo" for t in children),
            "active": [brief(t) for t in children if t.category == "in_progress"],
            "stale": [{**brief(t), "idle_days": (now - t.last_move).days} for t in children
                      if t.category == "in_progress" and now - t.last_move > stale],
            "blocked": [brief(t) for t in children if t.blocked and t.category != "done"]})
    # весь поток закрытых задач: по целевым эпикам его фильтрует LLM, код проверяет результат
    stream = [{"key": t.key, "summary": t.summary, "epic": t.parent} for t in tasks
              if t.done_at and t.done_at >= since]
    return {"priorities_text": priorities, "period_days": cfg["analysis"]["epics_period_days"],
            "closed_stream": stream, "epics": result}


def split_goals(text: str) -> list[str]:
    """Каждый пункт списка в разделе целей это отдельная цель."""
    lines = (re.sub(r"^\s*(?:\d+[.)]|[-*+](?: \[.\])?)\s+", "", line).strip() for line in text.splitlines())
    return [line.rstrip(".") for line in lines if line]


def retro(issues: list[Issue], start: datetime, goals: str) -> dict:
    tasks = split_epics(issues)[1]
    creep = [t for t in tasks if t.added_to_sprint > start]
    done = [t for t in tasks if t.category == "done"]
    return {
        "goals": [{"number": str(n), "goal": g} for n, g in enumerate(split_goals(goals), 1)],
        "committed": len(tasks) - len(creep), "total": len(tasks),
        "committed_done": sum(t not in creep for t in done), "done_total": len(done),
        "done_percent": round(100 * len(done) / len(tasks)) if tasks else 0,
        "done": [brief(t) for t in done],
        "scope_creep": [{**brief(t), "added": t.added_to_sprint.isoformat()} for t in creep],
        "carry_over": [{**brief(t), "blocked": t.blocked, "added": f"{t.added_to_sprint:%Y-%m-%d}"} for t in tasks if t.category != "done"]}
