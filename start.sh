#!/bin/bash
# Полная проверка одной командой: bash start.sh
# Ввести ключи заново: bash start.sh --reset
# Только отчёты по настоящей Jira, без тестов и демо: bash start.sh --live
# LLM по умолчанию локальная (Ollama). Облачная Groq или OpenRouter: bash start.sh --cloud
# Ключи вводятся скрыто, сохраняются только в .env и вычищаются из журнала.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
LOG=logs/start.log
: > "$LOG"

PY=.venv313/bin/python
if [ ! -x "$PY" ]; then
  UV=$(command -v uv || echo .venv/bin/uv)
  if [ ! -x "$UV" ]; then python3 -m venv .venv && .venv/bin/pip install -q uv; UV=.venv/bin/uv; fi
  "$UV" venv --python 3.13 .venv313 && "$UV" pip install --python "$PY" -r requirements.txt || exit 1
fi

# Локальная модель: без регистрации, данные не покидают компьютер
MODEL_BASE=qwen3.5:9b
MODEL=vk-orchestrator
CLOUD=$([ "$1" = "--cloud" ] && echo 1)
if [ -z "$CLOUD" ] && { [ "$1" = "--reset" ] || ! grep -qsE "^LLM_BASE_URL=.*(groq|openrouter)" .env; }; then
  OLLAMA=$(command -v ollama || echo /Applications/Ollama.app/Contents/Resources/ollama)
  if [ ! -x "$OLLAMA" ]; then
    echo "Не найдена Ollama. Скачай её с ollama.com, перенеси в Программы, открой и запусти скрипт снова."
    exit 1
  fi
  if ! curl -s -m 3 http://127.0.0.1:11434/api/version > /dev/null; then
    nohup "$OLLAMA" serve > logs/ollama.log 2>&1 &
    for _ in $(seq 30); do curl -s -m 2 http://127.0.0.1:11434/api/version > /dev/null && break; sleep 1; done
  fi
  if ! "$OLLAMA" show "$MODEL" > /dev/null 2>&1; then
    echo "Скачиваю модель $MODEL_BASE, около 6,6 ГБ. Это делается один раз."
    "$OLLAMA" pull "$MODEL_BASE" || { echo "Модель не скачалась. Запусти скрипт ещё раз, загрузка продолжится."; exit 1; }
    # стандартного окна 4096 токенов мало для отчёта по 15 инженерам
    printf 'FROM %s\nPARAMETER num_ctx 16384\n' "$MODEL_BASE" > logs/Modelfile
    "$OLLAMA" create "$MODEL" -f logs/Modelfile > /dev/null 2>&1 || { echo "Не удалось подготовить модель"; exit 1; }
  fi
fi

RESET=$([ "$1" = "--reset" ] && echo 1) CLOUD=$CLOUD LOCAL_MODEL=$MODEL "$PY" - <<'PYCODE' || exit 1
import getpass, os, re, sys
from pathlib import Path
from dotenv import dotenv_values

sys.stdin = open("/dev/tty")
path = Path(".env")
have = {k: v or "" for k, v in dotenv_values(path).items()} if path.exists() else {}
if os.getenv("RESET"):
    have = {}

def ask(name, text, secret=False, placeholder="", check=r".+", fix=lambda v: v):
    if have.get(name) and have[name] != placeholder:
        return
    while True:
        value = fix((getpass.getpass if secret else input)(text + ": ").strip())
        if re.fullmatch(check, value):
            have[name] = value
            return
        print("Не похоже на правильное значение, попробуй ещё раз.")

cloud = re.search("groq|openrouter", have.get("LLM_BASE_URL", ""))
if os.getenv("CLOUD") and not cloud:
    have = {k: v for k, v in have.items() if not k.startswith("LLM_")}
elif not cloud:
    have |= {"LLM_BASE_URL": "http://127.0.0.1:11434/v1", "LLM_API_KEY": "ollama",
             "LLM_MODEL": os.environ["LOCAL_MODEL"], "LLM_REASONING": "none"}
ask("LLM_API_KEY", "Ключ OpenRouter или Groq (при вводе не виден, это нормально)", True, check=r"\S{20,}")
if have["LLM_API_KEY"].startswith("sk-or-"):
    have["LLM_BASE_URL"] = "https://openrouter.ai/api/v1"
    if ":free" not in have.get("LLM_MODEL", ""):
        have["LLM_MODEL"] = "z-ai/glm-5.3:free,nvidia/nemotron-3-ultra-550b-a55b:free,google/gemma-4-31b-it:free"
else:
    have.setdefault("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    have.setdefault("LLM_MODEL", "openai/gpt-oss-120b")
site = lambda v: "https://" + re.sub(r"^https?://", "", v).split("/")[0]
ask("JIRA_URL", "Адрес Jira, например mysite.atlassian.net", placeholder="https://your-site.atlassian.net",
    check=r"https://[\w-]+\.atlassian\.net", fix=site)
ask("JIRA_USERNAME", "Почта от Atlassian", placeholder="you@example.com", check=r"\S+@\S+")
ask("JIRA_API_TOKEN", "Токен Jira (при вводе не виден)", True, check=r"\S{20,}")
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
with os.fdopen(fd, "w") as out:
    out.writelines(f"{k}='{v}'\n" for k, v in have.items())
os.chmod(path, 0o600)
PYCODE

FAILED=0
step() {  # step "название" команда...
  echo; echo "== $1"; echo "== $1" >> "$LOG"; shift
  "$@" 2>&1 | tee -a "$LOG"
  local code=${PIPESTATUS[0]}
  echo "код завершения: $code" >> "$LOG"
  [ "$code" -eq 0 ] || FAILED=1
  return "$code"
}

if [ "$1" != "--live" ]; then
  step "Тесты" "$PY" -m pytest -q
  step "Демо с настоящей LLM" "$PY" -m orchestrator.main demo --real-llm
fi
if grep -qs "TEAM" logs/seeded; then
  echo "Задачи в Jira уже созданы, пропускаю"
else
  step "Тестовые задачи в Jira" "$PY" -m scripts.seed_jira && echo TEAM > logs/seeded
fi
step "Проверка: задачи видны в поиске Jira" "$PY" -m scripts.check_jira
step "Отчёты по настоящей Jira" "$PY" -m orchestrator.main run
step "Повторный запуск (без дублей)" "$PY" -m orchestrator.main run --report standup
step "Блоков в каждой заметке (должно быть 1)" grep -rc ":start -->" vault/Daily vault/Strategy/"Статус эпиков.md" vault/Sprints

"$PY" - <<'PYCODE'
from pathlib import Path
from dotenv import dotenv_values
log, text = Path("logs/start.log"), Path("logs/start.log").read_text(encoding="utf-8", errors="replace")
for name in ("LLM_API_KEY", "JIRA_API_TOKEN", "JIRA_USERNAME"):
    if (value := dotenv_values(".env").get(name)) and value != "ollama":
        text = text.replace(value, "***")
log.write_text(text, encoding="utf-8")
PYCODE
echo
if [ "$FAILED" -eq 0 ]; then
  "$PY" -m scripts.build_submission && echo "ГОТОВО: отчёты обновлены, комплект для сдачи собран"
else
  echo "ЕСТЬ ОШИБКИ: ключей в журнале нет. Напиши Claude: посмотри журнал"
  grep -qE "HTTP 401|ответила 40[13]" "$LOG" && echo "Похоже, ключ не принят. Ввести заново: bash start.sh --reset"
  grep -qi "data policy" "$LOG" && echo "Разреши бесплатные модели: openrouter.ai/settings/privacy"
  grep -q "per-day" "$LOG" && echo "Дневной лимит бесплатных запросов исчерпан, повтори завтра"
  true
fi
