"""Клиент LLM с OpenAI-совместимым API (Ollama, Groq, OpenRouter) и поддержкой Tool Calling."""
from __future__ import annotations

import asyncio

import httpx


class LLMClient:
    label = None

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.1,
                 reasoning: str = ""):
        self.url = base_url.rstrip("/") + "/chat/completions"
        # к модели на своём компьютере обращаемся напрямую, минуя системный прокси или VPN
        self.use_proxy = httpx.URL(self.url).host not in ("127.0.0.1", "localhost")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        # можно указать несколько моделей через запятую: OpenRouter возьмёт первую доступную
        self.models = [name.strip() for name in model.split(",") if name.strip()]
        self.temperature, self.reasoning = temperature, reasoning

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        payload = {"model": self.models[0], "messages": messages,
                   "temperature": self.temperature}
        if tools:
            payload |= {"tools": tools, "tool_choice": "auto"}
        if self.reasoning:  # например, none отключает долгие рассуждения локальной модели
            payload["reasoning_effort"] = self.reasoning
        if len(self.models) > 1 and "openrouter.ai" in self.url:
            payload["models"] = self.models[:3]
        error = ""
        async with httpx.AsyncClient(timeout=900, trust_env=self.use_proxy) as client:
            for attempt in range(6):
                pause = min(2 ** attempt * 2, 30)
                try:
                    response = await client.post(self.url, headers=self.headers, json=payload)
                except httpx.TransportError as exc:
                    error = f"сеть: {exc}"
                else:
                    if response.status_code == 200:
                        data = response.json()
                        if data.get("choices"):
                            return data["choices"][0]["message"]
                        error = str(data.get("error", data))[:500]
                    else:
                        error = f"HTTP {response.status_code}: {response.text[:500]}"
                        # Groq отвечает 400, если модель сформировала неверный вызов
                        retry = response.status_code in (408, 429) or response.status_code >= 500
                        if not retry and "tool_use_failed" not in response.text:
                            break
                        if (after := response.headers.get("retry-after", "")).replace(".", "").isdigit():
                            pause = min(float(after) + 1, 65)  # лимит бесплатного тарифа
                await asyncio.sleep(pause)
        raise RuntimeError(f"LLM недоступна. {error}")
