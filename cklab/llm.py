"""OpenAI-compatible LLM client for cklab Controller, Child, and Playbook Distiller."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _load_api_key() -> str:
    for key in ("CKLAB_LLM_API_KEY", "OPENAI_API_KEY", "LLMHUB_API_KEY"):
        if os.environ.get(key):
            return os.environ[key]
    env_path_str = os.environ.get("CKLAB_ENV_FILE")
    candidates = [Path(env_path_str)] if env_path_str else [Path.home() / ".codex" / ".env"]
    for env_path in candidates:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().removeprefix("export ").strip()
                v = v.strip().strip('"').strip("'")
                if k in ("CKLAB_LLM_API_KEY", "OPENAI_API_KEY", "LLMHUB_API_KEY") and v:
                    return v
    raise RuntimeError("Missing API key: set OPENAI_API_KEY or CKLAB_LLM_API_KEY.")


def extract_json_object(text: str) -> Any:
    text = text.strip()
    # Strip fenced markdown blocks if present
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Locate outermost {...}
        s = text.find("{")
        e = text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s : e + 1])
        raise


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout_s: int = 180,
        max_retries: int = 3,
        seed: int | None = None,
    ) -> None:
        self.model = model or os.environ.get("CKLAB_LLM_MODEL", "gpt-5.4")
        self.base_url = (
            base_url
            or os.environ.get("CKLAB_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.seed = seed
        self._api_key = _load_api_key()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 4096) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        body = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=body,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.total_calls += 1
                usage = data.get("usage") or {}
                self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
                msg = data["choices"][0]["message"]
                return str(msg.get("content") or "")
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")

    def complete_json(self, user_prompt: str, system: str = "You are a GPU kernel optimization expert. Return valid JSON only.") -> Any:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]
        last_err: Exception | None = None
        for attempt in range(3):
            out = self.chat(messages, max_tokens=4096)
            try:
                return extract_json_object(out)
            except json.JSONDecodeError as exc:
                last_err = exc
                if attempt < 2:
                    messages.append({"role": "assistant", "content": out[:2000]})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your previous reply was not valid JSON ({exc}). Return ONLY a valid JSON object without extra prose.",
                        }
                    )
        raise RuntimeError(f"LLM did not return valid JSON after 3 attempts: {last_err}")
