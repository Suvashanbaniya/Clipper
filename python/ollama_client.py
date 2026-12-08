"""Local Ollama HTTP client with timeouts, retries, and JSON helpers."""

import json
import time
from typing import Any
import requests

from config.settings import get_settings


def check_ollama_health(base_url: str | None = None, timeout: int = 5) -> dict[str, Any]:
    """Check whether the local Ollama server is reachable and list installed models."""
    settings = get_settings()
    url = (base_url or settings.ollama_base_url).rstrip("/")
    try:
        response = requests.get(f"{url}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        models = [m.get("name") for m in payload.get("models", []) if m.get("name")]
        return {"available": True, "url": url, "models": models}
    except requests.RequestException as error:
        return {"available": False, "url": url, "models": [], "error": str(error)}


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, handling optional code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Ollama response did not contain a valid JSON object.")

    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from Ollama.")
    return parsed


def ask_ollama(
    prompt: str,
    *,
    model: str | None = None,
    expect_json: bool = False,
    temperature: float = 0.2,
    timeout: int | None = None,
    retries: int = 2,
) -> str:
    """Send a generation prompt to local Ollama with timeout and retry support."""
    settings = get_settings()
    chosen_model = model or settings.ollama_model
    chosen_timeout = timeout or settings.ollama_timeout_seconds
    url = f"{settings.ollama_base_url}/api/generate"

    payload: dict[str, Any] = {
        "model": chosen_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
        },
    }
    if expect_json:
        payload["format"] = "json"

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=chosen_timeout,
            )
            response.raise_for_status()
            body = response.json()
            if "response" not in body:
                raise ValueError(f"Unexpected Ollama response payload: {body}")
            return str(body["response"])
        except (requests.RequestException, ValueError) as error:
            last_error = error
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        f"Ollama request failed after {retries + 1} attempts ({url}): {last_error}"
    ) from last_error


def unload_ollama_model(model: str | None = None) -> None:
    """Ask Ollama to immediately unload the model from GPU VRAM (keep_alive=0)."""
    settings = get_settings()
    chosen_model = model or settings.ollama_model
    url = f"{settings.ollama_base_url}/api/generate"
    try:
        requests.post(
            url,
            json={"model": chosen_model, "keep_alive": 0},
            timeout=10,
        )
    except requests.RequestException:
        pass
