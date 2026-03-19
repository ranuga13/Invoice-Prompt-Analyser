from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def extract(self, image_base64: str, mime_type: str, system_prompt: str, model_id: str) -> str:
        """
        Sends the invoice image to the LLM and returns the raw string response.

        Args:
            image_base64: the invoice image as a base64-encoded string
            mime_type: "image/png" or "image/jpeg"
            system_prompt: the loaded prompt string
            model_id: the exact model string to pass to the SDK

        Returns:
            Raw string response from the model (JSON expected)
        """


@dataclass(frozen=True)
class ModelEntry:
    id: str
    provider: str
    label: str


class InvalidModelError(ValueError):
    pass


class InvalidJSONResponseError(ValueError):
    def __init__(self, model_id: str, raw_response: str) -> None:
        super().__init__(f"Response from model '{model_id}' is not valid JSON.")
        self.model_id = model_id
        self.raw_response = raw_response


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = PROJECT_ROOT / "models.json"


def load_model_registry() -> dict[str, ModelEntry]:
    with MODELS_PATH.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)

    models = payload.get("models", [])
    registry: dict[str, ModelEntry] = {}
    for item in models:
        entry = ModelEntry(
            id=item["id"],
            provider=item["provider"],
            label=item.get("label", item["id"]),
        )
        registry[entry.id] = entry
    return registry


def resolve_model_ids(model_arg: str, registry: dict[str, ModelEntry]) -> list[str]:
    if model_arg.strip().lower() == "all":
        return list(registry.keys())

    requested = [part.strip() for part in model_arg.split(",") if part.strip()]
    unknown = [model_id for model_id in requested if model_id not in registry]

    if unknown:
        valid = ", ".join(registry.keys())
        raise InvalidModelError(
            f"Unknown model(s): {', '.join(unknown)}\nValid model IDs: {valid}"
        )

    return requested


def get_provider_name_for_model(model_id: str, registry: dict[str, ModelEntry]) -> str:
    if model_id not in registry:
        raise InvalidModelError(f"Unknown model: {model_id}")
    return registry[model_id].provider


def get_provider_adapter(provider_name: str) -> LLMProvider:
    if provider_name == "gemini":
        try:
            module = import_module("providers.gemini")
        except ModuleNotFoundError:
            module = import_module("src.providers.gemini")
        return module.GeminiProvider()

    if provider_name == "openai":
        try:
            module = import_module("providers.openai_provider")
        except ModuleNotFoundError:
            module = import_module("src.providers.openai_provider")
        return module.OpenAIProvider()

    raise InvalidModelError(f"Unsupported provider: {provider_name}")


def extract_json_from_response(raw_response: str, model_id: str) -> dict[str, Any]:
    try:
        return json.loads(raw_response)
    except json.JSONDecodeError:
        cleaned = _strip_markdown_fences(raw_response)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise InvalidJSONResponseError(model_id=model_id, raw_response=raw_response) from exc


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text
