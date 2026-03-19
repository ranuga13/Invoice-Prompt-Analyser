import os

import google.generativeai as genai


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing required environment variable: GEMINI_API_KEY")
        genai.configure(api_key=api_key)

    def extract(self, image_base64: str, mime_type: str, system_prompt: str, model_id: str) -> str:
        model = genai.GenerativeModel(model_id)
        response = model.generate_content(
            [
                {
                    "parts": [
                        {"text": system_prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": image_base64,
                            }
                        },
                    ]
                }
            ]
        )

        text = getattr(response, "text", None)
        if text:
            return text

        candidates = getattr(response, "candidates", []) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            parts = getattr(content, "parts", []) or []
            joined = "".join(getattr(part, "text", "") for part in parts if getattr(part, "text", None))
            if joined:
                return joined

        raise RuntimeError("Gemini returned an empty response.")
