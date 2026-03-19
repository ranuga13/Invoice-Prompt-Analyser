import os

from openai import OpenAI


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing required environment variable: OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key)

    @staticmethod
    def _model_uses_user_only_prompt(model_id: str) -> bool:
        return model_id.startswith("o1") or model_id.startswith("o3")

    def extract(self, image_base64: str, mime_type: str, system_prompt: str, model_id: str) -> str:
        image_url = f"data:{mime_type};base64,{image_base64}"

        user_text = "Extract invoice data and return only valid JSON."
        if self._model_uses_user_only_prompt(model_id):
            user_text = f"{system_prompt}\n\n{user_text}"

        user_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }

        messages = [user_message]
        if not self._model_uses_user_only_prompt(model_id):
            messages = [
                {"role": "system", "content": system_prompt},
                user_message,
            ]

        response = self.client.chat.completions.create(
            model=model_id,
            messages=messages,
        )

        content = response.choices[0].message.content
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            pieces = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if text:
                        pieces.append(text)
            if pieces:
                return "\n".join(pieces)

        raise RuntimeError("OpenAI returned an empty response.")
