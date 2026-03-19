# Invoice Extraction CLI - LLM Prompt Tester

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set API keys in `.env`:

   ```env
   GEMINI_API_KEY=
   OPENAI_API_KEY=
   ```

## Commands

```bash
python src/main.py models
python src/main.py extract --invoice ./samples/invoice1.pdf --model gpt-4o
python src/main.py extract --invoice ./samples/invoice1.pdf --model gpt-4o,gpt-4o-mini,gemini-2.0-flash --save
python src/main.py extract --invoice ./samples/invoice1.pdf --model all
python src/main.py batch --dir ./samples --model gpt-4o-mini --save
```

## Streamlit UI

Run the UI:

```bash
streamlit run streamlit_app.py
```

In the UI you can:

- Upload an invoice PDF/image and preview it
- Select one, many, or all models
- Configure prompts from defaults, one shared prompt, or provider-specific prompts
- Set API keys directly in the UI (optional save to `.env`)
- Compare invoice and extracted output side by side
- Compare extracted output against expected JSON
- Save extraction JSON files to `results/`

## Prompt Selection

- By default, prompts are provider-specific:
  - `prompts/openai.txt` for OpenAI models
  - `prompts/gemini.txt` for Gemini models
- Use `--prompt <path>` on `extract` or `batch` to force one shared prompt for all selected models in that run.
- Use `--prompt-map <path>` on `extract` or `batch` for per-model and per-provider prompt assignment.
- `--prompt` and `--prompt-map` are mutually exclusive.

Example prompt map (`prompts/prompt_map.example.json`):

```json
{
   "default": "./openai.txt",
   "providers": {
      "openai": "./openai.txt",
      "gemini": "./gemini.txt"
   },
   "models": {
      "gpt-4o": "./openai.txt",
      "gemini-2.0-flash": "./gemini.txt"
   }
}
```

Prompt resolution precedence:

1. `models[model_id]`
2. `providers[provider_name]`
3. `default`
4. Built-in provider defaults (`prompts/openai.txt`, `prompts/gemini.txt`)
