# Arabic Keyboard Auto-Suggestions (AraGPT2)

An Arabic writing editor that suggests the next word as you type and can complete your sentence, using a locally-run Arabic GPT-2 model.

## What it does

- As you type, the app shows up to three next-word suggestions.
- Clicking a suggestion appends it to your text and asks for the next one.
- **Complete** extends the whole text by up to 50 more tokens.

This is a web editor, not a mobile keyboard extension.

## How it works

**Backend:** FastAPI. On startup it loads [`aubmindlab/aragpt2-medium`](https://huggingface.co/aubmindlab/aragpt2-medium) with `transformers` and generates locally, so there is no API key and no hosted inference service.

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /suggest` | `{"text": "..."}` | Up to 3 next-word suggestions |
| `POST /complete` | `{"text": "...", "max_length": 50}` | The text plus a continuation |

`/suggest` samples 3 sequences of at most 5 new tokens each (`top_k=50`, `top_p=0.95`), keeps the first word of each, and removes duplicates. `/complete` continues the text by up to `max_length` tokens (default 50).

**Frontend:** a single static page (`index.html`) served by the same app. It waits 600 ms after you stop typing, then calls `/suggest`; picking a chip appends the word and refreshes the suggestions.

## Run locally

```bash
cd "Llm project"
pip install -r requirements.txt
python main.py
```

Then open <http://localhost:8000>.

Start from inside the `Llm project` folder: the app serves static files from the current working directory, so launching it from the repo root serves the wrong folder.

The model is downloaded from Hugging Face on first run and loaded when the app starts, so the first launch takes a while.

## Limitations

- Runs on CPU by default, so generation is slow. The first request after startup is the slowest.
- Suggestions are next-word only, conditioned on the text in the box.
- No evaluation set yet, so output quality is judged by eye.
