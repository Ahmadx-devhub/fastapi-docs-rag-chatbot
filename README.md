# FastAPI documentation chat

Install the dependencies with `python -m pip install -r requirements.txt`. Put GROQ_API_KEY in your local .env and run `python main.py`. The first run downloads the embedding model and four tutorial pages. Subsequent runs reuse the local index.

Use `/search path parameters` to inspect matches without an LLM call. Ask a question to generate an answer with sources. The last six exchanges are kept. Enter `clear` to reset chat or `exit` to quit.
