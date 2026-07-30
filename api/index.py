"""
Data-Analyst Telegram Bot — Gemini-powered agent with a run_python tool.
Designed to run as a Vercel Python serverless function (webhook mode).

Env vars required (set in Vercel project settings):
  BOT_TOKEN                Telegram bot token from BotFather
  GEMINI_API_KEY            Google AI Studio / Gemini API key
  GEMINI_MODEL              e.g. "gemini-2.5-flash" (default set below)
  BASE_URL                  e.g. "https://tds-ga5-fawn.vercel.app"
  BLOB_READ_WRITE_TOKEN     auto-set by Vercel when you attach a Blob store
  WEBHOOK_SECRET            any random string, used to verify Telegram calls
"""

import contextlib
import io
import json
import os
import re
import time
import traceback

import requests
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

import google.generativeai as genai
from google.generativeai.types import content_types

app = FastAPI()

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")
BLOB_TOKEN = os.environ.get("BLOB_READ_WRITE_TOKEN", "")

TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

WALL_CLOCK_BUDGET_SECONDS = 35  # Stay under Vercel serverless 60s timeout
MAX_AGENT_STEPS = 5
LOG_BLOB_PATH = "databot/run.jsonl"
HISTORY_BLOB_PREFIX = "databot/history"

# In-memory store fallback for static log if Blob is missing/failing
MEMORY_LOGS = []

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

RUN_PYTHON_TOOL = {
    "function_declarations": [
        {
            "name": "run_python",
            "description": (
                "Execute Python code on the server and return whatever it prints to stdout. "
                "pandas, numpy, requests, bs4 (BeautifulSoup), openpyxl, and lxml are available. "
                "Use this to download public datasets (e.g. MOSPI XLSX/CSV/HTML tables) and compute "
                "the answer — never guess a number you could compute. print() whatever you need to see."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to execute.",
                    }
                },
                "required": ["code"],
            },
        }
    ]
}

SYSTEM_PROMPT = """You are a data-analysis agent that replies to a single Telegram message at a time.

Rules:
1. The user's LATEST message is the question to answer. Earlier messages in this chat are context
   (some tasks are multi-turn: data arrives across several messages before the real question).
2. If the latest message is only setup / partial data with no question yet (e.g. "I'll send more data
   next"), reply with a small JSON acknowledgement anyway, in the same {"answer": ..., "log_url": ...}
   shape — every message must get a reply.
3. Use the run_python tool to fetch and compute — never guess a number you could calculate. Only fall
   back to answering from your own knowledge if fetching/computing genuinely fails after a couple of
   tries.
4. Your FINAL reply must be exactly one JSON object and NOTHING else — no markdown fences, no prose
   before or after. Match the exact key/shape the question asked for. Put the literal string
   "__LOG_URL__" as the value of "log_url" — it will be substituted automatically.
5. Never add extra keys beyond what the question's requested JSON shape specifies (plus log_url).
"""


# ---------------------------------------------------------------------------
# Vercel Blob storage helpers (used for the public run log and chat history)
# ---------------------------------------------------------------------------

def blob_put(pathname: str, content: str, content_type: str = "application/json") -> str:
    """Upload/overwrite a blob and return its public URL."""
    if not BLOB_TOKEN:
        return ""
    resp = requests.put(
        f"https://blob.vercel-storage.com/{pathname}",
        headers={
            "authorization": f"Bearer {BLOB_TOKEN}",
            "x-content-type": content_type,
            "x-add-random-suffix": "0",
            "x-allow-overwrite": "1",
        },
        data=content.encode("utf-8"),
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["url"]


def blob_get(url: str) -> str:
    if not url:
        return ""
    resp = requests.get(url, timeout=10)
    if resp.status_code == 404:
        return ""
    resp.raise_for_status()
    return resp.text


def blob_find_url(pathname: str) -> str:
    if not BLOB_TOKEN:
        return ""
    try:
        resp = requests.get(
            "https://blob.vercel-storage.com",
            params={"prefix": pathname, "limit": "10"},
            headers={"authorization": f"Bearer {BLOB_TOKEN}"},
            timeout=8,
        )
        if resp.status_code != 200:
            return ""
        for b in resp.json().get("blobs", []):
            if b.get("pathname") == pathname:
                return b.get("url", "")
    except Exception:
        traceback.print_exc()
    return ""


def append_log(entry: dict):
    """Append one JSON line to memory logs and attempt Vercel Blob backup."""
    MEMORY_LOGS.append(entry)
    if not BLOB_TOKEN:
        return None
    try:
        existing_url = blob_find_url(LOG_BLOB_PATH)
        existing = blob_get(existing_url) if existing_url else ""
        new_content = existing + json.dumps(entry, default=str) + "\n"
        url = blob_put(LOG_BLOB_PATH, new_content, content_type="application/jsonl")
        return url
    except Exception:
        traceback.print_exc()
        return None


def load_history(chat_id: int) -> list:
    if not BLOB_TOKEN:
        return []
    key = f"{HISTORY_BLOB_PREFIX}/{chat_id}.json"
    url = blob_find_url(key)
    if not url:
        return []
    try:
        raw = blob_get(url)
        return json.loads(raw) if raw else []
    except Exception:
        return []


def save_history(chat_id: int, history: list):
    if not BLOB_TOKEN:
        return
    key = f"{HISTORY_BLOB_PREFIX}/{chat_id}.json"
    try:
        blob_put(key, json.dumps(history[-10:]), content_type="application/json")
    except Exception:
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Sandboxed python execution for the run_python tool
# ---------------------------------------------------------------------------

def run_python(code: str, namespace: dict) -> str:
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, namespace)
    except Exception:
        buf.write("\n[ERROR]\n" + traceback.format_exc())
    out = buf.getvalue()
    return out[-4000:]  # cap output length


# ---------------------------------------------------------------------------
# JSON extraction from the model's final text answer
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except Exception:
                    continue
    return {"answer": text}


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_agent(chat_id: int, user_text: str, log_entries: list) -> dict:
    start_time = time.time()
    history = load_history(chat_id)

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        tools=[RUN_PYTHON_TOOL],
    )

    gemini_history = []
    for turn in history:
        gemini_history.append({"role": turn["role"], "parts": [turn["text"]]})

    chat = model.start_chat(history=gemini_history)
    py_namespace = {}

    final_text = None
    message_to_send = user_text

    for step in range(MAX_AGENT_STEPS):
        over_budget = (time.time() - start_time) > WALL_CLOCK_BUDGET_SECONDS
        try:
            if over_budget:
                response = model.generate_content(
                    f"{SYSTEM_PROMPT}\n\nYou are out of time. Answer NOW with your best JSON "
                    f"answer based on everything gathered so far, exactly one JSON object, "
                    f"nothing else.\n\nQuestion: {user_text}"
                )
            else:
                response = chat.send_message(message_to_send)
        except Exception:
            log_entries.append({"step": step, "error": traceback.format_exc()})
            break

        candidate = response.candidates[0]
        function_call = None
        text_parts = []
        for part in candidate.content.parts:
            if getattr(part, "function_call", None) and part.function_call.name:
                function_call = part.function_call
            elif getattr(part, "text", None):
                text_parts.append(part.text)

        if function_call:
            code = function_call.args.get("code", "")
            log_entries.append({"step": step, "tool_call": "run_python", "code": code})
            output = run_python(code, py_namespace)
            log_entries.append({"step": step, "tool_output": output})

            if over_budget:
                final_text = "\n".join(text_parts) or output
                break

            message_to_send = content_types.to_content(
                {
                    "role": "function",
                    "parts": [
                        {
                            "function_response": {
                                "name": "run_python",
                                "response": {"output": output},
                            }
                        }
                    ],
                }
            )
            continue
        else:
            final_text = "\n".join(text_parts)
            break

    if final_text is None:
        final_text = '{"answer": "no response generated"}'

    log_entries.append({"final_text": final_text})

    parsed = extract_json(final_text)
    if "answer" not in parsed:
        parsed = {"answer": parsed}

    history.append({"role": "user", "text": user_text})
    history.append({"role": "model", "text": final_text})
    save_history(chat_id, history)

    return parsed


# ---------------------------------------------------------------------------
# Telegram helpers
# ---------------------------------------------------------------------------

def send_telegram_message(chat_id: int, text: str):
    if not BOT_TOKEN:
        print("[send_telegram_message] BOT_TOKEN is empty!")
        return None
    try:
        resp = requests.post(
            f"{TELEGRAM_API}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
        if resp.status_code != 200:
            print(f"[send_telegram_message] FAILED status={resp.status_code} body={resp.text}")
        return resp
    except Exception:
        print("[send_telegram_message] EXCEPTION:")
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"ok": True, "time": time.time()}


@app.get("/api/index")
def health_root():
    return {"ok": True, "time": time.time()}


@app.get("/run.jsonl")
@app.get("/api/run.jsonl")
def get_logs():
    lines = [json.dumps(entry, default=str) for entry in MEMORY_LOGS]
    return PlainTextResponse("\n".join(lines), media_type="application/jsonl")


@app.post("/api/index")
async def webhook(request: Request):
    if WEBHOOK_SECRET:
        header_secret = request.headers.get("x-telegram-bot-api-secret-token", "")
        if header_secret != WEBHOOK_SECRET:
            return {"ok": False}

    update = await request.json()
    message = update.get("message") or update.get("edited_message")
    if not message or "text" not in message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    user_text = message["text"]

    log_entries = [{"chat_id": chat_id, "question": user_text}]

    try:
        result = run_agent(chat_id, user_text, log_entries)
    except Exception:
        log_entries.append({"fatal_error": traceback.format_exc()})
        result = {"answer": "internal error"}

    print(f"[trace] chat_id={chat_id} question={user_text!r}")
    for entry in log_entries:
        print(json.dumps(entry, default=str)[:2000])

    fallback_log_url = f"{BASE_URL}/run.jsonl" if BASE_URL else "https://tds-ga5-fawn.vercel.app/run.jsonl"
    log_url = append_log({"chat_id": chat_id, "question": user_text, "trace": log_entries}) or fallback_log_url

    result["log_url"] = log_url
    reply_text = json.dumps(result)
    send_telegram_message(chat_id, reply_text)

    return {"ok": True}


@app.get("/api/test")
def test():
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        r = model.generate_content("Reply with Hello")
        return {"ok": True, "text": r.text}
    except Exception as e:
        return {"ok": False, "error": str(e)}