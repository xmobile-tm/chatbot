"""
main.py
-------
FastAPI backend for xmobile.com.tm SLM assistant.

Endpoints:
  POST /chat/text   — text input  → text + audio response
  POST /chat/voice  — audio input → text + audio response
  GET  /health      — sanity check

Run with:
  uvicorn main:app --host 0.0.0.0 --port 9000
"""

import os
import uuid
import tempfile
import httpx
import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Allow requests from xmobile.com.tm frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://xmobile.com.tm", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Service URLs ---
WHISPER_URL = "http://127.0.0.1:8080"    # whisper-server
LLAMA_URL   = "http://127.0.0.1:11434"   # llama-server (Qwen3.5 9B)
TTS_URL     = "http://127.0.0.1:8200"    # Qwen3-TTS server

# llama-server is OpenAI-API compatible, so we can use the openai SDK pointed locally
llm = OpenAI(api_key="not-needed", base_url=f"{LLAMA_URL}/v1")

# ChromaDB (persistent, same path as sync_db.py writes to)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("products")

SYSTEM_PROMPT = """Ты — помощник интернет-магазина xmobile.com.tm, который продаёт электронику и мобильные устройства.
Отвечай ТОЛЬКО на основе предоставленных данных о товарах ниже.
Правила:
- Если информации нет в данных — честно скажи "У меня нет такой информации, уточните у продавца".
- Не придумывай цены, характеристики, наличие или описания.
- Категории товаров могут быть иерархическими, например "Электроника > Телефоны > Смартфоны".
- Цена указана в манатах (TMT). Если цена не указана — так и скажи.
- Отвечай кратко и по делу, на русском языке."""


# --- In-memory session store for KV cache (conversation history per user) ---
# Key: session_id (string), Value: list of message dicts
# For MVP this is fine; for production use Redis or a DB.
sessions: dict[str, list[dict]] = {}
MAX_HISTORY_TURNS = 8   # keep last 8 turns to cap KV cache size


# ============================================================
# HELPER: embed a query and retrieve top-k product chunks
# ============================================================
def retrieve_context(query: str, top_k: int = 5) -> str:
    """Embed the query and find the most relevant product chunks."""
    # Get embedding from llama-server's embedding endpoint
    resp = httpx.post(
        f"{LLAMA_URL}/v1/embeddings",
        json={"model": "nomic-embed-text", "input": query},
        timeout=15
    )
    resp.raise_for_status()
    query_embedding = resp.json()["data"][0]["embedding"]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    chunks = results["documents"][0]   # list of top_k strings
    return "\n".join(f"- {chunk}" for chunk in chunks)


# ============================================================
# HELPER: call Qwen3.5 with conversation history
# ============================================================
def call_llm(session_id: str, user_message: str) -> str:
    """
    Maintains per-session conversation history for multi-turn chat.
    Retrieves RAG context for each turn and injects it into the user message.
    """
    # RAG: fetch relevant product chunks for this specific question
    context = retrieve_context(user_message)

    # Build the user message with context injected
    augmented_message = f"""Данные о товарах:
{context}

Вопрос пользователя: {user_message}"""

    # Get or create session history
    if session_id not in sessions:
        sessions[session_id] = []
    history = sessions[session_id]

    # Append user turn
    history.append({"role": "user", "content": augmented_message})

    # Trim history to cap KV cache memory (keep last N turns)
    if len(history) > MAX_HISTORY_TURNS * 2:
        history = history[-(MAX_HISTORY_TURNS * 2):]
        sessions[session_id] = history

    # Build full messages list: system + history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    response = llm.chat.completions.create(
        model="qwen3.5-9b",
        messages=messages,
        max_tokens=512,
        temperature=0.3,   # lower = more factual, less creative
    )

    assistant_message = response.choices[0].message.content

    # Save assistant turn to history
    history.append({"role": "assistant", "content": assistant_message})

    return assistant_message


# ============================================================
# HELPER: transcribe audio via whisper-server
# ============================================================
async def transcribe_audio(audio_bytes: bytes, filename: str) -> str:
    """POST audio to whisper-server, get back Russian text."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            f"{WHISPER_URL}/inference",
            files={"file": (filename, audio_bytes, "audio/webm")},
            data={
                "temperature": "0.0",
                "response_format": "json",
                "language": "ru",
            }
        )
        resp.raise_for_status()
        return resp.json()["text"].strip()


# ============================================================
# HELPER: synthesise speech via Qwen3-TTS
# ============================================================
async def synthesise_speech(text: str) -> str | None:
    """
    POST text to Qwen3-TTS server, get back a WAV file path.
    Returns local file path on success, None on failure (so text-only still works).
    """
    try:
        out_path = f"/tmp/tts_{uuid.uuid4().hex}.wav"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{TTS_URL}/synthesise",
                json={"text": text, "language": "ru", "output_path": out_path}
            )
            resp.raise_for_status()
        return out_path
    except Exception as e:
        print(f"TTS failed (non-fatal): {e}")
        return None


# ============================================================
# ENDPOINT: text input
# ============================================================
class TextRequest(BaseModel):
    message: str
    session_id: str = "default"   # frontend should generate a UUID per user session

@app.post("/chat/text")
async def chat_text(req: TextRequest):
    """
    Scenario A: user types a question.
    Returns JSON with text answer and optional audio URL.
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty message")

    # 1. RAG + LLM
    answer = call_llm(req.session_id, req.message)

    # 2. TTS (non-blocking — if it fails, we still return text)
    audio_path = await synthesise_speech(answer)
    audio_url  = f"/audio/{os.path.basename(audio_path)}" if audio_path else None

    return JSONResponse({
        "session_id": req.session_id,
        "question":   req.message,
        "answer":     answer,
        "audio_url":  audio_url,
    })


# ============================================================
# ENDPOINT: voice input
# ============================================================
@app.post("/chat/voice")
async def chat_voice(
    audio: UploadFile = File(...),
    session_id: str = "default"
):
    """
    Scenario B: user records audio (browser MediaRecorder → webm/wav).
    Pipeline: whisper STT → RAG + LLM → Qwen3-TTS → return text + audio.
    """
    audio_bytes = await audio.read()

    # 1. STT: audio → Russian text
    try:
        question = await transcribe_audio(audio_bytes, audio.filename or "input.webm")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT failed: {e}")

    if not question:
        raise HTTPException(status_code=400, detail="Could not transcribe audio")

    # 2. RAG + LLM
    answer = call_llm(session_id, question)

    # 3. TTS
    audio_path = await synthesise_speech(answer)
    audio_url  = f"/audio/{os.path.basename(audio_path)}" if audio_path else None

    return JSONResponse({
        "session_id":    session_id,
        "question":      question,    # what whisper heard
        "answer":        answer,
        "audio_url":     audio_url,
    })


# ============================================================
# ENDPOINT: serve TTS audio files
# ============================================================
@app.get("/audio/{filename}")
async def get_audio(filename: str):
    path = f"/tmp/{filename}"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav")


# ============================================================
# ENDPOINT: health check
# ============================================================
@app.get("/health")
async def health():
    return {"status": "ok", "sessions_active": len(sessions)}
