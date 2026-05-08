from fastapi import FastAPI, HTTPException, UploadFile, File, Form, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import base64
import logging
import os
import httpx
import tempfile
import re
import asyncio
import time
import soundfile as sf
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from core.llm import chat_with_tools_stream_async, chat_stream_async, get_tools_schema
from core.memory import load_history_async, save_message_async, clear_history, history_len_async, get_or_create_session_async
from core.timing import QueryTimer
from tools.registry import get_available_tools, execute_tool
from core.config import ANTHROPIC_API_KEY, STT_URL, STT_API_KEY
from agent import system_message
from db import history_db
from core.orchestrator import MemoryOrchestrator

app = FastAPI(title="Gilam Do'koni AI API", version="1.0.0")


class RateLimiter:
    def __init__(self, max_requests: int = 20, window: int = 60):
        self.max_requests = max_requests
        self.window = window
        self._clients: Dict[str, list] = {}

    def _cleanup(self, client_id: str):
        now = time.time()
        cutoff = now - self.window
        self._clients[client_id] = [t for t in self._clients.get(client_id, []) if t > cutoff]

    def is_allowed(self, client_id: str) -> bool:
        self._cleanup(client_id)
        timestamps = self._clients.setdefault(client_id, [])
        if len(timestamps) >= self.max_requests:
            return False
        timestamps.append(time.time())
        return True


_rate_limiter = RateLimiter()


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.is_allowed(client_ip):
        return JSONResponse(status_code=429, content={"error": "Too many requests. Iltimos, biroz kuting."})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.on_event("startup")
async def startup_event():
    """Server ishga tushganda Qdrantni tekshir/indeksla."""
    logger.info("Server ishga tushmoqda...")
    try:
        from db.vector_db import (
            collection_info, index_products, index_faq, ensure_collection,
            ensure_user_memory_collection, cleanup_user_memory,
            ensure_business_faq_collection, index_business_faq,
        )
        from qdrant_client import QdrantClient
        from core.config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, FAQ_COLLECTION, VECTOR_SIZE
        
        # Eski kolleksiyalarni o'chirish (noto'g'ri o'lcham bilan)
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        existing = [c.name for c in client.get_collections().collections]
        for col_name, expected_size in [(QDRANT_COLLECTION, VECTOR_SIZE), (FAQ_COLLECTION, VECTOR_SIZE)]:
            if col_name in existing:
                info = client.get_collection(col_name)
                if info.config.params.vectors.size != expected_size:
                    logger.warning(f"Eski kolleksiya o'chirilmoqda: {col_name} (size={info.config.params.vectors.size})...")
                    client.delete_collection(col_name)
        
        ensure_collection()
        ensure_user_memory_collection()
        ensure_business_faq_collection()
        cleanup_user_memory()

        info = collection_info()
        logger.info(f"Qdrant holati: {info}")
        if info.get("vectors_count", 0) == 0:
            logger.info("Mahsulotlar indekslanmoqda...")
            count = index_products()
            logger.info(f"{count} ta mahsulot indekslandi")
            count = index_faq()
            logger.info(f"{count} ta FAQ indekslandi")
            count = index_business_faq()
            logger.info(f"{count} ta business FAQ indekslandi")
    except Exception as e:
        logger.error(f"Startup xatosi: {e}", exc_info=True)


class ChatRequest(BaseModel):
    message: str
    user_id: str = "guest"


class ClearRequest(BaseModel):
    user_id: str = "guest"


class HistoryResponse(BaseModel):
    messages: List[Dict[str, Any]]
    count: int


@app.get("/")
async def root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "error", "message": "frontend/index.html fayli topilmadi"}


@app.get("/voice")
async def voice_page():
    voice_path = os.path.join(FRONTEND_DIR, "voice.html")
    if os.path.exists(voice_path):
        return FileResponse(voice_path)
    raise HTTPException(status_code=404, detail="voice.html topilmadi")


@app.get("/health")
async def health():
    status = {"status": "healthy", "services": {}}
    try:
        from core.memory import _r
        _r().ping()
        status["services"]["redis"] = "connected"
    except Exception as e:
        status["status"] = "degraded"
        status["services"]["redis"] = f"error: {str(e)}"
        logger.error(f"Redis health check failed: {e}")

    try:
        from db.vector_db import collection_info
        info = collection_info()
        status["services"]["qdrant"] = info
    except Exception as e:
        status["status"] = "degraded"
        status["services"]["qdrant"] = f"error: {str(e)}"
        logger.error(f"Qdrant health check failed: {e}")

    try:
        from core.config import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD
        import psycopg2
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD
        )
        conn.close()
        status["services"]["postgres"] = "connected"
    except Exception as e:
        status["status"] = "degraded"
        status["services"]["postgres"] = f"error: {str(e)}"
        logger.error(f"Postgres health check failed: {e}")

    return status


@app.get("/api/tools")
async def get_tools():
    return {"tools": get_available_tools()}


def generate_tts_audio(text: str) -> np.ndarray:
    """Matndan ovoz generatsiya qilish uchun dummy funksiya."""
    sample_rate = 16000
    duration = 0.5
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    return audio.astype(np.float32)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket ulanishi o'rnatildi")
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message.get("type") == "audio":
                audio_b64 = message.get("data")
                content_type = message.get("mime_type", "audio/webm")
                user_id = message.get("user_id", "voice_user")

                if content_type == "video/webm":
                    logger.warning("MIME turi 'video/webm' kelib tushdi, 'audio/webm' ga o'zgartirildi")
                    content_type = "audio/webm"

                suffix = ".webm"
                if "wav" in content_type:
                    suffix = ".wav"
                elif "ogg" in content_type:
                    suffix = ".ogg"
                elif "mp4" in content_type:
                    suffix = ".mp4"
                elif "3gpp" in content_type or "amr" in content_type:
                    suffix = ".3gp"
                elif "flac" in content_type:
                    suffix = ".flac"

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    audio_bytes = base64.b64decode(audio_b64)
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name

                try:
                    await websocket.send_json({"type": "status", "message": "Ovoz matnga o'girilmoqda..."})

                    # 2. STT: ffmpeg konvertatsiya (async subprocess)
                    wav_path = tmp_path + ".wav"
                    proc = await asyncio.create_subprocess_exec(
                        "ffmpeg", "-y", "-i", tmp_path, "-vn", "-acodec", "pcm_s16le",
                        "-ar", "16000", "-ac", "1", wav_path,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
                    )
                    _, stderr = await proc.communicate()

                    if proc.returncode == 0:
                        stt_path = wav_path
                        stt_type = "audio/wav"
                        fname = "recording.wav"
                        logger.info("Audio WAV ga konvertatsiya qilindi")
                    else:
                        stt_path = tmp_path
                        stt_type = "application/octet-stream"
                        fname = "recording.webm"
                        logger.warning(f"ffmpeg xatosi: {stderr.decode()}, fayl octet-stream sifatida yuborilmoqda")

                    # 2b. STT API chaqiruv (async httpx)
                    async with httpx.AsyncClient() as hclient:
                        with open(stt_path, "rb") as af:
                            files = {"audio": (fname, af, stt_type)}
                            headers = {"x-api-key": STT_API_KEY}
                            stt_resp = await hclient.post(STT_URL, headers=headers, files=files, timeout=30)

                    if stt_resp.status_code != 200:
                        err = stt_resp.text
                        logger.error(f"STT API xatosi: {stt_resp.status_code} - {err}")
                        await websocket.send_json({"type": "error", "message": f"STT xatosi: {err}"})
                        continue

                    transcribed_text = stt_resp.json().get("text", "")
                    if not transcribed_text:
                        await websocket.send_json({"type": "error", "message": "Gapni tushunib bo'lmadi"})
                        continue

                    await websocket.send_json({"type": "transcribed", "text": transcribed_text})

                    # 3. Agent (async LLM + async Redis)
                    ws_session_id = await get_or_create_session_async(user_id)
                    orch = MemoryOrchestrator()
                    try:
                        orch_result = await orch.process(system_message, user_id, transcribed_text)
                        prompt = list(orch_result.prompt_messages)
                        orch_ok = True
                    except Exception as e:
                        logger.error(f"WS Orchestrator xatosi: {e}", exc_info=True)
                        orch_ok = False
                        hist = await load_history_async(user_id)
                        prompt = [system_message] + hist + [{"role": "user", "content": transcribed_text}]

                    buf = []
                    tool_calls = None

                    async for event, data, extra in chat_with_tools_stream_async(prompt):
                        if event == "token":
                            buf.append(data)
                            await websocket.send_json({"type": "token", "content": data})
                        elif event == "tool_calls":
                            tool_calls = data

                    if tool_calls:
                        assistant_content = []
                        if buf:
                            assistant_content.append({"type": "text", "text": "".join(buf)})

                        tool_result_contents = []
                        for tc in tool_calls:
                            await websocket.send_json({"type": "status", "message": f"Tool ishlatilmoqda: {tc['name']}"})
                            assistant_content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]})

                            result_tool = await asyncio.to_thread(execute_tool, tc["name"], json.dumps(tc["input"]))
                            result_text = str(result_tool.get("fallback", result_tool.get("message", "Xato"))) if isinstance(result_tool, dict) else str(result_tool)
                            tool_result_contents.append({"type": "tool_result", "tool_use_id": tc["id"], "content": result_text})

                        prompt.append({"role": "assistant", "content": assistant_content})
                        prompt.append({"role": "user", "content": tool_result_contents})

                        final_buf = []
                        async for token, is_first in chat_stream_async(prompt):
                            final_buf.append(token)
                            await websocket.send_json({"type": "token", "content": token})

                        final_content = "".join(final_buf)

                        await asyncio.gather(
                            save_message_async(user_id, {"role": "user", "content": transcribed_text}),
                            save_message_async(user_id, {"role": "assistant", "content": assistant_content}),
                            save_message_async(user_id, {"role": "user", "content": tool_result_contents}),
                            save_message_async(user_id, {"role": "assistant", "content": final_content}),
                        )
                        sid = orch_result.session_id if orch_ok else ws_session_id
                        asyncio.create_task(asyncio.to_thread(history_db._save_pair_sync, sid, user_id, transcribed_text, final_content))
                    else:
                        content = "".join(buf)

                        await save_message_async(user_id, {"role": "user", "content": transcribed_text})
                        await save_message_async(user_id, {"role": "assistant", "content": content})
                        sid = orch_result.session_id if orch_ok else ws_session_id
                        asyncio.create_task(asyncio.to_thread(history_db._save_pair_sync, sid, user_id, transcribed_text, content))

                    await websocket.send_json({"type": "done"})

                except Exception as e:
                    logger.error(f"WS Process Error: {e}")
                    await websocket.send_json({"type": "error", "message": str(e)})
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

    except WebSocketDisconnect:
        logger.info("WebSocket ulanishi uzildi")
    except Exception as e:
        logger.error(f"WebSocket Error: {e}")




@app.post("/api/voice-chat")
async def voice_chat(file: UploadFile = File(...), user_id: str = Form("guest")):
    """Audioni qabul qilib, transkripsiya qiladi va Agent javobini oqim (stream) qiladi."""
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        content_type = file.content_type
        if "video/webm" in content_type:
            content_type = "audio/webm"

        async with httpx.AsyncClient() as hclient:
            with open(tmp_path, "rb") as af:
                files = {"audio": (file.filename, af, content_type)}
                headers = {"x-api-key": STT_API_KEY}
                stt_resp = await hclient.post(STT_URL, headers=headers, files=files, timeout=30)

        if stt_resp.status_code != 200:
            logger.error(f"STT xatosi: {stt_resp.text}")
            raise HTTPException(status_code=500, detail="Ovozni matnga o'girib bo'lmadi")

        transcribed_text = stt_resp.json().get("text", "")

        if not transcribed_text:
            return StreamingResponse(
                iter([f"data: {json.dumps({'type': 'token', 'content': 'Kechirasiz, gapirganingizni tushuna olmadim.'}, ensure_ascii=False)}\n\n"]),
                media_type="text/event-stream"
            )

        return await chat(ChatRequest(message=transcribed_text, user_id=user_id))

    except Exception as e:
        logger.error(f"Voice chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/chat")
async def chat(request: ChatRequest):
    user_id = request.user_id
    user_text = request.message
    timer = QueryTimer("api_chat")
    timer.start()

    orch = MemoryOrchestrator()
    result = None
    try:
        result = await orch.process(system_message, user_id, user_text)
        timer.mark("orch_process")
        prompt = list(result.prompt_messages)
    except Exception as e:
        logger.error(f"Orchestrator process xatosi: {e}", exc_info=True)
        hist = await load_history_async(user_id)
        prompt = [system_message] + hist + [{"role": "user", "content": user_text}]

    async def generate():
        buf = []
        tool_calls = None
        first_token_marked = False

        async for event, data, extra in chat_with_tools_stream_async(prompt):
            if event == "token":
                if not first_token_marked:
                    timer.mark("first_token")
                    first_token_marked = True
                buf.append(data)
                yield f"data: {json.dumps({'type': 'token', 'content': data}, ensure_ascii=False)}\n\n"
            elif event == "tool_calls":
                tool_calls = data
                timer.mark("tool_calls")
                yield f"data: {json.dumps({'type': 'tool_calls', 'tools': [{'name': t['name']} for t in tool_calls]}, ensure_ascii=False)}\n\n"

        if tool_calls:
            from tools.registry import execute_tool

            assistant_content = []
            if buf:
                assistant_content.append({"type": "text", "text": "".join(buf)})
            for tc in tool_calls:
                assistant_content.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["input"]
                })
            first_assistant_dict = {"role": "assistant", "content": assistant_content}

            tool_result_contents = []
            for tc in tool_calls:
                yield f"data: {json.dumps({'type': 'tool_start', 'name': tc['name']}, ensure_ascii=False)}\n\n"
                try:
                    result_tool = await asyncio.to_thread(execute_tool, tc["name"], json.dumps(tc["input"]))
                    if isinstance(result_tool, dict) and result_tool.get("error"):
                        result_text = result_tool.get("fallback", result_tool.get("message", "Xatolik"))
                    else:
                        result_text = str(result_tool)
                except Exception as e:
                    result_text = f"Tool xatosi: {str(e)}"
                    yield f"data: {json.dumps({'type': 'tool_error', 'name': tc['name'], 'error': str(e)}, ensure_ascii=False)}\n\n"

                yield f"data: {json.dumps({'type': 'tool_result', 'name': tc['name'], 'result': result_text}, ensure_ascii=False)}\n\n"
                tool_result_contents.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": result_text
                })

            timer.mark("tool_exec")

            tool_result_message = {"role": "user", "content": tool_result_contents}
            prompt.append(first_assistant_dict)
            prompt.append(tool_result_message)

            final_buf = []
            async for token, is_first in chat_stream_async(prompt):
                if not final_buf:
                    timer.mark("llm2_first_token")
                final_buf.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            final_content = "".join(final_buf)
            timer.mark("llm2_done")

            await asyncio.gather(
                save_message_async(user_id, {"role": "user", "content": user_text}),
                save_message_async(user_id, first_assistant_dict),
                save_message_async(user_id, tool_result_message),
                save_message_async(user_id, {"role": "assistant", "content": final_content}),
            )
            sid = result.session_id if result is not None else await get_or_create_session_async(user_id)
            asyncio.create_task(asyncio.to_thread(history_db._save_pair_sync, sid, user_id, user_text, final_content))

            timer.mark("mem_save_done")
            timer.log(f"tools={[t['name'] for t in tool_calls]} user={user_id}")
            yield f"data: {json.dumps({'type': 'done', 'content': final_content}, ensure_ascii=False)}\n\n"

        else:
            content = "".join(buf)
            timer.mark("llm1_done")

            await save_message_async(user_id, {"role": "user", "content": user_text})
            await save_message_async(user_id, {"role": "assistant", "content": content})
            sid = result.session_id if result is not None else await get_or_create_session_async(user_id)
            asyncio.create_task(asyncio.to_thread(history_db._save_pair_sync, sid, user_id, user_text, content))

            timer.mark("mem_save_done")
            timer.log(f"user={user_id}")
            yield f"data: {json.dumps({'type': 'done', 'content': content}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/api/history/{user_id}")
async def get_history(user_id: str):
    raw = await load_history_async(user_id)
    messages = [m for m in raw if m.get("role") in ("user", "assistant")]
    return HistoryResponse(messages=messages, count=len(messages))


@app.delete("/api/history/{user_id}")
async def clear_user_history(user_id: str):
    clear_history(user_id)
    return {"status": "cleared", "user_id": user_id}


@app.get("/api/history/{user_id}/count")
async def get_history_count(user_id: str):
    return {"user_id": user_id, "count": await history_len_async(user_id)}


@app.get("/api/sessions/{user_id}")
async def list_sessions(user_id: str):
    sessions = history_db.get_user_sessions(user_id)
    return {"user_id": user_id, "sessions": sessions}


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    messages = history_db.get_session_messages(session_id)
    return {"session_id": session_id, "messages": messages, "count": len(messages)}


class MemorySearchRequest(BaseModel):
    query: str
    user_id: str = ""
    limit: int = 5


@app.post("/api/memory/search")
async def search_memory_json(request: MemorySearchRequest):
    from db.vector_db import search_user_memory
    results = search_user_memory(request.query, request.user_id, request.limit)
    return {"query": request.query, "results": results, "count": len(results)}
