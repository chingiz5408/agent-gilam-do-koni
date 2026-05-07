from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from core.llm import chat_with_tools_stream, chat_stream, get_tools_schema
from core.memory import load_history, save_message, clear_history, history_len
from tools.registry import get_available_tools, execute_tool
from agent import system_message

app = FastAPI(title="Gilam Do'koni AI API", version="1.0.0")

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
        from db.vector_db import collection_info, index_products, index_faq, ensure_collection
        from qdrant_client import QdrantClient
        from core.config import QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, VECTOR_SIZE
        
        # Eski kolleksiyani o'chirish (noto'g'ri o'lcham bilan)
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        existing = [c.name for c in client.get_collections().collections]
        if QDRANT_COLLECTION in existing:
            info = client.get_collection(QDRANT_COLLECTION)
            if info.config.params.vectors.size != VECTOR_SIZE:
                logger.warning(f"Eski kolleksiya o'chirilmoqda (size={info.config.params.vectors.size})...")
                client.delete_collection(QDRANT_COLLECTION)
        
        ensure_collection()
        info = collection_info()
        logger.info(f"Qdrant holati: {info}")
        if info.get("vectors_count", 0) == 0:
            logger.info("Mahsulotlar indekslanmoqda...")
            count = index_products()
            logger.info(f"{count} ta mahsulot indekslandi")
            count = index_faq()
            logger.info(f"{count} ta FAQ indekslandi")
    except Exception as e:
        logger.error(f"Startup xatosi: {e}", exc_info=True)

@app.get("/")
async def root():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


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
    return {"status": "ok", "service": "Gilam Do'koni AI API"}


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


@app.post("/api/chat")
async def chat(request: ChatRequest):
    user_id = request.user_id
    user_message = {"role": "user", "content": request.message}

    history = [
        m for m in load_history(user_id)
        if m.get("role") in ("user", "assistant")
    ]
    request_messages = [system_message] + history + [user_message]

    async def generate():
        buf = []
        tool_calls = None

        for event, data, extra in chat_with_tools_stream(request_messages):
            if event == "token":
                buf.append(data)
                yield f"data: {json.dumps({'type': 'token', 'content': data}, ensure_ascii=False)}\n\n"
            elif event == "tool_calls":
                tool_calls = data
                yield f"data: {json.dumps({'type': 'tool_calls', 'tools': [{'name': t['name']} for t in tool_calls]}, ensure_ascii=False)}\n\n"

        if tool_calls:
            from tools.registry import execute_tool
            from anthropic import Anthropic
            from core.config import ANTHROPIC_API_KEY, MODEL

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
                    result = execute_tool(tc["name"], json.dumps(tc["input"]))
                    if isinstance(result, dict) and result.get("error"):
                        result_text = result.get("fallback", result.get("message", "Xatolik"))
                    else:
                        result_text = str(result)
                except Exception as e:
                    result_text = f"Tool xatosi: {str(e)}"
                    yield f"data: {json.dumps({'type': 'tool_error', 'name': tc['name'], 'error': str(e)}, ensure_ascii=False)}\n\n"

                yield f"data: {json.dumps({'type': 'tool_result', 'name': tc['name'], 'result': result_text}, ensure_ascii=False)}\n\n"
                tool_result_contents.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": result_text
                })

            tool_result_message = {"role": "user", "content": tool_result_contents}
            request_messages.append(first_assistant_dict)
            request_messages.append(tool_result_message)

            final_buf = []
            for token, is_first in chat_stream(request_messages):
                final_buf.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            final_content = "".join(final_buf)
            final_assistant = {"role": "assistant", "content": final_content}

            save_message(user_id, user_message)
            save_message(user_id, first_assistant_dict)
            save_message(user_id, tool_result_message)
            save_message(user_id, final_assistant)

            yield f"data: {json.dumps({'type': 'done', 'content': final_content}, ensure_ascii=False)}\n\n"
        else:
            content = "".join(buf)
            save_message(user_id, user_message)
            save_message(user_id, {"role": "assistant", "content": content})
            yield f"data: {json.dumps({'type': 'done', 'content': content}, ensure_ascii=False)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/history/{user_id}")
async def get_history(user_id: str):
    messages = [
        m for m in load_history(user_id)
        if m.get("role") in ("user", "assistant")
    ]
    return HistoryResponse(messages=messages, count=len(messages))


@app.delete("/api/history/{user_id}")
async def clear_user_history(user_id: str):
    clear_history(user_id)
    return {"status": "cleared", "user_id": user_id}


@app.get("/api/history/{user_id}/count")
async def get_history_count(user_id: str):
    return {"user_id": user_id, "count": history_len(user_id)}
