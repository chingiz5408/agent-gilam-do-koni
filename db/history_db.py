import json
import uuid
import logging
import asyncio
from datetime import datetime
from typing import Optional
import psycopg2
from psycopg2 import pool
from core.config import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD

logger = logging.getLogger(__name__)

_connection_pool = None


def _get_pool():
    global _connection_pool
    if _connection_pool is None:
        _connection_pool = pool.ThreadedConnectionPool(
            minconn=2, maxconn=10,
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD
        )
    return _connection_pool


def _get_conn():
    return _get_pool().getconn()


def _put_conn(conn):
    try:
        _get_pool().putconn(conn)
    except Exception:
        conn.close()


def _save_message_sync(session_id: str, user_id: str, role: str, content: str):
    conn = None
    try:
        conn = _get_conn()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO suhbatlar (session_id, user_id, role, content) VALUES (%s, %s, %s, %s)",
                    (session_id, user_id, role, content[:10000])
                )
    except Exception as e:
        logger.error(f"PostgreSQL saqlash xatosi (session={session_id}): {e}", exc_info=True)
    finally:
        if conn:
            _put_conn(conn)


async def save_message(session_id: str, user_id: str, role: str, content: str):
    await asyncio.to_thread(_save_message_sync, session_id, user_id, role, content)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "tool_result":
                    texts.append(f"[Tool: {part.get('content', '')}]")
        return " ".join(texts)
    return str(content)


async def save_user_message(session_id: str, user_id: str, content: str):
    await save_message(session_id, user_id, "user", _content_text(content))


async def save_assistant_message(session_id: str, user_id: str, content):
    await save_message(session_id, user_id, "assistant", _content_text(content))


def _save_pair_sync(session_id: str, user_id: str, user_text: str, assistant_text: str):
    conn = None
    try:
        conn = _get_conn()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO suhbatlar (session_id, user_id, role, content) VALUES (%s, %s, %s, %s)",
                    (session_id, user_id, "user", user_text[:10000])
                )
                cur.execute(
                    "INSERT INTO suhbatlar (session_id, user_id, role, content) VALUES (%s, %s, %s, %s)",
                    (session_id, user_id, "assistant", assistant_text[:10000])
                )
    except Exception as e:
        logger.error(f"PostgreSQL juftlikni saqlash xatosi (session={session_id}): {e}", exc_info=True)
    finally:
        if conn:
            _put_conn(conn)


async def save_conversation_pair(session_id: str, user_id: str, user_text: str, assistant_text: str):
    await asyncio.to_thread(_save_pair_sync, session_id, user_id, user_text, assistant_text)


def get_session_messages(session_id: str, limit: int = 200):
    conn = None
    try:
        conn = _get_conn()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT role, content, created_at FROM suhbatlar WHERE session_id = %s ORDER BY id ASC LIMIT %s",
                    (session_id, limit)
                )
                rows = cur.fetchall()
        return [{"role": r[0], "content": r[1], "created_at": r[2].isoformat()} for r in rows]
    except Exception as e:
        logger.error(f"Xabarlarni yuklash xatosi: {e}")
        return []
    finally:
        if conn:
            _put_conn(conn)


def get_user_sessions(user_id: str, limit: int = 20):
    conn = None
    try:
        conn = _get_conn()
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT session_id, MIN(created_at) as started,
                              COUNT(*) as msg_count,
                              MAX(created_at) as last_message
                       FROM suhbatlar WHERE user_id = %s
                       GROUP BY session_id ORDER BY last_message DESC LIMIT %s""",
                    (user_id, limit)
                )
                rows = cur.fetchall()
        return [{"session_id": r[0], "started": r[1].isoformat(), "msg_count": r[2], "last_message": r[3].isoformat()} for r in rows]
    except Exception as e:
        logger.error(f"Sessiyalarni yuklash xatosi: {e}")
        return []
    finally:
        if conn:
            _put_conn(conn)
