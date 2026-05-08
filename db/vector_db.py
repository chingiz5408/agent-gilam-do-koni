import json
import os
import logging
import hashlib
import re
from datetime import datetime, timezone
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, Range, MatchValue
from core.config import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, FAQ_COLLECTION,
    EMBEDDING_MODEL, EMBEDDING_MODEL_LIGHT,
    VECTOR_SIZE, LIGHT_VECTOR_SIZE,
)
from core.timing import QueryTimer

logger = logging.getLogger(__name__)

_qdrant = None
_heavy_model = None
_light_model = None

PRODUCTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "products.json")
FAQ_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "faq.json")

USER_MEMORY_COLLECTION = "user_memory"
BUSINESS_FAQ_COLLECTION = "business_faq"
USER_MEMORY_TTL_DAYS = 90

_FILLER = {"salom", "assalomu", "alaykum", "rahmat", "iltimos",
           "hello", "hi", "thanks", "please"}


def _normalize(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    cleaned = " ".join(w for w in words if w not in _FILLER)
    return cleaned


def _point_id(parts: list[str]) -> int:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).digest()[:8]
    return int.from_bytes(h, "big")


def _client() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _qdrant


def _get_heavy_model():
    global _heavy_model
    if _heavy_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = EMBEDDING_MODEL or "paraphrase-multilingual-mpnet-base-v2"
        logger.info(f"Heavy embedding modeli yuklanmoqda: {model_name}")
        _heavy_model = SentenceTransformer(model_name)
        logger.info("Heavy model yuklandi")
    return _heavy_model


def _get_light_model():
    global _light_model
    if _light_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = EMBEDDING_MODEL_LIGHT or "all-MiniLM-L6-v2"
        logger.info(f"Light embedding modeli yuklanmoqda: {model_name}")
        _light_model = SentenceTransformer(model_name)
        logger.info("Light model yuklandi")
    return _light_model


def _embed_heavy(text: str) -> list[float]:
    t = QueryTimer("embed")
    t.start()
    v = _get_heavy_model().encode(text).tolist()
    t.mark("heavy_done")
    t.log(f"len={len(text)}")
    return v


def _embed_light(text: str) -> list[float]:
    t = QueryTimer("embed")
    t.start()
    v = _get_light_model().encode(text).tolist()
    t.mark("light_done")
    t.log(f"len={len(text)}")
    return v


# ── Products collection (768d, heavy model) ────────────────────

def _product_text(product: dict) -> str:
    olchamlar = ", ".join(product["olchamlar"].keys())
    return (
        f"{product['nomi']}. "
        f"Material: {product['material']}. "
        f"Rang: {product['rang']}. "
        f"O'lchamlar: {olchamlar}."
    )


def ensure_collection() -> None:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    recreate = False
    if QDRANT_COLLECTION in existing:
        info = client.get_collection(QDRANT_COLLECTION)
        if info.config.params.vectors.size != VECTOR_SIZE:
            logger.warning(f"Eski kolleksiya o'chirilmoqda (size={info.config.params.vectors.size})...")
            client.delete_collection(QDRANT_COLLECTION)
            recreate = True
    if QDRANT_COLLECTION not in existing or recreate:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"'{QDRANT_COLLECTION}' yaratildi (size={VECTOR_SIZE}).")


def index_products() -> int:
    ensure_collection()
    with open(PRODUCTS_PATH, encoding="utf-8") as f:
        products = json.load(f)["products"]
    points = []
    for idx, product in enumerate(products):
        text = _product_text(product)
        vector = _embed_heavy(text)
        points.append(PointStruct(
            id=idx, vector=vector,
            payload={"id": product["id"], "nomi": product["nomi"],
                     "material": product["material"], "rang": product["rang"],
                     "olchamlar": product["olchamlar"], "text": text},
        ))
    _client().upsert(collection_name=QDRANT_COLLECTION, points=points)
    logger.info(f"{len(points)} ta mahsulot indekslandi")
    return len(points)


def semantic_search(query: str, limit: int = 3) -> list[dict]:
    try:
        ensure_collection()
        info = _client().get_collection(QDRANT_COLLECTION)
        if info.points_count == 0:
            index_products()
        vector = _embed_heavy(query)
        results = _client().query_points(
            collection_name=QDRANT_COLLECTION, query=vector,
            limit=limit, with_payload=True,
        )
        return [{"score": round(r.score, 3), **r.payload} for r in results.points]
    except Exception as e:
        logger.error(f"Semantik qidiruv xatosi: {e}", exc_info=True)
        raise


# ── FAQ collection (768d, backward compat) ────────────────────

def _ensure_faq_collection() -> None:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if FAQ_COLLECTION not in existing:
        client.create_collection(
            collection_name=FAQ_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def index_faq() -> int:
    _ensure_faq_collection()
    with open(FAQ_PATH, encoding="utf-8") as f:
        faqs = json.load(f)["faq"]
    points = []
    for idx, item in enumerate(faqs):
        text = f"{item['savol']} {item['javob']}"
        vector = _embed_heavy(text)
        points.append(PointStruct(
            id=idx, vector=vector,
            payload={"faq_id": item["id"], "kategoriya": item["kategoriya"],
                     "savol": item["savol"], "javob": item["javob"]},
        ))
    _client().upsert(collection_name=FAQ_COLLECTION, points=points)
    logger.info(f"{len(points)} ta FAQ indekslandi")
    return len(points)


def semantic_faq_search(query: str, limit: int = 3) -> list[dict]:
    _ensure_faq_collection()
    try:
        vector = _embed_heavy(query)
        results = _client().query_points(
            collection_name=FAQ_COLLECTION, query=vector,
            limit=limit, with_payload=True,
        )
        filtered = [r for r in results.points if r.score > 0.35]
        return [{"score": round(r.score, 3), **r.payload} for r in filtered]
    except Exception as e:
        logger.error(f"FAQ qidiruv xatosi: {e}", exc_info=True)
        return []


# ── Business FAQ collection (768d, heavy model, question-only embedding) ──

def ensure_business_faq_collection() -> None:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if BUSINESS_FAQ_COLLECTION not in existing:
        client.create_collection(
            collection_name=BUSINESS_FAQ_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"'{BUSINESS_FAQ_COLLECTION}' yaratildi.")


def index_business_faq() -> int:
    ensure_business_faq_collection()
    with open(FAQ_PATH, encoding="utf-8") as f:
        faqs = json.load(f)["faq"]
    points = []
    for idx, item in enumerate(faqs):
        vector = _embed_heavy(item["savol"])
        keywords = list(set(re.findall(r"\w+", item["savol"].lower())))
        points.append(PointStruct(
            id=idx, vector=vector,
            payload={
                "faq_id": item["id"], "kategoriya": item["kategoriya"],
                "question": item["savol"], "answer": item["javob"],
                "keywords": keywords[:20], "priority": 5,
            },
        ))
    _client().upsert(collection_name=BUSINESS_FAQ_COLLECTION, points=points)
    logger.info(f"{len(points)} ta business FAQ indekslandi")
    return len(points)


def search_business_faq(query: str, limit: int = 3) -> list[dict]:
    timer = QueryTimer("search_biz_faq")
    timer.start()
    ensure_business_faq_collection()
    timer.mark("ensure_col")
    try:
        vector = _embed_heavy(query)
        timer.mark("embed")
        results = _client().query_points(
            collection_name=BUSINESS_FAQ_COLLECTION, query=vector,
            limit=limit, with_payload=True,
        )
        timer.mark("qdrant_query")
        timer.log(f"q={query[:30]} hits={len(results.points)}")
        return [{"score": round(r.score, 3), "question": r.payload.get("question"),
                 "answer": r.payload.get("answer"), "category": r.payload.get("kategoriya")}
                for r in results.points if r.score > 0.35]
    except Exception as e:
        logger.error(f"Business FAQ qidiruv xatosi: {e}", exc_info=True)
        return []


# ── User Memory collection (384d, light model, dedup by point ID) ──

def ensure_user_memory_collection() -> None:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if USER_MEMORY_COLLECTION not in existing:
        client.create_collection(
            collection_name=USER_MEMORY_COLLECTION,
            vectors_config=VectorParams(size=LIGHT_VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"'{USER_MEMORY_COLLECTION}' yaratildi (size={LIGHT_VECTOR_SIZE}).")


def index_user_utterance(user_id: str, session_id: str, text: str,
                         intent: str = "general", msg_seq: int = 0) -> None:
    normalized = _normalize(text)
    if len(normalized) <= 3:
        return
    timer = QueryTimer("index_user_utter")
    timer.start()
    try:
        ensure_user_memory_collection()
        timer.mark("ensure_col")
        pid = _point_id([user_id, normalized])
        vector = _embed_light(normalized)
        timer.mark("embed")
        now = datetime.now(timezone.utc).timestamp()

        point = PointStruct(
            id=pid, vector=vector,
            payload={
                "user_id": user_id,
                "session_id": session_id,
                "text": text[:1000],
                "intent": intent,
                "timestamp": now,
                "msg_seq": msg_seq,
            },
        )
        _client().upsert(collection_name=USER_MEMORY_COLLECTION, points=[point])
        timer.mark("qdrant_upsert")
        timer.log(f"intent={intent} text={text[:30]}")
    except Exception as e:
        logger.error(f"User xotiraga saqlash xatosi: {e}", exc_info=True)


def search_user_memory(query: str, user_id: str = "", limit: int = 5) -> list[dict]:
    timer = QueryTimer("search_user_mem")
    timer.start()
    try:
        ensure_user_memory_collection()
        timer.mark("ensure_col")
        normalized = _normalize(query)
        timer.mark("normalize")
        vector = _embed_light(normalized)
        timer.mark("embed")
        qfilter = None
        if user_id:
            qfilter = Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )
        results = _client().query_points(
            collection_name=USER_MEMORY_COLLECTION,
            query=vector, query_filter=qfilter,
            limit=limit, with_payload=True,
        )
        timer.mark("qdrant_query")
        timer.log(f"q={query[:30]} hits={len(results.points)}")
        return [{
            "score": round(r.score, 3),
            "text": r.payload.get("text"),
            "intent": r.payload.get("intent"),
            "session_id": r.payload.get("session_id"),
            "timestamp": r.payload.get("timestamp"),
        } for r in results.points]
    except Exception as e:
        logger.error(f"User xotira qidiruv xatosi: {e}", exc_info=True)
        return []


def cleanup_user_memory(days: int = USER_MEMORY_TTL_DAYS) -> None:
    try:
        ensure_user_memory_collection()
        cutoff = datetime.now(timezone.utc).timestamp() - (days * 86400)
        _client().delete(
            collection_name=USER_MEMORY_COLLECTION,
            points_selector=Filter(
                must=[FieldCondition(key="timestamp", range=Range(lt=cutoff))]
            ),
        )
        logger.info(f"User xotira tozalandi: {days} kundan kotta")
    except Exception as e:
        logger.error(f"User xotira tozalash xatosi: {e}", exc_info=True)


# ── Info ─────────────────────────────────────────────────────

def collection_info() -> dict:
    info = _client().get_collection(QDRANT_COLLECTION)
    count = getattr(info, "points_count", None) or getattr(info, "vectors_count", None)
    return {"vectors_count": count, "status": str(info.status)}
