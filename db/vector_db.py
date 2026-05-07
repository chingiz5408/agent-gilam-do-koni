import json
import os
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from core.config import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION, FAQ_COLLECTION,
    EMBEDDING_MODEL
)

logger = logging.getLogger(__name__)

_qdrant = None
_model = None
PRODUCTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "products.json")
FAQ_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "faq.json")
VECTOR_SIZE = 768  # paraphrase-multilingual-mpnet-base-v2


def _client() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _qdrant


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # .env dagi noto'g'ri qiymatlarni oldini olish
        model_name = "paraphrase-multilingual-mpnet-base-v2"
        logger.info(f"Embedding modeli yuklanmoqda: {model_name}")
        try:
            _model = SentenceTransformer(model_name)
            logger.info("Model yuklandi")
        except Exception as e:
            logger.error(f"Model yuklashda xato: {e}", exc_info=True)
            raise
    return _model


def _embed(text: str) -> list[float]:
    model = _get_model()
    return model.encode(text).tolist()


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
        # Mavjud kolleksiyani tekshir
        info = client.get_collection(QDRANT_COLLECTION)
        if info.config.params.vectors.size != VECTOR_SIZE:
            logger.warning(f"Kolleksiya o'lchami noto'g'ri ({info.config.params.vectors.size}), qayta yaratilmoqda...")
            client.delete_collection(QDRANT_COLLECTION)
            recreate = True
    
    if QDRANT_COLLECTION not in existing or recreate:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"'{QDRANT_COLLECTION}' collection yaratildi (size={VECTOR_SIZE}).")


def index_products() -> int:
    ensure_collection()
    with open(PRODUCTS_PATH, encoding="utf-8") as f:
        products = json.load(f)["products"]

    points = []
    for idx, product in enumerate(products):
        text = _product_text(product)
        vector = _embed(text)
        points.append(
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "id": product["id"],
                    "nomi": product["nomi"],
                    "material": product["material"],
                    "rang": product["rang"],
                    "olchamlar": product["olchamlar"],
                    "text": text,
                },
            )
        )

    _client().upsert(collection_name=QDRANT_COLLECTION, points=points)
    logger.info(f"{len(points)} ta mahsulot indekslandi")
    return len(points)


def semantic_search(query: str, limit: int = 3) -> list[dict]:
    try:
        ensure_collection()
        # Kolleksiya bo'sh bo'lsa, mahsulotlarni indeksla
        info = _client().get_collection(QDRANT_COLLECTION)
        if info.points_count == 0:
            logger.warning("Kolleksiya bo'sh, mahsulotlar indekslanmoqda...")
            index_products()

        vector = _embed(query)
        # Yangi Qdrant client versiyasi uchun query_points ishlatamiz
        results = _client().query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        logger.info(f"Semantik qidiruv: '{query}', natijalar: {len(results.points)}")
        return [{"score": round(r.score, 3), **r.payload} for r in results.points]
    except Exception as e:
        logger.error(f"Semantik qidiruv xatosi: {e}", exc_info=True)
        raise


def _ensure_faq_collection() -> None:
    client = _client()
    existing = {c.name for c in client.get_collections().collections}
    if FAQ_COLLECTION not in existing:
        client.create_collection(
            collection_name=FAQ_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"'{FAQ_COLLECTION}' collection yaratildi.")


def index_faq() -> int:
    _ensure_faq_collection()
    with open(FAQ_PATH, encoding="utf-8") as f:
        faqs = json.load(f)["faq"]

    points = []
    for idx, item in enumerate(faqs):
        text = f"{item['savol']} {item['javob']}"
        vector = _embed(text)
        points.append(
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "faq_id": item["id"],
                    "kategoriya": item["kategoriya"],
                    "savol": item["savol"],
                    "javob": item["javob"],
                },
            )
        )

    _client().upsert(collection_name=FAQ_COLLECTION, points=points)
    logger.info(f"{len(points)} ta FAQ indekslandi")
    return len(points)


def semantic_faq_search(query: str, limit: int = 3) -> list[dict]:
    _ensure_faq_collection()
    try:
        vector = _embed(query)
        results = _client().query_points(
            collection_name=FAQ_COLLECTION,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        filtered = [r for r in results.points if r.score > 0.35]
        logger.info(f"FAQ qidiruv: '{query}', natijalar: {len(filtered)}")
        return [
            {"score": round(r.score, 3), **r.payload}
            for r in filtered
        ]
    except Exception as e:
        logger.error(f"FAQ qidiruv xatosi: {e}", exc_info=True)
        return []


def collection_info() -> dict:
    info = _client().get_collection(QDRANT_COLLECTION)
    count = getattr(info, "points_count", None) or getattr(info, "vectors_count", None)
    return {"vectors_count": count, "status": str(info.status)}
