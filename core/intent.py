import re

_FILLER = {"salom", "assalomu", "alaykum", "rahmat", "iltimos", "hello", "hi", "thanks", "please"}

_GREETING = re.compile(r"^\s*(salom|assalomu|alom|hello|hi|hey)\s*", re.IGNORECASE)
_FAREWELL = re.compile(r"(xayr|hayr|ko'rishguncha|sog' bo'l|sog' boling|exit|bye)", re.IGNORECASE)
_AFFIRMATIVE = re.compile(r"^\s*(ha|ha'|bor|to'g'ri|togri|ok|okay|yes|albatta)\s*$", re.IGNORECASE)
_NEGATIVE = re.compile(r"^\s*(yo'q|yoq|yuq|no|not|none|hechqisi|yoq')\s*$", re.IGNORECASE)
_GRATITUDE = re.compile(r"^\s*(rahmat|tashakkur|tashakur|rah|thanks)\s*$", re.IGNORECASE)
_AGREEMENT = re.compile(
    r"^\s*(yaxshi|mayli|kelishdik|bo'pti|bopti|bomag'ur|"
    r"tushunarli|hozircha|yetar|yetadi|bas)"
    r"\s*$", re.IGNORECASE
)

_PRODUCT = re.compile(
    r"(gilam|narx|chegirma|yetkaz|kafolat|olcham|o'lcham|material|rang|"
    r"buyurtma|to'lov|katalog|model|savat|skidka|carpet|price|delivery|product)",
    re.IGNORECASE
)
_ORDER = re.compile(
    r"(buyurtma\s*ber|olmoqchi|sotib\s*ol|zakaz)",
    re.IGNORECASE
)
_COMPLAINT = re.compile(
    r"(shikoyat|nosoz|buzuq|yaroqsiz|kechikdi|sindir|yirtil|"
    r"ayb|muammo|noroz|complaint|damage|broken|delay)",
    re.IGNORECASE
)
_RECALL = re.compile(
    r"(esimda|oldin|avval|kecha|boshida|o'tgan|keyingi\s*gal|"
    r"remember|earlier|before|last\s*time|avvalgi)",
    re.IGNORECASE
)
_QUESTION = re.compile(r"(qanday|qancha|necha|nima|kim|qayer|nega)", re.IGNORECASE)

_BUSINESS_KEYWORDS = {
    "gilam", "narx", "chegirma", "yetkazish", "kafolat",
    "olcham", "o'lcham", "material", "rang", "buyurtma",
    "to'lov", "katalog", "model", "skidka", "savat",
    "carpet", "price", "delivery", "product", "order",
}


def classify(text: str) -> str:
    text = text.strip()
    if not text:
        return "general"

    if _GREETING.match(text):
        return "greeting"
    if _FAREWELL.search(text):
        return "farewell"
    if _AFFIRMATIVE.match(text):
        return "affirmative"
    if _NEGATIVE.match(text):
        return "negative"
    if _GRATITUDE.match(text):
        return "gratitude"
    if _AGREEMENT.match(text):
        return "agreement"
    if _COMPLAINT.search(text):
        return "complaint"
    if _ORDER.search(text):
        return "order"
    if _RECALL.search(text):
        return "memory_recall"
    if _PRODUCT.search(text):
        return "product_query"

    words = set(re.findall(r"\w+", text.lower()))
    if len(words) < 3:
        return "ambiguous"

    return "general"


def has_business_keywords(text: str) -> bool:
    words = set(re.findall(r"\w+", text.lower()))
    return bool(words & _BUSINESS_KEYWORDS)


def count_business_keywords(text: str) -> int:
    words = set(re.findall(r"\w+", text.lower()))
    return len(words & _BUSINESS_KEYWORDS)


def has_question(text: str) -> bool:
    return bool(_QUESTION.search(text))


def has_recall_keywords(text: str) -> bool:
    return bool(_RECALL.search(text))


def is_short_utterance(text: str) -> bool:
    cleaned = text.strip().lower()
    if len(cleaned) <= 5:
        return True
    words = set(cleaned.split())
    if words & _FILLER:
        return True
    return False


def is_skip_intent(intent: str) -> bool:
    return intent in ("greeting", "farewell", "affirmative", "negative",
                      "gratitude", "agreement")


def remove_filler(text: str) -> str:
    words = re.findall(r"\w+|[^\w\s]", text)
    return " ".join(w for w in words if w.lower() not in _FILLER)
