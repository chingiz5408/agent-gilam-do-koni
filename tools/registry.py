import json
import os
import psycopg2
import logging
from core.config import POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_PRODUCTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "products.json")
_COMPANY_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "company.json")
_FAQ_PATH      = os.path.join(os.path.dirname(__file__), "..", "data", "faq.json")


def _load_products():
    with open(_PRODUCTS_PATH, encoding="utf-8") as f:
        return json.load(f)["products"]


def product_catalog(filter_text=""):
    """Mahsulotlar katalogini qaytaradi."""
    products = _load_products()
    filter_text = filter_text.lower().strip()

    if filter_text:
        products = [
            p for p in products
            if filter_text in p["nomi"].lower()
            or filter_text in p["material"].lower()
            or filter_text in p["rang"].lower()
            or filter_text in p["id"].lower()
        ]

    if not products:
        return "Bunday mahsulot topilmadi."

    lines = []
    for p in products:
        olchamlar = ", ".join(
            f"{o}: {d['narx']:,} so'm" for o, d in p["olchamlar"].items()
        )
        lines.append(f"[{p['id']}] {p['nomi']} | {p['material']} | {p['rang']}\n  O'lcham/narx: {olchamlar}")
    return "\n\n".join(lines)


def stock_check(product_id=""):
    """Mahsulot omboridagi miqdorini tekshiradi."""
    products = _load_products()
    product_id = product_id.strip().upper()

    found = [p for p in products if p["id"] == product_id] if product_id else products

    if not found:
        return f"'{product_id}' ID li mahsulot topilmadi."

    lines = []
    for p in found:
        for olcham, data in p["olchamlar"].items():
            holat = "Bor" if data["ombor"] > 5 else ("Kam qoldi" if data["ombor"] > 0 else "Tugagan")
            lines.append(f"{p['nomi']} {olcham}: {data['ombor']} dona - {holat}")
    return "\n".join(lines)


def price_calculator(product_id, olcham, miqdor="1"):
    """Mahsulot narxini hisoblaydi."""
    products = _load_products()
    product_id = product_id.strip().upper()
    olcham = olcham.strip()

    try:
        miqdor = int(miqdor)
    except ValueError:
        return "Miqdor son bo'lishi kerak."

    mahsulot = next((p for p in products if p["id"] == product_id), None)
    if not mahsulot:
        return f"'{product_id}' ID li mahsulot topilmadi."

    if olcham not in mahsulot["olchamlar"]:
        mavjud = ", ".join(mahsulot["olchamlar"].keys())
        return f"'{olcham}' o'lchami yo'q. Mavjud: {mavjud}"

    narx = mahsulot["olchamlar"][olcham]["narx"]
    jami = narx * miqdor
    return f"{mahsulot['nomi']} ({olcham}) × {miqdor} dona = {jami:,} so'm (birlik narxi: {narx:,} so'm)"


def semantic_product_search(query, limit="3"):
    """Qdrant orqali semantik mahsulot qidirish."""
    from db.vector_db import semantic_search
    try:
        logger.info(f"Semantik qidiruv: {query}, limit={limit}")
        results = semantic_search(query, limit=int(limit))
        logger.info(f"Natijalar soni: {len(results)}")
    except Exception as e:
        logger.error(f"Semantik qidiruv xatosi: {e}", exc_info=True)
        return f"Qidiruv xatosi: {e}"

    if not results:
        return "Mos mahsulot topilmadi."

    lines = []
    for r in results:
        olchamlar = ", ".join(
            f"{o}: {d['narx']:,} so'm" for o, d in r["olchamlar"].items()
        )
        lines.append(
            f"[{r['id']}] {r['nomi']} | {r['material']} | {r['rang']} (mos: {r['score']})\n"
            f"  O'lcham/narx: {olchamlar}"
        )
    return "\n\n".join(lines)


import ast
import operator


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(expr: str):
    """Xavfsiz matematik ifodani hisoblash — eval() oʻrniga."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _walk(node):
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Noto'g'ri tur: {type(node.value)}")
        if isinstance(node, ast.BinOp):
            op_cls = type(node.op)
            if op_cls not in _SAFE_OPS:
                raise ValueError(f"Ruxsatsiz operator: {op_cls.__name__}")
            return _SAFE_OPS[op_cls](_walk(node.left), _walk(node.right))
        if isinstance(node, ast.UnaryOp):
            op_cls = type(node.op)
            if op_cls not in _SAFE_OPS:
                raise ValueError(f"Ruxsatsiz operator: {op_cls.__name__}")
            return _SAFE_OPS[op_cls](_walk(node.operand))
        raise ValueError(f"Ruxsatsiz ifoda qismi: {type(node).__name__}")

    return _walk(tree)


def calculator(expression):
    """Matematik ifodani hisoblaydi."""
    try:
        result = _safe_eval(expression)
        return str(result)
    except Exception as e:
        return f"Xatolik: {e}"


def company_info(query=""):
    """Kompaniya haqida to'liq ma'lumot qaytaradi."""
    with open(_COMPANY_PATH, encoding="utf-8") as f:
        data = json.load(f)

    query = query.lower().strip()

    if not query or any(w in query for w in ("umumiy", "haqida", "kimsin", "nima", "sen")):
        return json.dumps(data, ensure_ascii=False, indent=2)

    field_map = {
        ("manzil", "adres", "qayer"): "manzil",
        ("telefon", "raqam", "bog'lan"): "telefon",
        ("email", "pochta"): "email",
        ("vaqt", "ish vaqt", "soat"): "ish_vaqti",
        ("yil", "tashkil", "asos"): "asos_yili",
        ("xodim", "ishchi", "hodim"): "xodimlar",
        ("zavod", "ishlab chiqar", "fabrik"): "zavod",
        ("filial", "shahar"): "filiallar",
        ("material",): "materiallar",
        ("kafolat", "garantiya"): "kafolat",
        ("yetkazib", "etkazib", "deliver"): "etkazib_berish",
        ("chegirma", "discount", "narx"): "chegirmalar",
        ("sertifikat",): "sertifikatlar",
    }

    for keys, field in field_map.items():
        if any(k in query for k in keys):
            value = data.get(field)
            return json.dumps(value, ensure_ascii=False, indent=2) if isinstance(value, (dict, list)) else str(value)

    return json.dumps(data, ensure_ascii=False, indent=2)


def faq_search(query=""):
    """FAQ dan savol-javob qidiradi."""
    with open(_FAQ_PATH, encoding="utf-8") as f:
        faqs = json.load(f)["faq"]

    if not query.strip():
        kategoriyalar = sorted({f["kategoriya"] for f in faqs})
        return "Mavjud FAQ kategoriyalari:\n" + "\n".join(f"• {k}" for k in kategoriyalar)

    try:
        from db.vector_db import semantic_faq_search
        semantic_results = semantic_faq_search(query, limit=3)
        if semantic_results:
            lines = []
            for r in semantic_results:
                lines.append(f"[{r['kategoriya']}]\nSavol: {r['savol']}\nJavob: {r['javob']}")
            return "\n\n---\n\n".join(lines)
    except Exception:
        pass

    q = query.lower()
    scored = []
    for item in faqs:
        text = (item["savol"] + " " + item["javob"] + " " + item["kategoriya"]).lower()
        score = sum(1 for word in q.split() if len(word) > 2 and word in text)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:3]

    if not top:
        return "Bu mavzu bo'yicha FAQ da ma'lumot topilmadi. Boshqa savol bering yoki do'konimizga murojaat qiling."

    results = []
    for _, item in top:
        results.append(f"[{item['kategoriya']}]\nSavol: {item['savol']}\nJavob: {item['javob']}")
    return "\n\n---\n\n".join(results)


def submit_complaint(ism_familiya, telefon, mazmun):
    """Shikoyatni PostgreSQL ga saqlaydi."""
    ism_familiya = ism_familiya.strip()
    telefon = telefon.strip()
    mazmun = mazmun.strip()

    if not ism_familiya or not telefon or not mazmun:
        return "Xato: ism-familiya, telefon va shikoyat mazmuni to'ldirilishi shart."

    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD
        )
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO shikoyatlar (ism_familiya, telefon, mazmun) VALUES (%s, %s, %s) RETURNING id",
                    (ism_familiya, telefon, mazmun)
                )
                shikoyat_id = cur.fetchone()[0]
        conn.close()
        return f"Shikoyatingiz qabul qilindi! Raqamingiz: #{shikoyat_id}. Tez orada siz bilan bog'lanamiz."
    except Exception as e:
        return f"Xato: shikoyat saqlanmadi — {e}"


def submit_order(ism_familiya, telefon, manzil, mahsulot_id, olcham, miqdor="1", izoh=""):
    """Buyurtmani PostgreSQL ga saqlaydi va tasdiqlaydi."""
    ism_familiya = ism_familiya.strip()
    telefon = telefon.strip()
    manzil = manzil.strip()
    mahsulot_id = mahsulot_id.strip().upper()
    olcham = olcham.strip()
    izoh = izoh.strip()

    if not ism_familiya or not telefon or not manzil or not mahsulot_id or not olcham:
        return "Xato: ism-familiya, telefon, manzil, mahsulot ID va o'lcham to'ldirilishi shart."

    try:
        miqdor = int(miqdor)
    except ValueError:
        return "Xato: miqdor son bo'lishi kerak."

    try:
        products = _load_products()
        mahsulot = next((p for p in products if p["id"] == mahsulot_id), None)
        if not mahsulot:
            return f"Xato: '{mahsulot_id}' ID li mahsulot topilmadi."

        if olcham not in mahsulot["olchamlar"]:
            mavjud = ", ".join(mahsulot["olchamlar"].keys())
            return f"Xato: '{olcham}' o'lchami yo'q. Mavjud o'lchamlar: {mavjud}"

        narx = mahsulot["olchamlar"][olcham]["narx"]
        jami_narx = narx * miqdor

        conn = psycopg2.connect(
            host=POSTGRES_HOST, port=POSTGRES_PORT,
            dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD
        )
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO buyurtmalar 
                    (ism_familiya, telefon, manzil, mahsulot_id, mahsulot_nomi, olcham, miqdor, jami_narx, izoh) 
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (ism_familiya, telefon, manzil, mahsulot_id, mahsulot["nomi"], olcham, miqdor, jami_narx, izoh)
                )
                buyurtma_id = cur.fetchone()[0]
        conn.close()

        return f"""Buyurtmangiz qabul qilindi!
Buyurtma raqami: #{buyurtma_id}
Mahsulot: {mahsulot['nomi']} ({olcham})
Miqdor: {miqdor} dona
Jami narx: {jami_narx:,} so'm
Tez orada siz bilan bog'lanamiz: {telefon}"""

    except Exception as e:
        return f"Xato: buyurtma saqlanmadi — {e}"


TOOLS = {
    "calculator": {
        "func": calculator,
        "description": "Matematik ifodani hisoblaydi (masalan: 2+2*3)",
        "params": {
            "expression": {"type": "string", "description": "Hisoblash ifodasi, masalan: 150000*3"}
        },
        "required": ["expression"]
    },
    "company": {
        "func": company_info,
        "description": "Kompaniya haqida ma'lumot: manzil, telefon, ish vaqti, filiallar, zavod, kafolat, yetkazib berish, chegirmalar.",
        "params": {
            "query": {"type": "string", "description": "Qaysi ma'lumot kerak: 'manzil', 'telefon', 'filiallar', 'zavod', 'kafolat' yoki bo'sh — barchasi."}
        },
        "required": []
    },
    "product_catalog": {
        "func": product_catalog,
        "description": "Gilam katalogini ko'rsatadi. Nom, material (jun, akril, ipak) yoki rang bo'yicha qidirish mumkin.",
        "params": {
            "filter_text": {"type": "string", "description": "Qidiruv matni: mahsulot nomi, material yoki rang. Barchasi uchun bo'sh qoldiring."}
        },
        "required": []
    },
    "stock_check": {
        "func": stock_check,
        "description": "Mahsulot omboridagi miqdorni tekshiradi. ID bo'yicha (SG-001 kabi) yoki bo'sh — barchasi.",
        "params": {
            "product_id": {"type": "string", "description": "Mahsulot ID, masalan: SG-001. Barchasi uchun bo'sh qoldiring."}
        },
        "required": []
    },
    "price_calculator": {
        "func": price_calculator,
        "description": "Gilam narxini hisoblaydi: mahsulot ID, o'lcham va miqdor asosida jami summani qaytaradi.",
        "params": {
            "product_id": {"type": "string", "description": "Mahsulot ID, masalan: SG-002"},
            "olcham":     {"type": "string", "description": "O'lcham, masalan: 2x3 yoki 3x4"},
            "miqdor":     {"type": "string", "description": "Nechta dona, masalan: 2"}
        },
        "required": ["product_id", "olcham"]
    },
    "faq_search": {
        "func": faq_search,
        "description": (
            "Tez-tez so'raladigan savollar (FAQ) bazasidan javob qidiradi. "
            "Parvarish, tozalash, kafolat, qaytarish, yetkazib berish, to'lov, o'lcham tanlash, "
            "material farqi, allergiya, uy hayvonlari, zinapoya, korporativ buyurtma kabi mavzularda ishlating."
        ),
        "params": {
            "query": {"type": "string", "description": "Foydalanuvchi savoli yoki kalit so'z"}
        },
        "required": []
    },
    "submit_complaint": {
        "func": submit_complaint,
        "description": "Mijozdan shikoyat qabul qiladi va bazaga saqlaydi.",
        "params": {
            "ism_familiya": {"type": "string", "description": "Mijozning to'liq ismi"},
            "telefon":      {"type": "string", "description": "Telefon raqami"},
            "mazmun":       {"type": "string", "description": "Shikoyat matni"}
        },
        "required": ["ism_familiya", "telefon", "mazmun"]
    },
    "semantic_product_search": {
        "func": semantic_product_search,
        "description": (
            "Foydalanuvchi tavsifi bo'yicha semantik mahsulot qidiradi (Qdrant vektor DB). "
            "Masalan: 'bola xonasiga yumshoq' yoki 'hashamatli qimmat gilam'."
        ),
        "params": {
            "query": {"type": "string", "description": "Erkin tavsif"},
            "limit": {"type": "string", "description": "Nechta natija (default: 3)"}
        },
        "required": ["query"]
    },
    "submit_order": {
        "func": submit_order,
        "description": "Buyurtmani qabul qiladi va bazaga saqlaydi. Mijozdan ism, telefon, manzil, mahsulot ID, o'lcham va miqdorni so'raydi.",
        "params": {
            "ism_familiya": {"type": "string", "description": "Mijozning to'liq ismi"},
            "telefon": {"type": "string", "description": "Telefon raqami"},
            "manzil": {"type": "string", "description": "Yetkazib berish manzili"},
            "mahsulot_id": {"type": "string", "description": "Mahsulot ID, masalan: SG-001"},
            "olcham": {"type": "string", "description": "O'lcham, masalan: 2x3"},
            "miqdor": {"type": "string", "description": "Nechta dona (default: 1)"},
            "izoh": {"type": "string", "description": "Qo'shimcha izoh (ixtiyoriy)"}
        },
        "required": ["ism_familiya", "telefon", "manzil", "mahsulot_id", "olcham"]
    }
}


def execute_tool(tool_name, args_json, max_retries=2):
    """Toolni ishga tushirish. args_json — JSON string.
    Xatolik bo'lsa fallback response qaytaradi."""
    if tool_name not in TOOLS:
        return {"error": True, "message": f"Noma'lum tool: {tool_name}"}

    try:
        kwargs = json.loads(args_json) if args_json else {}
    except Exception as e:
        return {"error": True, "message": f"JSON parse xatosi: {str(e)}"}

    for attempt in range(max_retries + 1):
        try:
            result = TOOLS[tool_name]["func"](**kwargs)
            return result
        except Exception as e:
            if attempt < max_retries:
                import time
                time.sleep(0.5 * (attempt + 1))
                continue
            return {"error": True, "message": f"Tool xatosi ({tool_name}): {str(e)}", "fallback": _get_fallback(tool_name)}

def _get_fallback(tool_name):
    """Tool xatosi bo'lganda qaytariladigan fallback javoblar."""
    fallbacks = {
        "product_catalog": "Kechirasiz, mahsulotlar bazasiga ulanib bo'lmadi. Iltimos, keyinroq urinib ko'ring yoki do'konimizga qo'ng'iroq qiling.",
        "stock_check": "Ombor ma'lumotlariga hozircha kirish qiyin. Iltimos, telefon orqali tekshiring.",
        "price_calculator": "Narx hisoblashda xatolik yuz berdi. Iltimos, ma'lumotlarni qayta tekshiring.",
        "semantic_product_search": "Qidiruv xizmati vaqtincha mavjud emas. Oddiy katalogdan foydalaning.",
        "company": "Kompaniya ma'lumotlarini olishda xatolik. Iltimos, do'konimizga qo'ng'iroq qiling.",
        "faq_search": "FAQ bazasiga ulanib bo'lmadi. Boshqa savol berib ko'ring.",
        "submit_complaint": "Shikoyat saqlashda xatolik yuz berdi. Iltimos, telefon orqali murojaat qiling.",
        "submit_order": "Buyurtma saqlashda xatolik yuz berdi. Iltimos, telefon orqali murojaat qiling.",
        "calculator": "Hisoblashda xatolik yuz berdi."
    }
    return fallbacks.get(tool_name, "Xizmat vaqtincha mavjud emas. Iltimos, keyinroq urinib ko'ring.")


def get_available_tools():
    return list(TOOLS.keys())
