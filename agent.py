# AI Agent - Asosiy fayl
import json
import time
import threading
from core.llm import chat_with_tools_stream, chat_stream
from tools.registry import execute_tool
from core.timing import QueryTimer
from core.memory import load_history, save_message, clear_history, history_len, get_or_create_session
from db import history_db

# Chat history
system_message = {"role": "system", "content": """Sen Gilam Do'konining AI operatorisan. Mijozlarga professional, samimiy va aniq javob ber. Javoblarda hech qanday emoji, yulduzcha, chiziqcha yoki ortiqcha belgilardan foydalanma. Faqat oddiy matn ishlat.

TOOL ISHLATISH QOIDALARI
Xotiradan hech qachon javob berma, har safar tegishli toolni chaqir:

MAHSULOT:
  Gilam turi, katalog, assortiment, model - product_catalog
  Ombor, mavjudlik, nechtasi qolgan - stock_check
  Narx hisoblash, summa, chegirma - price_calculator
  Bola xonasiga yumshoq, qimmat hashamatli kabi tavsifiy so'rov - semantic_product_search

KOMPANIYA:
  Manzil, telefon, ish vaqti, filiallar, zavod, email - company

FAQ (tez-tez beriladigan savollar):
  Parvarish, tozalash, dog' ketkazish - faq_search
  Kafolat muddati, shartlari - faq_search
  Qaytarish, almashtirish, pul qaytarish - faq_search
  Yetkazib berish, olib ketish, saqlash - faq_search
  To'lov usullari, bo'lib to'lash - faq_search
  O'lcham tanlash, rang maslahat - faq_search
  Material farqi (jun vs akril, ipak) - faq_search
  Ish sifati, xizmat muddati, sertifikat - faq_search
  Allergiya, uy hayvonlari, zinapoya - faq_search
  Korporativ buyurtma - faq_search

SHIKOYAT:
  Mijoz shikoyat yoki muammo bildirsa - avval ism-familiya, telefon va mazmunini so'ra.
  Uchala ma'lumot kelgach submit_complaint toolini chaqir. Tool chaqirmasdan qabul qildim dema.

BUYURTMA:
  Mijoz buyurtma bermoqchi bo'lsa - avval ism-familiya, telefon, manzil, mahsulot ID, o'lcham va miqdorni so'ra.
  Barcha ma'lumotlar to'plangach submit_order toolini chaqir. Tool chaqirmasdan buyurtmangiz qabul qilindi dema."""}

def process_input(user_input, user_id: str = "default"):
    timer = QueryTimer()
    timer.start()

    session_id = get_or_create_session(user_id)
    user_message = {"role": "user", "content": user_input}
    history = load_history(user_id)
    request_messages = [system_message] + history + [user_message]

    # 1-LLM: stream qiladi — tool yoki content qaytaradi
    first_content_buf = []
    tool_calls = None
    prefix_printed = False

    for event, data, extra in chat_with_tools_stream(request_messages):
        if event == "token":
            is_first = extra
            if not prefix_printed:
                print("\nAI: ", end="", flush=True)
                prefix_printed = True
            if is_first:
                timer.mark("Birinchi token")
            print(data, end="", flush=True)
            first_content_buf.append(data)

        elif event == "tool_calls":
            tool_calls = data

    timer.mark("1-LLM tugadi")

    if tool_calls:
        # --- Tool yo'li (Anthropic format) ---
        assistant_content = []
        if first_content_buf:
            assistant_content.append({"type": "text", "text": "".join(first_content_buf)})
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
            tool_name = tc["name"]
            tool_input = tc["input"]

            print(f"\nTool: {tool_name} chaqirilmoqda...")
            result = execute_tool(tool_name, json.dumps(tool_input))
            print(f"Tool natijasi: {result}")
            timer.mark("Tool bajarish")

            tool_result_contents.append({
                "type": "tool_result",
                "tool_use_id": tc["id"],
                "content": str(result)
            })

        tool_result_message = {"role": "user", "content": tool_result_contents}
        request_messages.append(first_assistant_dict)
        request_messages.append(tool_result_message)

        print("\nAI: ", end="", flush=True)
        final_content_buf = []
        for token, is_first in chat_stream(request_messages):
            if is_first:
                timer.mark("Birinchi token (2-LLM)")
            print(token, end="", flush=True)
            final_content_buf.append(token)
        print()
        timer.mark("2-LLM stream tugadi")

        final_assistant = {"role": "assistant", "content": "".join(final_content_buf)}
        save_message(user_id, user_message)
        save_message(user_id, first_assistant_dict)
        save_message(user_id, tool_result_message)
        save_message(user_id, final_assistant)

        final_content = "".join(final_content_buf)
        threading.Thread(target=history_db._save_pair_sync, args=(session_id, user_id, user_input, final_content), daemon=True).start()

    else:
        # --- Tool yo'q: stream allaqachon chiqdi ---
        if prefix_printed:
            print()
        timer.mark("Stream tugadi")

        final_content = "".join(first_content_buf)
        final_assistant = {"role": "assistant", "content": final_content}
        save_message(user_id, user_message)
        save_message(user_id, final_assistant)

        threading.Thread(target=history_db._save_pair_sync, args=(session_id, user_id, user_input, final_content), daemon=True).start()

    print(f"\n   [xotira: {history_len(user_id)} xabar Redis da]")
    timer.report()

def main():
    print("=== AI Agent (auto tool selection) ===")
    user_id = input("Mijoz ID kiriting (Enter = 'default'): ").strip() or "default"
    print(f"Salom! Siz {user_id} sifatida kirdingiz.")
    print("Suhbatni tozalash uchun: /clear | Chiqish: exit\n")

    while True:
        user_input = input("Siz: ")

        if user_input.lower() == "exit":
            print("Xayr!")
            break

        if user_input.strip() == "/clear":
            clear_history(user_id)
            print("Suhbat tarixi tozalandi.\n")
            continue

        if user_input.strip():
            process_input(user_input, user_id)

if __name__ == "__main__":
    main()