"""
Barcha ma'lumotlarni Qdrant ga yuklash skripti.
Ishlatish: python seed_vectors.py
"""
from db.vector_db import index_products, index_faq, collection_info

if __name__ == "__main__":
    print("=" * 45)
    print("Mahsulotlar Qdrant ga yuklanmoqda...")
    products_count = index_products()
    print(f"✅ {products_count} ta mahsulot yuklandi.")

    print("\nFAQ Qdrant ga yuklanmoqda...")
    faq_count = index_faq()
    print(f"✅ {faq_count} ta FAQ yuklandi.")

    info = collection_info()
    print(f"\nMahsulotlar collection holati: {info}")
    print("=" * 45)
    print("Seeding yakunlandi!")
