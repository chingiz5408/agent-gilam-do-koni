FROM python:3.11-slim

WORKDIR /app

# 1. Faqat requirements.txt o'zgarsa, pip install qayta ishlaydi
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Modelni yuklash (requirements.txt o'zgarmasa, cache dan oladi)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')"

# 3. Kodni nusxalash (eng ko'p o'zgaradigan qism)
COPY . .

CMD ["python", "agent.py"]
