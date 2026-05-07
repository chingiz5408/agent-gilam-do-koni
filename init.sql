-- Shikoyatlar jadvali (mavjud)
CREATE TABLE IF NOT EXISTS shikoyatlar (
    id SERIAL PRIMARY KEY,
    ism_familiya VARCHAR(200) NOT NULL,
    telefon VARCHAR(50) NOT NULL,
    mazmun TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Buyurtmalar jadvali (yangi)
CREATE TABLE IF NOT EXISTS buyurtmalar (
    id SERIAL PRIMARY KEY,
    ism_familiya VARCHAR(200) NOT NULL,
    telefon VARCHAR(50) NOT NULL,
    manzil TEXT NOT NULL,
    mahsulot_id VARCHAR(50) NOT NULL,
    mahsulot_nomi VARCHAR(200),
    olcham VARCHAR(20) NOT NULL,
    miqdor INTEGER DEFAULT 1,
    jami_narx DECIMAL(12,2) NOT NULL,
    status VARCHAR(20) DEFAULT 'yangi',
    izoh TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
