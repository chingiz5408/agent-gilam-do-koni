-- Shikoyatlar jadvali (mavjud)
CREATE TABLE IF NOT EXISTS shikoyatlar (
    id SERIAL PRIMARY KEY,
    ism_familiya VARCHAR(200) NOT NULL,
    telefon VARCHAR(50) NOT NULL,
    mazmun TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Suhbatlar jadvali (session-based chat history)
CREATE TABLE IF NOT EXISTS suhbatlar (
    id SERIAL PRIMARY KEY,
    session_id UUID NOT NULL,
    user_id VARCHAR(100) NOT NULL,
    role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_suhbatlar_session ON suhbatlar(session_id);
CREATE INDEX IF NOT EXISTS idx_suhbatlar_user ON suhbatlar(user_id);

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
