-- PostgreSQL Database Schema for ALPR System
-- Canlı MOBESE kayıtları için plaka veritabanı

-- Plaka kayıtları tablosu
CREATE TABLE IF NOT EXISTS license_plates (
    id SERIAL PRIMARY KEY,
    plate_number VARCHAR(20) NOT NULL,
    vehicle_count INTEGER DEFAULT 1,
    detection_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    video_source VARCHAR(255),
    frame_number INTEGER,
    confidence_score FLOAT,
    image_path TEXT,
    location VARCHAR(255),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Günlük istatistikler tablosu
CREATE TABLE IF NOT EXISTS daily_statistics (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL UNIQUE,
    total_vehicles INTEGER DEFAULT 0,
    total_plates INTEGER DEFAULT 0,
    unique_plates INTEGER DEFAULT 0,
    peak_hour INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Plaka geçmişi tablosu (aynı plakanın tekrar geçişleri)
CREATE TABLE IF NOT EXISTS plate_history (
    id SERIAL PRIMARY KEY,
    plate_number VARCHAR(20) NOT NULL,
    detection_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    video_source VARCHAR(255),
    time_since_last_seen INTEGER, -- Saniye cinsinden
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- İndeksler (performans için)
CREATE INDEX IF NOT EXISTS idx_plate_number ON license_plates(plate_number);
CREATE INDEX IF NOT EXISTS idx_detection_time ON license_plates(detection_time);
CREATE INDEX IF NOT EXISTS idx_date ON daily_statistics(date);
CREATE INDEX IF NOT EXISTS idx_plate_history_number ON plate_history(plate_number);
CREATE INDEX IF NOT EXISTS idx_plate_history_time ON plate_history(detection_time);

-- Günlük istatistikleri güncelleme fonksiyonu
CREATE OR REPLACE FUNCTION update_daily_statistics()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO daily_statistics (date, total_vehicles, total_plates, unique_plates, updated_at)
    VALUES (
        CURRENT_DATE,
        1,
        1,
        1,
        CURRENT_TIMESTAMP
    )
    ON CONFLICT (date) DO UPDATE SET
        total_vehicles = daily_statistics.total_vehicles + 1,
        total_plates = daily_statistics.total_plates + 1,
        unique_plates = (
            SELECT COUNT(DISTINCT plate_number)
            FROM license_plates
            WHERE DATE(detection_time) = CURRENT_DATE
        ),
        updated_at = CURRENT_TIMESTAMP;
    
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger: Yeni plaka kaydı eklendiğinde istatistikleri güncelle
CREATE TRIGGER trigger_update_daily_stats
AFTER INSERT ON license_plates
FOR EACH ROW
EXECUTE FUNCTION update_daily_statistics();

-- Görünüm: Son 24 saatteki plakalar
CREATE OR REPLACE VIEW recent_plates_24h AS
SELECT 
    plate_number,
    COUNT(*) as detection_count,
    MIN(detection_time) as first_seen,
    MAX(detection_time) as last_seen,
    video_source
FROM license_plates
WHERE detection_time >= NOW() - INTERVAL '24 hours'
GROUP BY plate_number, video_source
ORDER BY last_seen DESC;

-- Görünüm: Bugünkü istatistikler
CREATE OR REPLACE VIEW today_statistics AS
SELECT 
    COUNT(DISTINCT plate_number) as unique_plates_today,
    COUNT(*) as total_detections_today,
    COUNT(DISTINCT video_source) as active_sources,
    EXTRACT(HOUR FROM detection_time) as hour,
    COUNT(*) as detections_per_hour
FROM license_plates
WHERE DATE(detection_time) = CURRENT_DATE
GROUP BY EXTRACT(HOUR FROM detection_time)
ORDER BY hour;

