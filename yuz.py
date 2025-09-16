import cv2
import os
import psycopg2
from datetime import datetime, timedelta  # timedelta eklendi

# PostgreSQL bağlantı bilgileri
PG_HOST = "localhost"
PG_DB   = "yuzdb"
PG_USER = "postgres"
PG_PASS = "R24o*64160"
PG_PORT = 5432

# Kayıt için klasör
os.makedirs("yuzler", exist_ok=True)

# Veritabanına bağlantı
conn = psycopg2.connect(
    host=PG_HOST, dbname=PG_DB,
    user=PG_USER, password=PG_PASS, port=PG_PORT
)
cur = conn.cursor()

# Tablo oluştur(yoksa)
cur.execute("""
CREATE TABLE IF NOT EXISTS detections (
    id SERIAL PRIMARY KEY,
    saved_at TIMESTAMP NOT NULL,
    filepath TEXT NOT NULL
)
""")
conn.commit()

# Haar yüz modeli
yuz_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Kamera aç
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Kamera açılamadı")

sayac = 0
last_save_time = datetime.min  # Son kayıt zamanı
cooldown = timedelta(seconds=4)  # 4 saniyelik bekleme

print("q = çıkış")
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # griye çevir
    gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    yuzler = yuz_cascade.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60))

    for (x, y, w, h) in yuzler:
        now = datetime.now()
        if now - last_save_time >= cooldown:  # Cooldown kontrolü
            roi = frame[y:y+h, x:x+w]
            sayac += 1
            # Dosya adı
            dosya_adi = now.strftime(f"yuzler/face_%Y%m%d_%H%M%S_{sayac}.jpg")
            cv2.imwrite(dosya_adi, roi)
            # Veritabanına kaydet
            cur.execute("INSERT INTO detections (saved_at, filepath) VALUES (%s, %s)",
                        (now, dosya_adi))
            conn.commit()
            last_save_time = now  # Son kayıt zamanını güncelle
            # Ekranda kutu çiz
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, "kaydedildi", (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

    cv2.imshow("Yuz Tespiti", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cur.close()
conn.close()
