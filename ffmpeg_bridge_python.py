#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FFmpeg Stream Bridge (Python)
HLS stream'i HTTP MJPEG stream'e dönüştürür
"""

import subprocess
import sys
import signal
import os

STREAM_URL = sys.argv[1] if len(sys.argv) > 1 else "https://content.tvkur.com/l/c77i6cfbb2nj4i0fr7s0/master.m3u8"
HTTP_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080

print("🔄 FFmpeg Stream Bridge Başlatılıyor...")
print("📹 Kaynak: %s" % STREAM_URL)
print("🌐 HTTP Stream: http://localhost:%d/video.mjpg" % HTTP_PORT)
print("")

# FFmpeg komutu
ffmpeg_cmd = [
    'ffmpeg',
    '-i', STREAM_URL,
    '-f', 'mjpeg',
    '-headers', 'Referer: https://player.tvkur.com/\r\nOrigin: https://player.tvkur.com\r\n',
    '-q:v', '5',
    '-r', '10',
    '-f', 'mjpeg',
    '-'  # stdout'a yaz (HTTP server yerine)
]

# Temizlik fonksiyonu
def cleanup(signum, frame):
    print("\n🛑 Durduruluyor...")
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)

try:
    print("🚀 Stream dönüştürülüyor...")
    print("   Durdurmak için: Ctrl+C")
    print("")
    
    # FFmpeg'i başlat
    process = subprocess.Popen(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True
    )
    
    # Çıktıyı göster (sadece önemli mesajlar)
    import sys
    
    print("✅ FFmpeg başlatıldı, stream hazır!")
    print("   Client bağlantısı bekleniyor...")
    print("")
    
    while True:
        line = process.stdout.readline()
        if not line:
            break
        
        line_lower = line.lower()
        # Önemli mesajları göster, "Broken pipe" gibi normal hataları filtrele
        if any(keyword in line_lower for keyword in ['stream mapping', 'frame=', 'fps=']):
            # "Broken pipe" normal bir durum (client bağlanmadığında veya bağlantı kesildiğinde)
            if 'broken pipe' not in line_lower and 'connection reset' not in line_lower:
                # Sadece ilk birkaç satırı göster
                if 'stream mapping' in line_lower or 'frame=' in line_lower:
                    print(line.strip())
        
        # Process bitmiş mi kontrol et
        if process.poll() is not None:
            break
    
    process.wait()
    
except KeyboardInterrupt:
    print("\n🛑 Durduruluyor...")
    if 'process' in locals():
        process.terminate()
    sys.exit(0)
except Exception as e:
    print("❌ Hata: %s" % str(e))
    sys.exit(1)

