#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FFmpeg Stream Bridge with HTTP Server
HLS stream'i HTTP MJPEG stream'e dönüştürür (Python HTTP server ile)
"""

import subprocess
import sys
import signal
import os
import threading
import time

# Python 2.7 uyumluluğu
try:
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer
    from SocketServer import ThreadingMixIn
except ImportError:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn

STREAM_URL = sys.argv[1] if len(sys.argv) > 1 else "https://content.tvkur.com/l/c77i79j84cnrb6mlji70/master.m3u8"
HTTP_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080

print("🔄 FFmpeg Stream Bridge (HTTP Server) Başlatılıyor...")
print("📹 Kaynak: %s" % STREAM_URL)
print("🌐 HTTP Stream: http://localhost:%d/video.mjpg" % HTTP_PORT)
print("")

# FFmpeg process
ffmpeg_process = None
frame_buffer = None
frame_lock = threading.Lock()

# HTTP Request Handler
class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/video.mjpg':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=--jpgboundary')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.end_headers()
            
            print("✅ Client bağlandı: %s" % self.client_address[0])
            
            last_frame = None
            frame_sent = 0
            
            try:
                while True:
                    frame_lock.acquire()
                    if frame_buffer and frame_buffer != last_frame:
                        frame_data = frame_buffer
                        last_frame = frame_buffer
                        has_new_frame = True
                    else:
                        has_new_frame = False
                    frame_lock.release()
                    
                    if not has_new_frame:
                        time.sleep(0.05)  # 20 FPS için
                        continue
                    
                    # Multipart boundary - doğru format
                    # Python 2.7/3.x uyumluluğu
                    # sys zaten import edilmiş (dosya başında)
                    is_python3 = sys.version_info[0] >= 3
                    
                    try:
                        if is_python3:
                            # Python 3: bytes gerekli
                            self.wfile.write(b'--jpgboundary\r\n')
                            self.wfile.write(b'Content-Type: image/jpeg\r\n')
                            self.wfile.write(('Content-Length: %d\r\n' % len(frame_data)).encode('utf-8'))
                            self.wfile.write(b'\r\n')
                            # frame_data bytes olmalı
                            if isinstance(frame_data, bytes):
                                self.wfile.write(frame_data)
                            elif isinstance(frame_data, str):
                                self.wfile.write(frame_data.encode('latin-1'))
                            else:
                                self.wfile.write(bytes(frame_data))
                            self.wfile.write(b'\r\n')
                        else:
                            # Python 2.7: string gerekli (ama binary data için özel)
                            self.wfile.write('--jpgboundary\r\n')
                            self.wfile.write('Content-Type: image/jpeg\r\n')
                            self.wfile.write('Content-Length: %d\r\n' % len(frame_data))
                            self.wfile.write('\r\n')
                            # Python 2.7'de bytes ve str aynı, ama kontrol edelim
                            if isinstance(frame_data, str):
                                self.wfile.write(frame_data)
                            else:
                                # bytes'ı string'e çevir (binary data için)
                                self.wfile.write(buffer(frame_data) if hasattr(__builtins__, 'buffer') else str(frame_data))
                            self.wfile.write('\r\n')
                    except (TypeError, AttributeError) as e:
                        # Hata durumunda alternatif yöntem
                        print("⚠️  Write hatası: %s, alternatif yöntem deneniyor..." % str(e))
                        try:
                            # Basit yöntem: her şeyi string olarak yaz (Python 2.7)
                            boundary_str = '--jpgboundary\r\n'
                            header_str = 'Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(frame_data)
                            self.wfile.write(boundary_str)
                            self.wfile.write(header_str)
                            # frame_data'yı string olarak yaz
                            if isinstance(frame_data, str):
                                self.wfile.write(frame_data)
                            else:
                                # bytes'ı string'e çevir
                                try:
                                    frame_data_str = frame_data.decode('latin-1', errors='ignore')
                                except:
                                    frame_data_str = str(frame_data)
                                self.wfile.write(frame_data_str)
                            self.wfile.write('\r\n')
                        except Exception as e2:
                            print("❌ Alternatif yöntem de başarısız: %s" % str(e2))
                            raise
                    
                    self.wfile.flush()  # Buffer'ı temizle
                    
                    frame_sent += 1
                    if frame_sent == 1:
                        print("   İlk frame gönderildi (%d bytes)" % len(frame_data))
                    elif frame_sent % 30 == 0:  # Her 30 frame'de bir log
                        print("   %d frame gönderildi" % frame_sent)
                    
            except Exception as e:
                error_msg = str(e)
                # "local variable 'sys' referenced before assignment" hatasını önle
                if 'sys' in error_msg.lower() and 'referenced' in error_msg.lower():
                    # sys zaten import edilmiş, sadece log göster
                    print("Client bağlantısı kesildi: %s" % error_msg)
                    print("   (Bu normal olabilir - browser sayfayı yeniledi)")
                else:
                    print("Client bağlantısı kesildi: %s" % error_msg)
                    # String/bytes hatası ise detaylı log
                    if 'bytes' in error_msg.lower() or 'str' in error_msg.lower():
                        print("   (String/bytes uyumsuzluğu - Python versiyonu: %s)" % sys.version)
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        pass  # Log'ları gizle

# Threading HTTP Server
class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

# FFmpeg frame reader thread
def read_ffmpeg_frames():
    global frame_buffer, ffmpeg_process
    
    print("🚀 FFmpeg başlatılıyor...")
    
    # FFmpeg komutu - MJPEG çıktısı
    # -vcodec mjpeg kullan (daha uyumlu)
    ffmpeg_cmd = [
        'ffmpeg',
        '-i', STREAM_URL,
        '-vcodec', 'mjpeg',
        '-f', 'mjpeg',
        '-headers', 'Referer: https://player.tvkur.com/\r\nOrigin: https://player.tvkur.com\r\n',
        '-q:v', '5',
        '-r', '10',
        '-vf', 'scale=1280:720',  # Çözünürlüğü düşür (daha hızlı)
        '-'  # stdout'a yaz
    ]
    
    try:
        ffmpeg_process = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0
        )
        
        print("✅ FFmpeg başlatıldı")
        
        # FFmpeg stderr'i ayrı thread'de oku (hata mesajları için)
        def read_stderr():
            import sys
            while True:
                line = ffmpeg_process.stderr.readline()
                if not line:
                    break
                line_str = line.decode('utf-8', errors='ignore').strip()
                # Önemli hataları göster
                if any(keyword in line_str.lower() for keyword in ['error', 'failed', 'cannot', 'unable']):
                    print("⚠️  FFmpeg: %s" % line_str)
                elif 'stream mapping' in line_str.lower():
                    print("   %s" % line_str)
        
        stderr_thread = threading.Thread(target=read_stderr)
        try:
            stderr_thread.daemon = True
        except AttributeError:
            stderr_thread.setDaemon(True)
        stderr_thread.start()
        
        print("   Stream hazır, client bağlantısı bekleniyor...")
        print("")
        
        # MJPEG stream'i oku (her frame bir JPEG)
        # FFmpeg MJPEG çıktısı sürekli JPEG frame'ler gönderir
        jpeg_start = b'\xff\xd8'  # JPEG start marker
        jpeg_end = b'\xff\xd9'     # JPEG end marker
        
        buffer = b''
        frame_count = 0
        
        while True:
            chunk = ffmpeg_process.stdout.read(8192)  # Daha büyük chunk
            if not chunk:
                if ffmpeg_process.poll() is not None:
                    break
                time.sleep(0.01)
                continue
            
            buffer += chunk
            
            # JPEG frame'leri bul
            while True:
                # JPEG start marker'ı bul
                start_idx = buffer.find(jpeg_start)
                if start_idx == -1:
                    # Start marker yok, buffer'ı temizle (eski data)
                    if len(buffer) > 100000:  # Çok büyükse temizle
                        buffer = b''
                    break
                
                # Start marker'dan sonrasını al
                frame_start = buffer[start_idx:]
                
                # JPEG end marker'ı bul
                end_idx = frame_start.find(jpeg_end)
                if end_idx == -1:
                    # End marker henüz gelmemiş, daha fazla data bekle
                    break
                
                # Tam frame'i al
                frame_data = frame_start[:end_idx + 2]
                
                # Frame'i buffer'a yaz
                if len(frame_data) > 100:  # Minimum frame boyutu kontrolü
                    # Python 2.7 uyumluluğu: frame_data'nın bytes olduğundan emin ol
                    import sys
                    if sys.version_info[0] < 3:
                        # Python 2.7: bytes string olarak saklanabilir
                        if not isinstance(frame_data, str):
                            # bytes'ı string'e çevir (binary data için)
                            frame_data = frame_data
                    
                    frame_lock.acquire()
                    frame_buffer = frame_data
                    frame_lock.release()
                    frame_count += 1
                    if frame_count == 1:
                        print("✅ İlk frame alındı (%d bytes)" % len(frame_data))
                    elif frame_count % 30 == 0:
                        print("   %d frame alındı" % frame_count)
                
                # Buffer'dan işlenen kısmı çıkar
                buffer = buffer[start_idx + end_idx + 2:]
            
    except Exception as e:
        print("❌ FFmpeg hatası: %s" % str(e))
        if ffmpeg_process:
            ffmpeg_process.terminate()

# Temizlik fonksiyonu
def cleanup(signum, frame):
    print("\n🛑 Durduruluyor...")
    if ffmpeg_process:
        ffmpeg_process.terminate()
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)

try:
    # FFmpeg frame reader thread'i başlat
    # Python 2.7 uyumluluğu
    ffmpeg_thread = threading.Thread(target=read_ffmpeg_frames)
    try:
        ffmpeg_thread.daemon = True  # Python 3
    except AttributeError:
        ffmpeg_thread.setDaemon(True)  # Python 2.7
    ffmpeg_thread.start()
    
    # Frame'lerin gelmesini bekle
    print("⏳ Frame'ler bekleniyor...")
    for i in range(20):  # 2 saniye bekle
        frame_lock.acquire()
        has_frame = frame_buffer is not None
        frame_lock.release()
        if has_frame:
            print("✅ Frame'ler geliyor!")
            break
        time.sleep(0.1)
    else:
        print("⚠️  Frame'ler henüz gelmedi, devam ediliyor...")
    
    # HTTP Server'ı başlat
    server = ThreadingHTTPServer(('0.0.0.0', HTTP_PORT), MJPEGHandler)
    print("✅ HTTP Server başlatıldı: http://localhost:%d/video.mjpg" % HTTP_PORT)
    print("   Durdurmak için: Ctrl+C")
    print("")
    
    server.serve_forever()
    
except KeyboardInterrupt:
    print("\n🛑 Durduruluyor...")
    if ffmpeg_process:
        ffmpeg_process.terminate()
    if 'server' in locals():
        server.shutdown()
    sys.exit(0)
except Exception as e:
    print("❌ Hata: %s" % str(e))
    if ffmpeg_process:
        ffmpeg_process.terminate()
    sys.exit(1)

