#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Basit MJPEG Stream Test
HTTP server'ın çalışıp çalışmadığını test eder
"""

import sys

# Python 2.7 / 3.x uyumluluğu
try:
    import urllib2
    PYTHON2 = True
except ImportError:
    import urllib.request as urllib2
    PYTHON2 = False

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/video.mjpg"

print("🔍 MJPEG Stream Test Ediliyor...")
print("URL: %s" % URL)
print("")

try:
    if PYTHON2:
        req = urllib2.Request(URL)
        req.add_header('User-Agent', 'Mozilla/5.0')
        response = urllib2.urlopen(req, timeout=5)
    else:
        req = urllib2.Request(URL)
        req.add_header('User-Agent', 'Mozilla/5.0')
        response = urllib2.urlopen(req, timeout=5)
    
    print("✅ Bağlantı başarılı!")
    content_type = response.headers.get('Content-Type', 'bilinmiyor') if hasattr(response.headers, 'get') else str(response.headers)
    print("Content-Type: %s" % content_type)
    print("")
    
    # İlk birkaç byte'ı oku
    data = response.read(1024)
    
    # Python 2.7'de bytes kontrolü
    if isinstance(data, str):
        data_bytes = data
    else:
        data_bytes = data
    
    if data_bytes.startswith('--jpgboundary') or (isinstance(data_bytes, bytes) and data_bytes.startswith(b'--jpgboundary')):
        print("✅ Multipart format doğru!")
    elif data_bytes.startswith('\xff\xd8') or (isinstance(data_bytes, bytes) and data_bytes.startswith(b'\xff\xd8')):
        print("⚠️  Direkt JPEG stream (multipart değil)")
    else:
        preview = repr(data_bytes[:20]) if len(data_bytes) > 20 else repr(data_bytes)
        print("❌ Beklenmeyen format: %s" % preview)
    
    preview_data = repr(data_bytes[:100]) if len(data_bytes) > 100 else repr(data_bytes)
    print("İlk 100 byte: %s" % preview_data)
    
except Exception as e:
    print("❌ Hata: %s" % str(e))
    import traceback
    traceback.print_exc()

