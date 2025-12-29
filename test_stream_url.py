#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stream URL Test Script
Bulunan URL'leri test eder
"""

import sys
import cv2
import time

def test_url(url, timeout=5):
    """Bir URL'nin çalışıp çalışmadığını test et"""
    print("Test ediliyor: %s" % url)
    print("-" * 60)
    
    try:
        cap = cv2.VideoCapture(url)
        
        # Timeout ayarla
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout * 1000)
        
        if not cap.isOpened():
            print("✗ BAŞARISIZ - Video akışı açılamadı")
            return False
        
        print("✓ Video akışı açıldı")
        
        # Birkaç frame okumayı dene
        frames_read = 0
        start_time = time.time()
        
        for i in range(10):
            ret, frame = cap.read()
            if ret:
                frames_read += 1
                if i == 0:
                    print("✓ İlk frame okundu (Boyut: %dx%d)" % (frame.shape[1], frame.shape[0]))
            else:
                break
            
            # Timeout kontrolü
            if time.time() - start_time > timeout:
                break
        
        cap.release()
        
        if frames_read > 0:
            print("✓ %d frame başarıyla okundu" % frames_read)
            print("✓ BAŞARILI - Bu URL kullanılabilir!")
            return True
        else:
            print("✗ Frame okunamadı")
            return False
            
    except Exception as e:
        print("✗ HATA: %s" % str(e))
        return False

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Kullanım: python test_stream_url.py <url1> [url2] [url3] ...")
        print("\nÖrnek:")
        print("  python test_stream_url.py http://example.com/stream")
        print("  python test_stream_url.py rtsp://example.com/stream")
        sys.exit(1)
    
    urls = sys.argv[1:]
    
    print("\n" + "="*60)
    print("STREAM URL TEST")
    print("="*60 + "\n")
    
    working_urls = []
    
    for url in urls:
        if test_url(url):
            working_urls.append(url)
        print()
    
    print("="*60)
    print("SONUÇ")
    print("="*60)
    print("Toplam test edilen: %d" % len(urls))
    print("Çalışan URL'ler: %d" % len(working_urls))
    
    if working_urls:
        print("\nÇalışan URL'ler:")
        for url in working_urls:
            print("  ✓ %s" % url)
        
        print("\nBu URL'leri konya_cameras.json dosyasına ekleyebilirsiniz!")
    else:
        print("\nHiçbir URL çalışmıyor. Lütfen URL'leri kontrol edin.")

