#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Konya Büyükşehir Belediyesi Stream URL Bulucu
Alternatif yöntemlerle stream URL'lerini bulur
"""

import sys
import re
import urllib2
import json
from HTMLParser import HTMLParser

def method1_check_elements():
    """Yöntem 1: Elements sekmesinde video/iframe elementlerini bul"""
    print("="*70)
    print("YÖNTEM 1: Elements Sekmesi")
    print("="*70)
    print("""
1. Chrome DevTools'da Elements sekmesine gidin
2. Ctrl+F (veya Cmd+F) ile arama yapın
3. Şunları arayın:
   - <video
   - <iframe
   - <embed
   - src=
   - stream
   - m3u8
   - rtsp
   - camera

4. Bulunan elementlerin src attribute'larını kontrol edin
5. Video elementlerine sağ tıklayıp "Inspect" yapın
    """)

def method2_console_commands():
    """Yöntem 2: Console'da JavaScript komutları"""
    print("="*70)
    print("YÖNTEM 2: Console Komutları")
    print("="*70)
    print("""
Console sekmesine gidin ve şu komutları sırayla deneyin:

// 1. Tüm video elementlerini bul
document.querySelectorAll('video')

// 2. Tüm iframe elementlerini bul
document.querySelectorAll('iframe')

// 3. Stream içeren tüm elementleri bul
document.querySelectorAll('[src*="stream"]')
document.querySelectorAll('[src*="video"]')
document.querySelectorAll('[src*="camera"]')

// 4. Video elementlerinin src'lerini göster
Array.from(document.querySelectorAll('video')).forEach(v => console.log(v.src))

// 5. Iframe elementlerinin src'lerini göster
Array.from(document.querySelectorAll('iframe')).forEach(i => console.log(i.src))

// 6. Tüm script tag'lerini kontrol et (stream URL'leri JavaScript'te olabilir)
Array.from(document.querySelectorAll('script')).forEach(s => {
    if(s.textContent.includes('stream') || s.textContent.includes('video')){
        console.log(s.textContent)
    }
})

// 7. Network isteklerini dinle (sayfa yenilendikten sonra)
performance.getEntriesByType('resource').filter(r => 
    r.name.includes('stream') || 
    r.name.includes('video') || 
    r.name.includes('m3u8') ||
    r.name.includes('mjpg')
).forEach(r => console.log(r.name))
    """)

def method3_network_all_filters():
    """Yöntem 3: Network sekmesinde tüm filtreleri dene"""
    print("="*70)
    print("YÖNTEM 3: Network Sekmesi - Tüm Filtreler")
    print("="*70)
    print("""
1. Network sekmesinde "Preserve log" checkbox'ını işaretleyin
2. Sayfayı yenileyin (F5)
3. Şu filtreleri sırayla deneyin:
   - All (tüm istekler)
   - Media (video/audio)
   - XHR/Fetch (AJAX istekleri - önemli!)
   - JS (JavaScript dosyaları - URL'ler içinde olabilir)
   - Doc (HTML sayfaları)

4. Her filtrede şunları arayın:
   - stream
   - video
   - camera
   - m3u8
   - mjpg
   - rtsp
   - live

5. Bulunan isteklerin URL'lerini kopyalayın
6. Sağ tıklayıp "Copy" -> "Copy URL" yapın
    """)

def method4_page_source():
    """Yöntem 4: Sayfa kaynağında arama"""
    print("="*70)
    print("YÖNTEM 4: Sayfa Kaynağı")
    print("="*70)
    print("""
1. Sayfaya sağ tıklayın -> "View Page Source" (veya Ctrl+U)
2. Ctrl+F ile arama yapın:
   - rtsp://
   - http:// (ve stream/video/camera içeren)
   - https:// (ve stream/video/camera içeren)
   - .m3u8
   - .mjpg
   - stream
   - video
   - camera
   - live

3. Bulunan URL'leri kopyalayın
    """)

def method5_network_monitor():
    """Yöntem 5: Network isteklerini canlı izle"""
    print("="*70)
    print("YÖNTEM 5: Canlı Network İzleme")
    print("="*70)
    print("""
1. Network sekmesinde "Preserve log" işaretli olsun
2. Filter kısmına şunu yazın: stream|video|camera|m3u8|mjpg|rtsp
3. Sayfayı yenileyin (F5)
4. Bir kameraya tıklayın
5. Network sekmesinde yeni istekler görünecek
6. İsteklerin URL'lerini kontrol edin

ÖNEMLİ: Bazı siteler JavaScript ile dinamik yükler, 
bu yüzden kameraya tıkladıktan SONRA Network sekmesini kontrol edin!
    """)

def method6_application_storage():
    """Yöntem 6: Application/Storage sekmesi"""
    print("="*70)
    print("YÖNTEM 6: Application Sekmesi")
    print("="*70)
    print("""
1. DevTools'da "Application" sekmesine gidin
2. Sol tarafta şunları kontrol edin:
   - Local Storage
   - Session Storage
   - Cookies
   
3. Bu alanlarda stream URL'leri saklanmış olabilir
4. Değerleri kontrol edin
    """)

def create_test_script():
    """Test scripti oluştur"""
    script_content = """
# Test scripti - Bulunan URL'leri test etmek için

import cv2

# Bulduğunuz URL'leri buraya ekleyin
test_urls = [
    "http://example.com/stream1",  # URL 1
    "http://example.com/stream2",  # URL 2
    # Daha fazla URL ekleyin
]

for url in test_urls:
    print("Test ediliyor: %s" % url)
    try:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            print("  ✓ BAŞARILI - Bu URL çalışıyor!")
            ret, frame = cap.read()
            if ret:
                print("  ✓ Frame okunabiliyor")
            cap.release()
        else:
            print("  ✗ BAŞARISIZ - Açılamadı")
    except Exception as e:
        print("  ✗ HATA: %s" % str(e))
    print()
"""
    
    with open('test_stream_urls.py', 'w') as f:
        f.write(script_content)
    
    print("\nTest scripti oluşturuldu: test_stream_urls.py")
    print("Bulduğunuz URL'leri bu dosyaya ekleyip test edebilirsiniz.")

def main():
    print("\n" + "="*70)
    print("KONYA BÜYÜKŞEHİR BELEDİYESİ STREAM URL BULMA KILAVUZU")
    print("="*70 + "\n")
    
    print("Network sekmesinde Media filtresinde bulamıyorsanız,")
    print("aşağıdaki alternatif yöntemleri deneyin:\n")
    
    method1_check_elements()
    print("\n")
    
    method2_console_commands()
    print("\n")
    
    method3_network_all_filters()
    print("\n")
    
    method4_page_source()
    print("\n")
    
    method5_network_monitor()
    print("\n")
    
    method6_application_storage()
    print("\n")
    
    print("="*70)
    print("ÖNEMLİ İPUÇLARI")
    print("="*70)
    print("""
1. Bazı siteler JavaScript ile dinamik yükler - kameraya TIKLADIKTAN SONRA
   Network sekmesini kontrol edin

2. XHR/Fetch filtresini mutlaka kontrol edin - çoğu modern site AJAX kullanır

3. Console'da hata mesajları varsa, bunlar bazen URL ipuçları içerir

4. Sayfa kaynağında (View Source) arama yaparken, JavaScript kodlarını
   da kontrol edin - URL'ler orada tanımlı olabilir

5. Network sekmesinde "Preserve log" mutlaka işaretli olsun

6. Sayfayı yeniledikten sonra bir kameraya tıklayın ve Network sekmesini
   tekrar kontrol edin
    """)
    
    create_test_script()
    
    print("\n" + "="*70)
    print("BULDUĞUNUZ URL'LERİ TEST ETME")
    print("="*70)
    print("""
Bulduğunuz URL'leri test etmek için:

1. test_stream_urls.py dosyasını açın
2. URL'leri ekleyin
3. Çalıştırın: python test_stream_urls.py

VEYA manuel test:
python -c "import cv2; cap = cv2.VideoCapture('URL_BURAYA'); print('OK' if cap.isOpened() else 'FAIL')"
    """)

if __name__ == '__main__':
    main()

