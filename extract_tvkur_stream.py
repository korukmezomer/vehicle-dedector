#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
TVKur Player Stream URL Extractor
player.tvkur.com player'ından gerçek stream URL'ini çıkarır
"""

import sys
import re
import urllib2
import json
from urlparse import urlparse, parse_qs

def extract_video_id_from_url(url):
    """URL'den video_id'yi çıkar"""
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    
    video_id = params.get('video_id', [None])[0]
    workspace_id = params.get('workspace_id', [None])[0]
    
    return video_id, workspace_id

def method1_direct_api():
    """Yöntem 1: TVKur API'den direkt stream URL'i al"""
    print("="*70)
    print("YÖNTEM 1: TVKur API")
    print("="*70)
    print("""
Player URL'inden video_id'yi çıkarıp API'ye istek atın:

1. Player URL'iniz:
   https://player.tvkur.com/e?video_id=c77i6cfbb2nj4i0fr7s0&workspace_id=...

2. Video ID: c77i6cfbb2nj4i0fr7s0

3. API endpoint'lerini deneyin:
   - https://api.tvkur.com/video/{video_id}/stream
   - https://player.tvkur.com/api/video/{video_id}
   - https://player.tvkur.com/l/{video_id}/stream.m3u8
   - https://player.tvkur.com/l/{video_id}/playlist.m3u8

4. Browser'da şu URL'leri deneyin:
   https://player.tvkur.com/l/c77i6cfbb2nj4i0fr7s0
   https://player.tvkur.com/l/c77i6cfbb2nj4i0fr7s0/stream.m3u8
   https://player.tvkur.com/l/c77i6cfbb2nj4i0fr7s0/playlist.m3u8
    """)

def method2_player_page():
    """Yöntem 2: Player sayfasını analiz et"""
    print("="*70)
    print("YÖNTEM 2: Player Sayfası Analizi")
    print("="*70)
    print("""
1. Bu URL'yi browser'da açın:
   https://player.tvkur.com/l/c77i6cfbb2nj4i0fr7s0

2. F12 → Network sekmesi → "Preserve log" işaretleyin

3. Sayfayı yenileyin (F5)

4. Şu filtreleri kontrol edin:
   - Media (m3u8, mp4, ts dosyaları)
   - XHR/Fetch (API istekleri)
   - All (tüm istekler)

5. Arama kutusuna yazın:
   - m3u8
   - stream
   - video
   - playlist

6. Bulunan URL'leri kopyalayın
    """)

def method3_console_commands():
    """Yöntem 3: Console komutları"""
    print("="*70)
    print("YÖNTEM 3: Console Komutları")
    print("="*70)
    print("""
Player sayfasını açın (https://player.tvkur.com/l/c77i6cfbb2nj4i0fr7s0)
Console sekmesine gidin ve şu komutları deneyin:

// 1. Video elementlerini bul
document.querySelectorAll('video')

// 2. Video src'lerini göster
Array.from(document.querySelectorAll('video')).forEach(v => {
    console.log('Video src:', v.src);
    console.log('Video currentSrc:', v.currentSrc);
    console.log('Video poster:', v.poster);
});

// 3. JavaScript değişkenlerinde stream URL'lerini ara
Object.keys(window).filter(k => k.includes('stream') || k.includes('video')).forEach(k => {
    console.log(k, window[k]);
});

// 4. Network isteklerini kontrol et
performance.getEntriesByType('resource').filter(r => 
    r.name.includes('m3u8') || 
    r.name.includes('stream') || 
    r.name.includes('playlist') ||
    r.name.includes('.ts')
).forEach(r => console.log('Resource:', r.name));

// 5. HLS.js veya video.js player varsa
if(window.Hls) {
    console.log('HLS.js bulundu');
    // HLS instance'ını bul
    Object.keys(window).filter(k => window[k] && window[k].constructor && 
        window[k].constructor.name === 'Hls').forEach(k => {
        console.log('HLS instance:', k, window[k].url);
    });
}
    """)

def method4_direct_stream_urls():
    """Yöntem 4: Direkt stream URL formatları"""
    video_id = "c77i6cfbb2nj4i0fr7s0"
    
    print("="*70)
    print("YÖNTEM 4: Direkt Stream URL Formatları")
    print("="*70)
    print("""
Aşağıdaki URL formatlarını browser'da veya test scripti ile deneyin:

HLS (m3u8) Formatları:
""")
    
    urls = [
        f"https://player.tvkur.com/l/{video_id}/stream.m3u8",
        f"https://player.tvkur.com/l/{video_id}/playlist.m3u8",
        f"https://player.tvkur.com/l/{video_id}/index.m3u8",
        f"https://player.tvkur.com/hls/{video_id}/stream.m3u8",
        f"https://player.tvkur.com/video/{video_id}/stream.m3u8",
        f"https://cdn.tvkur.com/{video_id}/stream.m3u8",
        f"https://stream.tvkur.com/{video_id}/stream.m3u8",
    ]
    
    for url in urls:
        print(f"  - {url}")
    
    print("""
MP4 Formatları:
""")
    
    mp4_urls = [
        f"https://player.tvkur.com/l/{video_id}/stream.mp4",
        f"https://player.tvkur.com/video/{video_id}/stream.mp4",
        f"https://cdn.tvkur.com/{video_id}/stream.mp4",
    ]
    
    for url in mp4_urls:
        print(f"  - {url}")
    
    print("""
RTMP Formatları:
""")
    
    rtmp_urls = [
        f"rtmp://player.tvkur.com/live/{video_id}",
        f"rtmp://stream.tvkur.com/{video_id}",
    ]
    
    for url in rtmp_urls:
        print(f"  - {url}")

def create_test_script(video_id):
    """Test scripti oluştur"""
    script_content = f'''#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
TVKur Stream URL Test Script
Video ID: {video_id}
"""

import cv2
import sys

video_id = "{video_id}"

# Test edilecek URL formatları
test_urls = [
    # HLS (m3u8) - En yaygın
    f"https://player.tvkur.com/l/{{video_id}}/stream.m3u8",
    f"https://player.tvkur.com/l/{{video_id}}/playlist.m3u8",
    f"https://player.tvkur.com/l/{{video_id}}/index.m3u8",
    f"https://player.tvkur.com/hls/{{video_id}}/stream.m3u8",
    f"https://player.tvkur.com/video/{{video_id}}/stream.m3u8",
    f"https://cdn.tvkur.com/{{video_id}}/stream.m3u8",
    
    # MP4
    f"https://player.tvkur.com/l/{{video_id}}/stream.mp4",
    f"https://player.tvkur.com/video/{{video_id}}/stream.mp4",
    
    # RTSP (nadir)
    f"rtsp://player.tvkur.com/live/{{video_id}}",
]

print("TVKur Stream URL Test")
print("="*60)
print(f"Video ID: {{video_id}}\\n")

working_urls = []

for url in test_urls:
    print(f"Test: {{url}}")
    try:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"  ✓ BAŞARILI! Frame okundu ({{frame.shape[1]}}x{{frame.shape[0]}})")
                working_urls.append(url)
            else:
                print(f"  ✗ Açıldı ama frame okunamadı")
            cap.release()
        else:
            print(f"  ✗ Açılamadı")
    except Exception as e:
        print(f"  ✗ HATA: {{str(e)}}")
    print()

if working_urls:
    print("="*60)
    print("ÇALIŞAN URL'LER:")
    for url in working_urls:
        print(f"  ✓ {{url}}")
else:
    print("="*60)
    print("Hiçbir URL çalışmadı.")
    print("Player sayfasını açıp Network sekmesinden gerçek URL'i bulun.")
'''
    
    filename = f'test_tvkur_{video_id}.py'
    with open(filename, 'w') as f:
        f.write(script_content)
    
    print(f"\nTest scripti oluşturuldu: {filename}")
    print(f"Çalıştırmak için: python {filename}")

def main():
    if len(sys.argv) < 2:
        print("Kullanım: python extract_tvkur_stream.py <player_url>")
        print("\nÖrnek:")
        print("  python extract_tvkur_stream.py 'https://player.tvkur.com/e?video_id=c77i6cfbb2nj4i0fr7s0&...'")
        sys.exit(1)
    
    player_url = sys.argv[1]
    
    print("\n" + "="*70)
    print("TVKUR PLAYER STREAM URL ÇIKARMA")
    print("="*70 + "\n")
    
    # Video ID'yi çıkar
    video_id, workspace_id = extract_video_id_from_url(player_url)
    
    if not video_id:
        print("HATA: Video ID bulunamadı!")
        print("URL formatı: https://player.tvkur.com/e?video_id=XXXXX&...")
        sys.exit(1)
    
    print(f"Video ID: {video_id}")
    if workspace_id:
        print(f"Workspace ID: {workspace_id}")
    print()
    
    # Yöntemleri göster
    method1_direct_api()
    print()
    
    method2_player_page()
    print()
    
    method3_console_commands()
    print()
    
    method4_direct_stream_urls()
    print()
    
    # Test scripti oluştur
    create_test_script(video_id)
    
    print("\n" + "="*70)
    print("ÖNERİLEN ADIMLAR")
    print("="*70)
    print("""
1. Bu URL'yi browser'da açın:
   https://player.tvkur.com/l/{video_id}

2. F12 → Network sekmesi → "Preserve log" işaretleyin

3. Sayfayı yenileyin (F5)

4. Media filtresini seçin veya "m3u8" ara

5. Bulunan .m3u8 dosyasının URL'ini kopyalayın

6. Test scriptini çalıştırın:
   python test_tvkur_{video_id}.py

7. Çalışan URL'yi konya_cameras.json dosyasına ekleyin
    """.format(video_id=video_id))

if __name__ == '__main__':
    main()

