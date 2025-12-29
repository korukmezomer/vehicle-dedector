#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
TVKur HLS Stream Handler
HLS (m3u8) stream'lerini OpenCV ile işler
"""

import cv2
import re
import urllib2
import time

def find_m3u8_playlist(video_id):
    """TVKur video ID'den m3u8 playlist URL'ini bul"""
    
    # Olası playlist URL formatları
    base_urls = [
        'https://content.tvkur.com/l/{}/playlist.m3u8',
        'https://content.tvkur.com/l/{}/index.m3u8',
        'https://content.tvkur.com/l/{}/stream.m3u8',
        'https://player.tvkur.com/l/{}/playlist.m3u8',
        'https://player.tvkur.com/l/{}/index.m3u8',
        'https://player.tvkur.com/l/{}/stream.m3u8',
    ]
    
    for base_url in base_urls:
        url = base_url.format(video_id)
        try:
            # URL'nin var olup olmadığını kontrol et
            req = urllib2.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0')
            req.add_header('Referer', 'https://player.tvkur.com/')
            req.add_header('Origin', 'https://player.tvkur.com')
            
            response = urllib2.urlopen(req, timeout=5)
            content = response.read()
            
            # m3u8 dosyası mı kontrol et
            if content.startswith('#EXTM3U') or 'EXTM3U' in content:
                print('✓ Playlist bulundu: %s' % url)
                return url
        except:
            continue
    
    return None

def test_hls_stream(m3u8_url):
    """HLS stream'i test et"""
    print('HLS stream test ediliyor: %s' % m3u8_url)
    
    try:
        # OpenCV ile HLS stream açmayı dene
        cap = cv2.VideoCapture(m3u8_url)
        
        # Referer header ekle (bazı stream'ler için gerekli)
        # OpenCV bunu direkt desteklemez, bu yüzden FFmpeg backend kullan
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print('✗ OpenCV ile açılamadı')
            return False
        
        print('✓ Stream açıldı')
        
        # Birkaç frame okumayı dene
        frames_read = 0
        start_time = time.time()
        timeout = 10
        
        for i in range(30):
            ret, frame = cap.read()
            if ret:
                frames_read += 1
                if i == 0:
                    print('✓ İlk frame okundu (Boyut: %dx%d)' % (frame.shape[1], frame.shape[0]))
            else:
                break
            
            if time.time() - start_time > timeout:
                break
        
        cap.release()
        
        if frames_read > 0:
            print('✓ %d frame başarıyla okundu' % frames_read)
            print('✓ BAŞARILI - Stream çalışıyor!')
            return True
        else:
            print('✗ Frame okunamadı')
            return False
            
    except Exception as e:
        print('✗ HATA: %s' % str(e))
        return False

def get_tvkur_stream_url(video_id):
    """
    TVKur video ID'den stream URL'ini döndür
    
    Returns:
        m3u8_url: HLS playlist URL'i veya None
    """
    print('TVKur stream URL bulunuyor...')
    print('Video ID: %s' % video_id)
    
    # m3u8 playlist URL'ini bul
    m3u8_url = find_m3u8_playlist(video_id)
    
    if m3u8_url:
        return m3u8_url
    
    # Bulunamazsa, content.tvkur.com pattern'ini kullan
    # .ts dosyalarından pattern çıkar
    m3u8_url = 'https://content.tvkur.com/l/%s/playlist.m3u8' % video_id
    
    print('Varsayılan URL oluşturuldu: %s' % m3u8_url)
    return m3u8_url

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print('Kullanım: python tvkur_hls_handler.py <video_id>')
        print('\nÖrnek:')
        print('  python tvkur_hls_handler.py c77i6cfbb2nj4i0fr7s0')
        sys.exit(1)
    
    video_id = sys.argv[1]
    
    # Stream URL'ini bul
    stream_url = get_tvkur_stream_url(video_id)
    
    if stream_url:
        print('\nStream URL: %s' % stream_url)
        print('\nTest ediliyor...')
        if test_hls_stream(stream_url):
            print('\n✓ Bu URL kullanılabilir!')
            print('\nkonya_cameras.json dosyasına ekleyin:')
            print('  "stream_url": "%s"' % stream_url)
        else:
            print('\n✗ Stream açılamadı. FFmpeg backend gerekebilir.')
            print('\nAlternatif: FFmpeg ile HTTP stream\'e dönüştürün:')
            print('  ffmpeg -i "%s" -f mjpeg http://localhost:8080/video.mjpg' % stream_url)
    else:
        print('\n✗ Stream URL bulunamadı')

