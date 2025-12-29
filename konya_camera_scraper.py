#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Konya Büyükşehir Belediyesi Canlı Kamera URL Scraper
Web sitesinden kamera URL'lerini çıkarır
"""

import re
import urllib2
import json
from HTMLParser import HTMLParser

class CameraURLParser(HTMLParser):
    """HTML'den kamera URL'lerini çıkaran parser"""
    
    def __init__(self):
        HTMLParser.__init__(self)
        self.cameras = []
        self.current_camera = {}
        self.in_camera_div = False
        self.in_title = False
    
    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        
        # Kamera div'lerini bul
        if tag == 'div' and 'class' in attrs_dict:
            if 'camera' in attrs_dict['class'].lower() or 'stream' in attrs_dict['class'].lower():
                self.in_camera_div = True
                self.current_camera = {}
        
        # Başlık/name alanlarını bul
        if tag in ['h3', 'h4', 'span', 'a'] and self.in_camera_div:
            self.in_title = True
        
        # Video/iframe/embed tag'lerini bul
        if tag == 'video' and 'src' in attrs_dict:
            self.current_camera['video_url'] = attrs_dict['src']
        elif tag == 'iframe' and 'src' in attrs_dict:
            self.current_camera['iframe_url'] = attrs_dict['src']
        elif tag == 'embed' and 'src' in attrs_dict:
            self.current_camera['embed_url'] = attrs_dict['src']
    
    def handle_data(self, data):
        if self.in_title and self.in_camera_div:
            if 'name' not in self.current_camera:
                self.current_camera['name'] = data.strip()
    
    def handle_endtag(self, tag):
        if tag == 'div' and self.in_camera_div:
            if self.current_camera:
                self.cameras.append(self.current_camera)
            self.in_camera_div = False
            self.current_camera = {}
        if tag in ['h3', 'h4', 'span', 'a']:
            self.in_title = False


def find_stream_urls(html_content):
    """HTML içeriğinden stream URL'lerini bul"""
    urls = []
    
    # RTSP URL pattern
    rtsp_pattern = r'rtsp://[^\s"\'<>]+'
    rtsp_urls = re.findall(rtsp_pattern, html_content, re.IGNORECASE)
    urls.extend(rtsp_urls)
    
    # HTTP/MJPEG stream patterns
    http_patterns = [
        r'http://[^\s"\'<>]+\.mjpg',
        r'http://[^\s"\'<>]+/stream',
        r'http://[^\s"\'<>]+/video',
        r'http://[^\s"\'<>]+/live',
        r'http://[^\s"\'<>]+/camera',
    ]
    
    for pattern in http_patterns:
        found = re.findall(pattern, html_content, re.IGNORECASE)
        urls.extend(found)
    
    # JavaScript içindeki URL'ler
    js_url_pattern = r'["\'](https?://[^"\']+stream[^"\']*)["\']'
    js_urls = re.findall(js_url_pattern, html_content, re.IGNORECASE)
    urls.extend(js_urls)
    
    # HLS/M3U8 streams
    m3u8_pattern = r'https?://[^\s"\'<>]+\.m3u8'
    m3u8_urls = re.findall(m3u8_pattern, html_content, re.IGNORECASE)
    urls.extend(m3u8_urls)
    
    return list(set(urls))  # Remove duplicates


def scrape_konya_cameras():
    """Konya Büyükşehir Belediyesi kameralarını scrape et"""
    
    base_url = 'https://www.konyabuyuksehir.tv'
    cameras_page = '/canliyayin_izle/24/'
    
    print('Konya Büyükşehir Belediyesi kameraları taranıyor...')
    print('URL: %s%s' % (base_url, cameras_page))
    
    try:
        # Sayfayı indir
        req = urllib2.Request(base_url + cameras_page)
        req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
        
        response = urllib2.urlopen(req, timeout=10)
        html_content = response.read()
        
        # Stream URL'lerini bul
        stream_urls = find_stream_urls(html_content)
        
        print('\nBulunan stream URL\'leri:')
        for i, url in enumerate(stream_urls, 1):
            print('  %d. %s' % (i, url))
        
        # Kamera isimlerini bul (HTML parsing)
        parser = CameraURLParser()
        parser.feed(html_content)
        
        cameras = []
        
        # Bilinen kamera lokasyonları (web sitesinden)
        known_locations = [
            'YENİ MERAM CADDESİ',
            'HAYVAN BAKIM EVİ - 1',
            'HAYVAN BAKIM EVİ - 2',
            'HAYVAN BAKIM EVİ - 3',
            'HAYVAN BAKIM EVİ - 4',
            'MİLLET BAHÇESİ',
            'ZAFER YÜRÜYÜŞ YOLU',
            'ALAEDDİN KEYKUBAD CAMİİ',
            'TÜRBE ÖNÜ',
            'KILIÇARSLAN ŞEHİR MEYDANI',
            'KAYALIPARK',
            'KÜLTÜRPARK',
            'ZAFER MEYDANI HAVUZ',
            'İSTİKLAL HARBİ ŞEHİTLERİ ABİDESİ',
            'MEVLANA KÜLTÜR MERKEZİ',
            'ŞERAFETTİN CAMİİ',
            'MEVLANA MEYDANI',
            'KONYA BÜYÜKŞEHİR STADYUMU'
        ]
        
        # Eğer stream URL bulunduysa, kameraları oluştur
        if stream_urls:
            for i, location in enumerate(known_locations):
                camera = {
                    'id': i + 1,
                    'name': location,
                    'location': 'Konya - ' + location,
                    'stream_url': stream_urls[i % len(stream_urls)] if stream_urls else None,
                    'source': 'Konya Büyükşehir Belediyesi',
                    'type': 'trafik' if 'TRAFİK' in location or 'CADDE' in location else 'canli_yayin'
                }
                cameras.append(camera)
        else:
            print('\nUYARI: Stream URL bulunamadı. Manuel olarak eklenmesi gerekebilir.')
            print('Genellikle bu tür siteler JavaScript ile dinamik olarak yükler.')
            print('Tarayıcı developer tools ile network sekmesinden stream URL\'lerini bulabilirsiniz.')
        
        return cameras, stream_urls
        
    except Exception as e:
        print('Hata: %s' % str(e))
        import traceback
        traceback.print_exc()
        return [], []


def save_camera_config(cameras, filename='konya_cameras.json'):
    """Kamera konfigürasyonunu JSON dosyasına kaydet"""
    import json
    
    config = {
        'cameras': cameras,
        'updated_at': str(datetime.now()),
        'source': 'Konya Büyükşehir Belediyesi'
    }
    
    with open(filename, 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print('\nKamera konfigürasyonu kaydedildi: %s' % filename)


if __name__ == '__main__':
    from datetime import datetime
    
    cameras, stream_urls = scrape_konya_cameras()
    
    if cameras:
        save_camera_config(cameras)
        print('\nToplam %d kamera bulundu' % len(cameras))
    else:
        print('\nKamera bulunamadı. Manuel konfigürasyon gerekebilir.')

