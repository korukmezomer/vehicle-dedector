#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Multi-Camera Monitor
Birden fazla kamerayı aynı anda izler ve plakaları veritabanına kaydeder
"""

import sys
import json
import time
import threading
import traceback
from datetime import datetime
from live_mobese_monitor import LiveMOBESEMonitor, DatabaseManager

class MultiCameraMonitor:
    """Çoklu kamera monitörü"""
    
    def __init__(self, config_file='konya_cameras.json', db_config=None):
        """
        config_file: Kamera konfigürasyon dosyası (JSON)
        db_config: PostgreSQL veritabanı ayarları
        """
        # Load camera configuration
        with open(config_file, 'r') as f:
            self.config = json.load(f)
        
        self.cameras = self.config.get('cameras', [])
        
        # Database config
        if db_config is None:
            import os
            db_config = {
                'host': os.getenv('DB_HOST', 'localhost'),
                'port': int(os.getenv('DB_PORT', 5432)),
                'database': os.getenv('DB_NAME', 'alpr_db'),
                'user': os.getenv('DB_USER', 'postgres'),
                'password': os.getenv('DB_PASSWORD', 'postgres')
            }
        
        self.db_config = db_config
        
        # Monitor threads
        self.monitors = []
        self.threads = []
        self.running = False
    
    def start_all(self, frame_skip=10):
        """Tüm kameraları başlat"""
        print('\n' + '='*70)
        print('Çoklu Kamera Monitörü Başlatılıyor')
        print('='*70)
        print('Toplam Kamera: %d' % len(self.cameras))
        print('Frame Skip: %d' % frame_skip)
        print('='*70 + '\n')
        
        self.running = True
        
        for camera in self.cameras:
            if not camera.get('stream_url'):
                print('UYARI: %s için stream URL yok, atlanıyor' % camera.get('name', 'Bilinmeyen'))
                continue
            
            print('Kamera başlatılıyor: %s' % camera.get('name'))
            print('  Konum: %s' % camera.get('location'))
            print('  Stream: %s' % camera.get('stream_url'))
            
            try:
                monitor = LiveMOBESEMonitor(
                    video_source=camera['stream_url'],
                    db_config=self.db_config,
                    location=camera.get('location', camera.get('name')),
                    frame_skip=frame_skip
                )
                
                # Thread oluştur
                thread = threading.Thread(
                    target=monitor.run,
                    name='Camera-%s' % camera.get('id'),
                    daemon=True
                )
                
                self.monitors.append(monitor)
                self.threads.append(thread)
                thread.start()
                
                print('  ✓ Başlatıldı\n')
                
                # Her kamera arasında kısa bir gecikme
                time.sleep(2)
                
            except Exception as e:
                print('  ✗ Hata: %s\n' % str(e))
                traceback.print_exc()
        
        print('\n' + '='*70)
        print('Tüm kameralar başlatıldı. İzleme devam ediyor...')
        print('Durdurmak için Ctrl+C basın')
        print('='*70 + '\n')
        
        # Ana thread'i çalışır tut
        try:
            while self.running:
                time.sleep(1)
                
                # Her 5 dakikada bir özet göster
                # (Bu kısım monitor içinde zaten yapılıyor)
                
        except KeyboardInterrupt:
            print('\n\nDurduruluyor...')
            self.stop_all()
    
    def stop_all(self):
        """Tüm monitörleri durdur"""
        print('Tüm kameralar durduruluyor...')
        self.running = False
        
        for monitor in self.monitors:
            monitor.running = False
        
        # Thread'lerin bitmesini bekle
        for thread in self.threads:
            thread.join(timeout=5)
        
        print('Tüm kameralar durduruldu.')


def create_manual_config():
    """Manuel kamera konfigürasyonu oluştur"""
    # Konya Büyükşehir Belediyesi kameraları için örnek konfigürasyon
    # Gerçek stream URL'leri tarayıcı developer tools ile bulunmalı
    
    cameras = [
        {
            'id': 1,
            'name': 'YENİ MERAM CADDESİ',
            'location': 'Konya - Yeni Meram Caddesi',
            'stream_url': 'rtsp://example.com/stream1',  # Gerçek URL ile değiştirilmeli
            'source': 'Konya Büyükşehir Belediyesi',
            'type': 'trafik'
        },
        {
            'id': 2,
            'name': 'KILIÇARSLAN ŞEHİR MEYDANI',
            'location': 'Konya - Kılıçarslan Şehir Meydanı',
            'stream_url': 'rtsp://example.com/stream2',  # Gerçek URL ile değiştirilmeli
            'source': 'Konya Büyükşehir Belediyesi',
            'type': 'canli_yayin'
        },
        # Daha fazla kamera eklenebilir
    ]
    
    config = {
        'cameras': cameras,
        'updated_at': str(datetime.now()),
        'source': 'Konya Büyükşehir Belediyesi',
        'note': 'Stream URL\'leri tarayıcı developer tools ile bulunmalı'
    }
    
    with open('konya_cameras.json', 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print('Manuel konfigürasyon dosyası oluşturuldu: konya_cameras.json')
    print('Lütfen stream URL\'lerini gerçek değerlerle güncelleyin.')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--create-config':
        create_manual_config()
        sys.exit(0)
    
    config_file = sys.argv[1] if len(sys.argv) > 1 else 'konya_cameras.json'
    frame_skip = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    # Check if config file exists
    import os
    if not os.path.exists(config_file):
        print('Konfigürasyon dosyası bulunamadı: %s' % config_file)
        print('\nManuel konfigürasyon oluşturmak için:')
        print('  python multi_camera_monitor.py --create-config')
        sys.exit(1)
    
    # Start monitoring
    monitor = MultiCameraMonitor(config_file)
    monitor.start_all(frame_skip=frame_skip)

