#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Live MOBESE Monitor
Sürekli video akışından plaka tespiti yapar ve PostgreSQL'e kaydeder
"""

import sys
import os

# macOS için Qt sorununu önle (OpenCV GUI için)
os.environ['QT_QPA_PLATFORM'] = 'cocoa'

import cv2
import numpy as np
import time
import traceback
import tempfile
from datetime import datetime, timedelta
try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False
    print('UYARI: psycopg2 bulunamadı. Yüklemek için: pip install psycopg2-binary')
import threading
try:
    import queue  # Python 3
except ImportError:
    import Queue as queue  # Python 2.7

# Import ALPR processor - try optimized first, fallback to inline
try:
    from video_processing_optimized import ALPRProcessor
except ImportError:
    # Fallback: Create processor inline
    import darknet.python.darknet as dn
    from darknet.python.darknet import detect
    from src.label import Label
    from src.utils import crop_region, im2single, nms
    from src.keras_utils import load_model, detect_lp
    from src.drawing_utils import draw_label, draw_losangle, write2img
    from src.label import dknet_label_conversion
    
    class ALPRProcessor:
        def __init__(self):
            print('Modeller yükleniyor...')
            vehicle_weights = 'data/vehicle-detector/yolo-voc.weights'
            vehicle_netcfg = 'data/vehicle-detector/yolo-voc.cfg'
            vehicle_dataset = 'data/vehicle-detector/voc.data'
            self.vehicle_net = dn.load_net(vehicle_netcfg, vehicle_weights, 0)
            self.vehicle_meta = dn.load_meta(vehicle_dataset)
            lp_model_path = 'data/lp-detector/wpod-net_update1.h5'
            self.wpod_net = load_model(lp_model_path)
            ocr_weights = 'data/ocr/ocr-net.weights'
            ocr_netcfg = 'data/ocr/ocr-net.cfg'
            ocr_dataset = 'data/ocr/ocr-net.data'
            self.ocr_net = dn.load_net(ocr_netcfg, ocr_weights, 0)
            self.ocr_meta = dn.load_meta(ocr_dataset)
            self.vehicle_threshold = 0.5
            self.lp_threshold = 0.5
            self.ocr_threshold = 0.4
        
        def process_frame(self, frame):
            # Simplified processing - same as optimized version
            output_frame = frame.copy()
            all_plates = []
            vehicle_count = 0
            plate_count = 0
            
            temp_path = tempfile.mktemp(suffix='.jpg')
            cv2.imwrite(temp_path, frame)
            R, _ = detect(self.vehicle_net, self.vehicle_meta, temp_path, thresh=self.vehicle_threshold)
            R = [r for r in R if r[0] in ['car', 'bus']]
            os.remove(temp_path)
            
            if len(R) == 0:
                return output_frame, [], 0, 0
            
            vehicle_count = len(R)
            WH = np.array(frame.shape[1::-1], dtype=float)
            
            for i, r in enumerate(R):
                cx, cy, w, h = (np.array(r[2]) / np.concatenate((WH, WH))).tolist()
                tl = np.array([cx - w/2., cy - h/2.])
                br = np.array([cx + w/2., cy + h/2.])
                lcar = Label(0, tl, br)
                draw_label(output_frame, lcar, color=(0, 255, 255), thickness=3)
                
                Ivehicle = crop_region(frame, lcar)
                if Ivehicle.dtype != np.uint8:
                    Ivehicle = (Ivehicle * 255).astype(np.uint8)
                if len(Ivehicle.shape) == 2:
                    Ivehicle = cv2.cvtColor(Ivehicle, cv2.COLOR_GRAY2BGR)
                
                ratio = float(max(Ivehicle.shape[:2])) / min(Ivehicle.shape[:2])
                side = int(ratio * 288.)
                bound_dim = min(side + (side % (2**4)), 608)
                
                Llp, LlpImgs, _ = detect_lp(self.wpod_net, im2single(Ivehicle), bound_dim, 2**4, (240, 80), self.lp_threshold)
                
                if len(LlpImgs) > 0:
                    Ilp = LlpImgs[0]
                    Ilp = cv2.cvtColor(Ilp, cv2.COLOR_BGR2GRAY)
                    Ilp = cv2.cvtColor(Ilp, cv2.COLOR_GRAY2BGR)
                    
                    temp_lp = tempfile.mktemp(suffix='.png')
                    cv2.imwrite(temp_lp, (Ilp * 255).astype(np.uint8))
                    R_ocr, (w_ocr, h_ocr) = detect(self.ocr_net, self.ocr_meta, temp_lp, thresh=self.ocr_threshold, nms=None)
                    os.remove(temp_lp)
                    
                    if len(R_ocr) > 0:
                        L_ocr = dknet_label_conversion(R_ocr, w_ocr, h_ocr)
                        L_ocr = nms(L_ocr, 0.45)
                        L_ocr.sort(key=lambda x: x.tl()[0])
                        lp_str = ''.join([chr(l.cl()) for l in L_ocr])
                        
                        if lp_str:
                            all_plates.append(lp_str)
                            plate_count += 1
                            lp_pts = Llp[0].pts * lcar.wh().reshape((2, 1)) + lcar.tl().reshape((2, 1))
                            ptspx = lp_pts * np.array(frame.shape[1::-1], dtype=float).reshape((2, 1))
                            draw_losangle(output_frame, ptspx, (0, 0, 255), 3)
                            llp = Label(0, tl=lp_pts.min(1), br=lp_pts.max(1))
                            
                            # Plaka yazısını daha büyük ve belirgin göster
                            # write2img yerine daha büyük font ile yaz
                            wh_img = np.array(output_frame.shape[1::-1])
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 1.2  # Daha büyük font
                            thickness = 3
                            
                            # Plaka yazısının pozisyonu (araç kutusunun üstüne)
                            text_pos = (lcar.tl() * wh_img).astype(int)
                            text_pos[1] = max(30, text_pos[1] - 10)  # Biraz yukarı
                            
                            # Arka plan kutusu
                            (text_width, text_height), baseline = cv2.getTextSize(lp_str, font, font_scale, thickness)
                            cv2.rectangle(output_frame,
                                         (text_pos[0] - 5, text_pos[1] - text_height - 5),
                                         (text_pos[0] + text_width + 5, text_pos[1] + baseline + 5),
                                         (0, 255, 0), -1)  # Yeşil arka plan
                            
                            # Plaka yazısı
                            cv2.putText(output_frame, lp_str, tuple(text_pos),
                                       font, font_scale, (0, 0, 0), thickness)  # Siyah yazı
            
            return output_frame, all_plates, vehicle_count, plate_count


class DatabaseManager:
    """PostgreSQL veritabanı yöneticisi"""
    
    def __init__(self, db_config):
        """
        db_config: {
            'host': 'localhost',
            'port': 5432,
            'database': 'alpr_db',
            'user': 'postgres',
            'password': 'password'
        }
        """
        self.db_config = db_config
        self.conn = None
        self.enabled = PSYCOPG2_AVAILABLE
        
        if not self.enabled:
            print('⚠️  psycopg2 bulunamadı. Veritabanı kayıtları devre dışı.')
            print('   Plakalar sadece konsola yazdırılacak.')
            print('   Veritabanı kullanmak için: pip install psycopg2==2.7.7')
        else:
            self.connect()
    
    def connect(self):
        """Veritabanına bağlan"""
        if not self.enabled:
            return
        try:
            self.conn = psycopg2.connect(**self.db_config)
            print('✓ PostgreSQL veritabanına bağlandı')
        except Exception as e:
            print('✗ Veritabanı bağlantı hatası: %s' % str(e))
            print('⚠️  Veritabanı olmadan devam ediliyor (sadece konsola yazdırılacak)')
            self.enabled = False
    
    def reconnect(self):
        """Yeniden bağlan"""
        try:
            if self.conn:
                self.conn.close()
        except:
            pass
        self.connect()
    
    def save_plate(self, plate_number, vehicle_count=1, video_source='', 
                   frame_number=0, confidence_score=0.0, image_path='', location=''):
        """Plaka kaydını veritabanına kaydet"""
        try:
            if not self.conn or self.conn.closed:
                self.reconnect()
            
            cursor = self.conn.cursor()
            
            # Son görülme zamanını kontrol et (duplicate detection)
            cursor.execute("""
                SELECT detection_time 
                FROM license_plates 
                WHERE plate_number = %s 
                ORDER BY detection_time DESC 
                LIMIT 1
            """, (plate_number,))
            
            last_seen = cursor.fetchone()
            time_since_last = 0
            
            if last_seen:
                time_diff = datetime.now() - last_seen[0]
                time_since_last = int(time_diff.total_seconds())
                
                # Eğer son 30 saniye içinde görüldüyse kaydetme (duplicate)
                if time_since_last < 30:
                    cursor.close()
                    return False, time_since_last
            
            # Yeni kayıt ekle
            cursor.execute("""
                INSERT INTO license_plates 
                (plate_number, vehicle_count, detection_time, video_source, 
                 frame_number, confidence_score, image_path, location)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                plate_number,
                vehicle_count,
                datetime.now(),
                video_source,
                frame_number,
                confidence_score,
                image_path,
                location
            ))
            
            plate_id = cursor.fetchone()[0]
            
            # Plaka geçmişine ekle
            cursor.execute("""
                INSERT INTO plate_history 
                (plate_number, detection_time, video_source, time_since_last_seen)
                VALUES (%s, %s, %s, %s)
            """, (
                plate_number,
                datetime.now(),
                video_source,
                time_since_last
            ))
            
            self.conn.commit()
            cursor.close()
            
            return True, time_since_last
            
        except Exception as e:
            print('Veritabanı kayıt hatası: %s' % str(e))
            try:
                self.conn.rollback()
            except:
                pass
            # Bağlantıyı yeniden dene
            try:
                self.reconnect()
            except:
                pass
            return False, 0
    
    def update_plate(self, plate_number, vehicle_count=1, video_source='',
                   frame_number=0, confidence_score=0.0, location=''):
        """Plaka kaydını güncelle"""
        try:
            if not self.conn or self.conn.closed:
                self.reconnect()

            cursor = self.conn.cursor()

            # Mevcut kaydı güncelle
            cursor.execute("""
                UPDATE license_plates
                SET vehicle_count = %s, detection_time = %s, video_source = %s, 
                    frame_number = %s, confidence_score = %s, location = %s
                WHERE plate_number = %s
            """, (
                vehicle_count,
                datetime.now(),
                video_source,
                frame_number,
                confidence_score,
                location,
                plate_number
            ))

            self.conn.commit()
            cursor.close()

            return True

        except Exception as e:
            print('Veritabanı güncelleme hatası: %s' % str(e))
            try:
                self.conn.rollback()
            except:
                pass
            # Bağlantıyı yeniden dene
            try:
                self.reconnect()
            except:
                pass
            return False

    def get_plate(self, plate_number):
        """Plaka bilgilerini getir"""
        try:
            if not self.conn or self.conn.closed:
                self.reconnect()

            cursor = self.conn.cursor(cursor_factory=RealDictCursor)

            cursor.execute("""
                SELECT 
                    plate_number,
                    vehicle_count,
                    detection_time,
                    video_source,
                    frame_number,
                    confidence_score,
                    image_path,
                    location
                FROM license_plates
                WHERE plate_number = %s
            """, (plate_number,))

            result = cursor.fetchone()
            cursor.close()

            return dict(result) if result else None

        except Exception as e:
            print('Plaka bilgisi alma hatası: %s' % str(e))
            return None

    def get_today_stats(self):
        """Bugünkü istatistikleri getir"""
        if not self.enabled:
            return {'unique_plates': 0, 'total_detections': 0, 'active_sources': 0}
        
        try:
            if not self.conn or self.conn.closed:
                self.reconnect()
            
            cursor = self.conn.cursor(cursor_factory=RealDictCursor)
            
            cursor.execute("""
                SELECT 
                    COUNT(DISTINCT plate_number) as unique_plates,
                    COUNT(*) as total_detections,
                    COUNT(DISTINCT video_source) as active_sources
                FROM license_plates
                WHERE DATE(detection_time) = CURRENT_DATE
            """)
            
            result = cursor.fetchone()
            cursor.close()
            
            return dict(result) if result else {}
            
        except Exception as e:
            print('İstatistik hatası: %s' % str(e))
            return {}
    
    def get_recent_plates(self, hours=24, limit=100):
        """Son N saatteki plakaları getir"""
        try:
            if not self.conn or self.conn.closed:
                self.reconnect()
            
            cursor = self.conn.cursor(cursor_factory=RealDictCursor)
            
            cursor.execute("""
                SELECT 
                    plate_number,
                    detection_time,
                    video_source,
                    location
                FROM license_plates
                WHERE detection_time >= NOW() - INTERVAL '%s hours'
                ORDER BY detection_time DESC
                LIMIT %s
            """, (hours, limit))
            
            results = cursor.fetchall()
            cursor.close()
            
            return [dict(row) for row in results]
            
        except Exception as e:
            print('Plaka listesi hatası: %s' % str(e))
            return []
    
    def close(self):
        """Bağlantıyı kapat"""
        if not self.enabled:
            return
        try:
            if self.conn:
                self.conn.close()
        except:
            pass


class LiveMOBESEMonitor:
    """Canlı MOBESE video akışı monitörü"""
    
    def __init__(self, video_source, db_config, location='', frame_skip=10):
        """
        video_source: RTSP URL, HTTP stream URL, veya video dosyası yolu
        db_config: PostgreSQL veritabanı ayarları
        location: Konum bilgisi
        frame_skip: Her N frame'i işle
        """
        self.video_source = video_source
        self.location = location
        self.frame_skip = frame_skip
        self.running = False
        self.frame_count = 0
        
        # ALPR Processor
        print('ALPR işlemcisi başlatılıyor...')
        self.processor = ALPRProcessor()
        
        # Database Manager
        if db_config:
            print('Veritabanı bağlantısı kuruluyor...')
            try:
                self.db = DatabaseManager(db_config)
            except Exception as e:
                print('⚠️  Veritabanı başlatılamadı: %s' % str(e))
                print('   Sadece konsola yazdırılacak.')
                self.db = None
        else:
            print('⚠️  Veritabanı konfigürasyonu yok. Sadece konsola yazdırılacak.')
            self.db = None
        
        # Queue for async processing
        # Python 2.7 compatibility
        try:
            self.plate_queue = queue.Queue()
        except AttributeError:
            # Fallback for Python 2.7
            import Queue
            self.plate_queue = Queue.Queue()
        self.db_thread = None
    
    def start_db_worker(self):
        """Veritabanı kayıt işlemlerini ayrı thread'de çalıştır"""
        def db_worker():
            while self.running:
                try:
                    # Queue'dan plaka verilerini al
                    plate_data = self.plate_queue.get(timeout=1)
                    if plate_data is None:
                        continue

                    # Veritabanı varsa kaydet, yoksa sadece konsola yazdır
                    if self.db:
                        # Aynı plaka için mevcut bir kayıt var mı kontrol et
                        existing_plate = self.db.get_plate(plate_data['plate_number'])
                        if existing_plate:
                            # Eğer mevcut kaydın doğruluk oranı daha düşükse, güncelle
                            if plate_data.get('confidence', 0.0) > existing_plate['confidence']:
                                success, time_since = self.db.update_plate(
                                    plate_number=plate_data['plate_number'],
                                    vehicle_count=plate_data.get('vehicle_count', 1),
                                    video_source=self.video_source,
                                    frame_number=plate_data.get('frame_number', 0),
                                    confidence_score=plate_data.get('confidence', 0.0),
                                    location=self.location
                                )
                            else:
                                success = False
                        else:
                            # Yeni bir kayıt ekle
                            success, time_since = self.db.save_plate(
                                plate_number=plate_data['plate_number'],
                                vehicle_count=plate_data.get('vehicle_count', 1),
                                video_source=self.video_source,
                                frame_number=plate_data.get('frame_number', 0),
                                confidence_score=plate_data.get('confidence', 0.0),
                                location=self.location
                            )

                        if success and self.db.enabled:
                            print('[%s] ✓ Plaka kaydedildi: %s (Son görülme: %ds önce)' % (
                                datetime.now().strftime('%H:%M:%S'),
                                plate_data['plate_number'],
                                time_since
                            ))
                        elif not success and self.db.enabled:
                            print('[%s] ⏭  Plaka atlandı (duplicate veya düşük doğruluk): %s' % (
                                datetime.now().strftime('%H:%M:%S'),
                                plate_data['plate_number']
                            ))
                    else:
                        # Veritabanı yok, sadece konsola yazdır
                        print('[%s] 🔍 Plaka tespit edildi: %s (Konum: %s)' % (
                            datetime.now().strftime('%H:%M:%S'),
                            plate_data['plate_number'],
                            self.location
                        ))

                    self.plate_queue.task_done()
                except queue.Empty:
                    continue
                except Exception as e:
                    print('DB worker hatası: %s' % str(e))
        
        # Python 2.7 uyumluluğu
        self.db_thread = threading.Thread(target=db_worker)
        try:
            self.db_thread.daemon = True  # Python 3
        except AttributeError:
            self.db_thread.setDaemon(True)  # Python 2.7
        self.db_thread.start()
    
    def process_frame(self, frame):
        """Bir frame'i işle ve plakaları bul"""
        try:
            output_frame, plates, vehicle_count, plate_count = self.processor.process_frame(frame)
            
            # Bulunan plakaları queue'ya ekle
            for plate in plates:
                if plate and len(plate.strip()) > 0:
                    self.plate_queue.put({
                        'plate_number': plate.strip(),
                        'vehicle_count': vehicle_count,
                        'frame_number': self.frame_count,
                        'confidence': 0.8  # Varsayılan confidence
                    })
            
            return output_frame, plates, vehicle_count, plate_count
            
        except Exception as e:
            print('Frame işleme hatası: %s' % str(e))
            return frame, [], 0, 0
    
    def run(self):
        """Ana döngü - video akışını oku ve işle"""
        print('\n' + '='*60)
        print('Canlı MOBESE Monitörü Başlatılıyor')
        print('='*60)
        print('Video Kaynağı: %s' % self.video_source)
        print('Konum: %s' % self.location)
        print('Frame Skip: %d' % self.frame_skip)
        print('='*60 + '\n')
        
        # Video capture
        # HLS stream'ler için özel ayarlar
        cap = None
        if '.m3u8' in self.video_source or 'tvkur.com' in self.video_source:
            print('HLS stream açılıyor...')
            # Önce FFmpeg backend ile dene
            cap = cv2.VideoCapture(self.video_source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer'ı küçük tut
            
            # Bir frame okumayı dene
            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                print('⚠️  FFmpeg backend ile açılamadı, varsayılan backend deneniyor...')
                cap.release()
                cap = cv2.VideoCapture(self.video_source)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            print('✗ Video akışı açılamadı: %s' % self.video_source)
            print('')
            print('🔧 Çözüm önerileri:')
            print('  1. FFmpeg yüklü mü kontrol edin: brew install ffmpeg')
            print('  2. Stream URL\'ini browser\'da test edin')
            print('  3. Alternatif: FFmpeg ile HTTP stream\'e dönüştürün:')
            print('     ffmpeg -i "%s" -f mjpeg http://localhost:8080/video.mjpg' % self.video_source)
            print('     Sonra: python live_mobese_monitor.py http://localhost:8080/video.mjpg ...')
            return
        
        # Stream özelliklerini göster
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print('✓ Video akışı açıldı')
        print('  Çözünürlük: %dx%d' % (width, height))
        print('  FPS: %.2f' % fps)
        print('')
        
        self.running = True
        self.start_db_worker()
        
        # Görselleştirme pencereleri
        # macOS için Cocoa backend kullan (Qt yerine)
        try:
            # OpenCV backend kontrolü
            backend = cv2.getBuildInformation()
            if 'Cocoa' in backend or 'macOS' in backend:
                # Cocoa backend mevcut
                pass
        except:
            pass
        
        # Pencere oluşturma - macOS için Cocoa backend
        try:
            cv2.namedWindow('Orijinal Video', cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.namedWindow('Plaka Tanima - Canli', cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        except:
            # Fallback: Basit pencere
            cv2.namedWindow('Orijinal Video', cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow('Plaka Tanima - Canli', cv2.WINDOW_AUTOSIZE)
        
        # Pencere boyutlarını ayarla (ekran boyutuna göre)
        screen_width = 1920  # Varsayılan, gerçek değer alınabilir
        screen_height = 1080
        
        # İki pencereyi yan yana yerleştir
        window_width = int(screen_width / 2)
        window_height = int(screen_height * 0.8)
        
        cv2.resizeWindow('Orijinal Video', window_width, window_height)
        cv2.resizeWindow('Plaka Tanima - Canli', window_width, window_height)
        cv2.moveWindow('Orijinal Video', 0, 0)
        cv2.moveWindow('Plaka Tanima - Canli', window_width, 0)
        
        print('📺 Görselleştirme pencereleri açıldı')
        print('   Sol: Orijinal Video')
        print('   Sağ: Plaka Tanima - Canli')
        print('   Durdurmak için: Q tuşuna basın veya pencereyi kapatın')
        print('')
        
        # İstatistikler
        total_plates_detected = 0
        total_vehicles_detected = 0
        start_time = time.time()
        last_stats_time = start_time
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print('Video akışı kesildi, yeniden bağlanılıyor...')
                    time.sleep(5)
                    cap.release()
                    if '.m3u8' in self.video_source or 'tvkur.com' in self.video_source:
                        cap = cv2.VideoCapture(self.video_source, cv2.CAP_FFMPEG)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    else:
                        cap = cv2.VideoCapture(self.video_source)
                    continue
                
                # Orijinal frame'i göster (her frame)
                original_display = cv2.resize(frame, (window_width, window_height))
                cv2.imshow('Orijinal Video', original_display)
                
                # Frame skip
                if self.frame_count % self.frame_skip != 0:
                    self.frame_count += 1
                    # Q tuşu kontrolü
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue
                
                # Process frame
                output_frame, plates, vehicle_count, plate_count = self.process_frame(frame)
                
                # İşlenmiş frame'i göster
                processed_display = cv2.resize(output_frame, (window_width, window_height))
                
                # İstatistikleri frame üzerine yaz
                stats_text = [
                    'Araclar: %d' % vehicle_count,
                    'Plakalar: %d' % plate_count,
                    'Toplam: %d' % total_plates_detected,
                    'FPS: %.1f' % (self.frame_count / (time.time() - start_time) if (time.time() - start_time) > 0 else 0)
                ]
                
                y_offset = 30
                for i, text in enumerate(stats_text):
                    cv2.putText(processed_display, text, (10, y_offset + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.imshow('Plaka Tanima - Canli', processed_display)
                
                # Q tuşu kontrolü
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print('\nKullanıcı tarafından durduruldu (Q tuşu)')
                    break
                
                # Update statistics
                total_plates_detected += plate_count
                total_vehicles_detected += vehicle_count
                
                # Her 60 saniyede bir istatistik göster
                current_time = time.time()
                if current_time - last_stats_time >= 60:
                    elapsed = current_time - start_time
                    fps = self.frame_count / elapsed if elapsed > 0 else 0
                    
                    # İstatistikleri göster
                    print('\n' + '-'*60)
                    print('İstatistikler (Son 60 saniye)')
                    print('-'*60)
                    print('  İşlenen frame: %d' % self.frame_count)
                    print('  İşleme hızı: %.2f fps' % fps)
                    print('  Toplam araç: %d' % total_vehicles_detected)
                    print('  Toplam plaka: %d' % total_plates_detected)
                    
                    if self.db and self.db.enabled:
                        db_stats = self.db.get_today_stats()
                        print('  Bugünkü benzersiz plakalar: %s' % db_stats.get('unique_plates', 0))
                        print('  Bugünkü toplam tespit: %s' % db_stats.get('total_detections', 0))
                        print('  Aktif kaynaklar: %s' % db_stats.get('active_sources', 0))
                    else:
                        print('  Veritabanı: Devre dışı (sadece konsola yazdırılıyor)')
                    
                    print('-'*60 + '\n')
                    
                    last_stats_time = current_time
                
                self.frame_count += 1
                
                # Küçük bir gecikme (CPU kullanımını azaltmak için)
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            print('\n\nKullanıcı tarafından durduruldu')
        except Exception as e:
            print('\n\nHata oluştu: %s' % str(e))
            traceback.print_exc()
        finally:
            self.running = False
            cap.release()
            cv2.destroyAllWindows()
            if self.db:
                self.db.close()
            print('\nMonitör durduruldu')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Kullanım: python live_mobese_monitor.py <video_source> [location] [frame_skip]')
        print('')
        print('Örnekler:')
        print('  python live_mobese_monitor.py rtsp://user:pass@ip:port/stream "İstanbul-Kadıköy" 10')
        print('  python live_mobese_monitor.py http://ip:port/video.mjpg "Ankara-Çankaya" 5')
        print('  python live_mobese_monitor.py /path/to/video.mp4 "Test Lokasyonu" 1')
        print('')
        print('Veritabanı ayarları için config dosyası veya environment variables kullanın')
        sys.exit(1)
    
    video_source = sys.argv[1]
    location = sys.argv[2] if len(sys.argv) > 2 else 'Bilinmeyen'
    frame_skip = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    
    # Veritabanı ayarları (environment variables veya config dosyasından)
    db_config = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', 5432)),
        'database': os.getenv('DB_NAME', 'alpr_db'),
        'user': os.getenv('DB_USER', 'postgres'),
        'password': os.getenv('DB_PASSWORD', 'postgres')
    }
    
    # Monitor oluştur ve çalıştır
    monitor = LiveMOBESEMonitor(video_source, db_config, location, frame_skip)
    monitor.run()
