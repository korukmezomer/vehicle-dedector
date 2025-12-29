#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import cv2
import numpy as np
import tempfile
import traceback
import base64
import time
import json
import re
from os.path import splitext, basename
try:
    from flask import Flask, render_template, request, jsonify, Response
    from werkzeug.utils import secure_filename
except ImportError:
    Flask = None
    render_template = None
    request = None
    jsonify = None
    Response = None
    secure_filename = None
    print("Flask veya Werkzeug modülleri bulunamadı. Lütfen yükleyin: pip install flask werkzeug")
    sys.exit(1)

# Import project modules (not needed directly, but kept for compatibility)

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')

app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = tempfile.mkdtemp()
app.config['VIDEO_UPLOAD_FOLDER'] = tempfile.mkdtemp()

# İzin verilen dosya uzantıları ve kontrol yardımcıları
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'tiff', 'tif', 'mp4', 'avi', 'mov', 'mkv', 'webm'}

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Global processor instance (shared between upload and live MOBESE)
_shared_processor = None

def get_shared_processor():
    """Get or create shared ALPR processor (same as live MOBESE)"""
    global _shared_processor
    if _shared_processor is None:
        # Import modules (same as live_mobese_stream)
        from src.label import Label
        from src.utils import crop_region, im2single
        from src.keras_utils import load_model, detect_lp
        from src.drawing_utils import draw_label, draw_losangle, write2img
        
        # Try darknet
        darknet_available = False
        dn = None
        detect = None
        dknet_label_conversion = None
        nms = None
        darknet_error = None
        try:
            import darknet.python.darknet as dn
            from darknet.python.darknet import detect
            from src.label import dknet_label_conversion
            from src.utils import nms
            darknet_available = True
        except Exception as e:
            darknet_available = False
            darknet_error = str(e)
            print('  ⚠️  Darknet import hatası: {}'.format(darknet_error))
            if 'incompatible architecture' in darknet_error or 'x86_64' in darknet_error:
                print('  💡 ÇÖZÜM: Darknet arm64 için yeniden derlenmeli!')
                print('     cd darknet && make clean && make')
        
        # EasyOCR
        easyocr_available = False
        easyocr_reader = None
        if not darknet_available:
            try:
                import easyocr
                easyocr_reader = easyocr.Reader(['en', 'tr'], gpu=False)
                easyocr_available = True
            except:
                easyocr_available = False
        
        # Create processor - SADECE DARKNET (eski kodlarla uyumlu)
        class ALPRProcessor:
            def __init__(self):
                print('Modeller yükleniyor (process_image için - SADECE DARKNET)...')
                
                if not darknet_available:
                    error_msg = "Darknet bulunamadı! Eski kodlarla çalışmak için Darknet gerekli.\n"
                    if darknet_error and 'incompatible architecture' in darknet_error:
                        error_msg += "\n🔧 SORUN: Darknet x86_64 mimarisinde derlenmiş, sistem arm64 (Apple Silicon).\n"
                        error_msg += "   ÇÖZÜM: Darknet'i arm64 için yeniden derleyin:\n"
                        error_msg += "   cd darknet && make clean && make\n"
                    else:
                        error_msg += "\n🔧 Darknet'i derlemek için: cd darknet && make\n"
                    raise Exception(error_msg)
                
                self.darknet_available = darknet_available
                self.dn = dn
                self.detect = detect
                self.dknet_label_conversion = dknet_label_conversion
                self.nms = nms
                
                # Vehicle detection - SADECE Darknet YOLO (eski kod)
                self.use_ultralytics = False
                self.ultralytics_model = None
                self.vehicle_net = None
                self.vehicle_meta = None
                
                try:
                    vehicle_weights = 'data/vehicle-detector/yolo-voc.weights'
                    vehicle_netcfg = 'data/vehicle-detector/yolo-voc.cfg'
                    vehicle_dataset = 'data/vehicle-detector/voc.data'
                    # Python 3 için string'leri bytes'a çevir
                    self.vehicle_net = dn.load_net(vehicle_netcfg.encode('utf-8'), vehicle_weights.encode('utf-8'), 0)
                    self.vehicle_meta = dn.load_meta(vehicle_dataset.encode('utf-8'))
                    print('  → Darknet YOLO yüklendi (araç tespiti)')
                except Exception as e:
                    print('  ❌ Darknet YOLO yüklenemedi: {}'.format(str(e)))
                    traceback.print_exc()
                    raise
                
                # OCR - SADECE Darknet OCR (eski kod)
                self.ocr_net = None
                self.ocr_meta = None
                try:
                    ocr_weights = 'data/ocr/ocr-net.weights'
                    ocr_netcfg = 'data/ocr/ocr-net.cfg'
                    ocr_dataset = 'data/ocr/ocr-net.data'
                    # Python 3 için string'leri bytes'a çevir
                    self.ocr_net = dn.load_net(ocr_netcfg.encode('utf-8'), ocr_weights.encode('utf-8'), 0)
                    self.ocr_meta = dn.load_meta(ocr_dataset.encode('utf-8'))
                    print('  → Darknet OCR yüklendi (plaka okuma)')
                except Exception as e:
                    print('  ❌ Darknet OCR yüklenemedi: {}'.format(str(e)))
                    traceback.print_exc()
                    raise
                
                # Load WPOD-NET
                lp_model_path = 'data/lp-detector/wpod-net_update1.h5'
                try:
                    self.wpod_net = load_model(lp_model_path)
                    print('  → WPOD-NET yüklendi (plaka tespiti)')
                except Exception as e:
                    print('  ❌ WPOD-NET yüklenemedi: {}'.format(str(e)))
                    raise
                
                # Thresholds - yanlış pozitifleri azaltmak için artırıldı
                self.vehicle_threshold = 0.5  # Araç tespiti için daha düşük güven
                self.lp_threshold = 0.5       # Plaka tespiti için daha düşük güven
                self.ocr_threshold = 0.4       # OCR için daha düşük güven

                print('  ✓ Tüm modeller yüklendi (Darknet tabanlı)')
            
            def process_frame(self, frame):
                """Process frame - SADECE DARKNET (eski kodlarla uyumlu)"""
                output_frame = frame.copy()
                all_plates = []
                vehicle_count = 0
                plate_count = 0
                
                # Vehicle detection - SADECE Darknet YOLO
                R = []
                if self.vehicle_net and self.vehicle_meta:
                    import tempfile
                    temp_path = tempfile.mktemp(suffix='.jpg')
                    cv2.imwrite(temp_path, frame)
                    try:
                        # Python 3 için path'i bytes'a çevir
                        R_det, _ = self.detect(self.vehicle_net, self.vehicle_meta, temp_path.encode('utf-8'), thresh=self.vehicle_threshold)
                        R_det = [r for r in R_det if r[0] in ['car', 'bus']]  # vehicle-detection.py'deki gibi
                        # Convert to Label format
                        WH = np.array(frame.shape[1::-1], dtype=float)
                        for r in R_det:
                            cx, cy, w, h = (np.array(r[2]) / np.concatenate((WH, WH))).tolist()
                            R.append((r[0], r[1], (cx * frame.shape[1], cy * frame.shape[0], w * frame.shape[1], h * frame.shape[0])))
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                else:
                    print('  ⚠️  Darknet YOLO modeli yüklenmemiş!')
                    return output_frame, [], 0, 0
                
                if len(R) == 0:
                    return output_frame, [], 0, 0
                
                vehicle_count = len(R)
                WH = np.array(frame.shape[1::-1], dtype=float)
                
                for i, r in enumerate(R):
                    cx, cy, w, h = (np.array(r[2]) / np.concatenate((WH, WH))).tolist()
                    tl = np.array([cx - w/2., cy - h/2.])
                    br = np.array([cx + w/2., cy + h/2.])
                    lcar = Label(0, tl, br)
                    draw_label(output_frame, lcar, color=(0, 255, 255), thickness=2)
                    
                    Ivehicle = crop_region(frame, lcar)
                    if Ivehicle.dtype != np.uint8:
                        Ivehicle = (Ivehicle * 255).astype(np.uint8)
                    if len(Ivehicle.shape) == 2:
                        Ivehicle = cv2.cvtColor(Ivehicle, cv2.COLOR_GRAY2BGR)
                    
                    # License plate detection - eski kodlarla aynı (license-plate-detection.py)
                    ratio = float(max(Ivehicle.shape[:2])) / min(Ivehicle.shape[:2])
                    side = int(ratio * 288.)
                    bound_dim = min(side + (side % (2**4)), 608)
                    print('  → Araç {}: bound_dim={}, ratio={}'.format(i+1, bound_dim, ratio))
                    
                    # SADECE bir threshold kullan (eski kod gibi)
                    Llp, LlpImgs, _ = detect_lp(self.wpod_net, im2single(Ivehicle), bound_dim, 2**4, (240, 80), self.lp_threshold)
                    print('  → Araç {}: {} plaka tespit edildi'.format(i+1, len(LlpImgs)))
                    
                    if len(LlpImgs) > 0:
                        for j, lp_img in enumerate(LlpImgs):
                            # lp_img zaten 0-1 aralığında float olabilir, eski kod gibi işle
                            if lp_img.dtype != np.uint8:
                                if lp_img.max() <= 1.0:
                                    lp_img = (lp_img * 255).astype(np.uint8)
                                else:
                                    lp_img = lp_img.astype(np.uint8)
                            
                            # OCR - SADECE Darknet OCR (eski kod - license-plate-ocr.py)
                            lp_str = None
                            
                            if self.ocr_net and self.ocr_meta:
                                try:
                                    import tempfile
                                    temp_lp = tempfile.mktemp(suffix='.png')
                                    
                                    # Eski kod gibi: önce normalize et, sonra grayscale'e çevir (license-plate-ocr.py)
                                    # lp_img zaten uint8, ama eski kodda Ilp*255. yapılıyor
                                    # Eğer lp_img 0-1 aralığındaysa 255 ile çarp
                                    if lp_img.max() <= 1.0:
                                        lp_img_normalized = (lp_img * 255).astype(np.uint8)
                                    else:
                                        lp_img_normalized = lp_img.astype(np.uint8)
                                    
                                    # Convert to grayscale then back to BGR (as in license-plate-ocr.py)
                                    lp_gray = cv2.cvtColor(lp_img_normalized, cv2.COLOR_BGR2GRAY)
                                    lp_bgr = cv2.cvtColor(lp_gray, cv2.COLOR_GRAY2BGR)
                                    cv2.imwrite(temp_lp, lp_bgr)
                                    
                                    # Python 3 için path'i bytes'a çevir
                                    R_ocr, (w_ocr, h_ocr) = self.detect(self.ocr_net, self.ocr_meta, temp_lp.encode('utf-8'), thresh=self.ocr_threshold, nms=None)
                                    print('  → OCR: {} karakter tespit edildi'.format(len(R_ocr)))
                                    
                                    if len(R_ocr) > 0:
                                        L_ocr = self.dknet_label_conversion(R_ocr, w_ocr, h_ocr)
                                        L_ocr = self.nms(L_ocr, 0.45)
                                        L_ocr.sort(key=lambda x: x.tl()[0])
                                        lp_str = ''.join([chr(l.cl()) for l in L_ocr])
                                        print('  → Plaka okundu: {}'.format(lp_str))
                                    else:
                                        print('  ⚠️  OCR: Karakter tespit edilemedi')
                                    
                                    if os.path.exists(temp_lp):
                                        os.remove(temp_lp)
                                except Exception as e:
                                    print('  ⚠️  Darknet OCR hatası: {}'.format(str(e)))
                                    traceback.print_exc()
                            else:
                                print('  ⚠️  Darknet OCR modeli yüklenmemiş!')
                            
                            # Draw results if plate found
                            if lp_str and len(lp_str) >= 4:
                                            all_plates.append(lp_str)
                                            plate_count += 1
                                            ptspx = Llp[j].pt * np.array(frame.shape[1::-1], dtype=float).reshape((2, 1))
                                            draw_losangle(output_frame, ptspx, (0, 255, 0), 3)
                                            llp = Label(0, tl=Llp[j].pt.min(1), br=Llp[j].pt.max(1))
                                            write2img(output_frame, llp, lp_str)
                
                return output_frame, all_plates, vehicle_count, plate_count
        
        _shared_processor = ALPRProcessor()
    
    return _shared_processor

def normalize_plate(plate):
    """Plakayı normalize et: boşlukları, tire ve noktaları kaldır, büyük harfe çevir"""
    if not plate:
        return ""
    return plate.replace(' ', '').replace('-', '').replace('.', '').upper()

def is_valid_turkish_plate(plate):
    """Türkiye plaka formatına uygun mu kontrol et"""
    if not plate or len(plate) < 4:
        return False
    
    normalized = normalize_plate(plate)
    
    # Çok kısa veya çok uzun plakalar geçersiz
    if len(normalized) < 5 or len(normalized) > 10:
        return False
    
    # Türkiye plaka formatı: 2 rakam + 1-3 harf + 2-4 rakam (örn: 34ABC123)
    # Regex ile kontrol: ^\d{2}[A-Z]{1,3}\d{2,4}$
    pattern = r'^\d{2}[A-Z]{1,3}\d{2,4}$'
    if re.match(pattern, normalized):
        return True
    
    # Daha esnek kontrol: en az 2 rakam ve 1 harf içermeli
    has_digit = any(c.isdigit() for c in normalized)
    has_letter = any(c.isalpha() for c in normalized)
    
    if not (has_digit and has_letter):
        return False
    
    # Sadece alfanumerik karakterler olmalı
    if not normalized.isalnum():
        return False
    
    # Minimum uzunluk kontrolü (5 karakter)
    if len(normalized) < 5:
        return False
    
    return True

def plates_are_similar(plate1, plate2):
    """İki plakanın benzer olup olmadığını kontrol et (Levenshtein distance benzeri)"""
    norm1 = normalize_plate(plate1)
    norm2 = normalize_plate(plate2)
    
    # Aynı ise true
    if norm1 == norm2:
        return True
    
    max_len = max(len(norm1), len(norm2))
    min_len = min(len(norm1), len(norm2))
    
    # Uzunluk farkı çok büyükse benzer değil
    if max_len - min_len > 3:
        return False
    
    # Çok kısa plakalar için tam eşleşme gerekli
    if max_len <= 3 and norm1 != norm2:
        return False
    
    # Bir plaka diğerini içeriyorsa (substring) benzer kabul et
    if len(norm1) >= 5 and len(norm2) >= 5:
        if norm1 in norm2 or norm2 in norm1:
            return True
        if norm1.startswith(norm2) or norm2.startswith(norm1):
            return True
        if norm1.endswith(norm2) or norm2.endswith(norm1):
            return True
    
    # Levenshtein distance hesapla
    def levenshtein(s1, s2):
        if len(s1) < len(s2):
            return levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]
    
    distance = levenshtein(norm1, norm2)
    similarity = 1 - (distance / max_len)
    
    # Benzerlik eşiği: %65 veya daha fazla benzerlik varsa benzer kabul et
    if distance <= 2 and max_len >= 6:
        return True
    if distance <= 3 and max_len >= 8 and similarity >= 0.6:
        return True
    if similarity >= 0.7:
        return True
    
    return False

def merge_plates(plates_list):
    """Plakaları birleştir ve benzer olanları tek bir plaka haline getir"""
    if not plates_list:
        return []
    
    # Önce geçersiz plakaları filtrele
    valid_plates = [p for p in plates_list if is_valid_turkish_plate(p)]
    
    if not valid_plates:
        return []
    
    merged = []
    for plate in valid_plates:
        normalized = normalize_plate(plate)
        added = False
        
        # Benzer plaka var mı kontrol et
        for i, existing in enumerate(merged):
            existing_norm = normalize_plate(existing)
            if plates_are_similar(plate, existing):
                # Benzer plaka bulundu - en iyi versiyonu seç
                if len(normalized) > len(existing_norm):
                    merged[i] = plate
                elif len(normalized) == len(existing_norm):
                    # Aynı uzunlukta - alfanumerik karakter sayısına bak
                    norm_alpha = sum(c.isalnum() for c in normalized)
                    exist_alpha = sum(c.isalnum() for c in existing_norm)
                    if norm_alpha > exist_alpha:
                        merged[i] = plate
                added = True
                break
        
        if not added:
            merged.append(plate)
    
    return merged

def process_image(input_image, filename=None):
    """Main processing function using OLD SCRIPTS (vehicle-detection.py, license-plate-detection.py, etc.)"""
    start_time = time.time()
    import subprocess
    import uuid

    try:
        # Geçici dizinler oluştur
        temp_input_dir = tempfile.mkdtemp()
        temp_output_dir = tempfile.mkdtemp()
        
        # Görüntüyü kaydet
        if filename:
            base_name = splitext(basename(filename))[0]
        else:
            base_name = 'image_{}'.format(uuid.uuid4().hex[:8])
        
        input_image_path = os.path.join(temp_input_dir, '{}.jpg'.format(base_name))
        cv2.imwrite(input_image_path, input_image)
        
        print('📸 Görüntü kaydedildi: {}'.format(input_image_path))
        
        # Step 1: vehicle-detection.py
        print('🚗 Araç tespiti başlatılıyor...')
        print('  → Input dir: {}'.format(temp_input_dir))
        print('  → Output dir: {}'.format(temp_output_dir))
        print('  → Base name: {}'.format(base_name))
        
        vehicle_cmd = [sys.executable, 'vehicle-detection.py', temp_input_dir, temp_output_dir]
        process = subprocess.Popen(vehicle_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
        stdout, stderr = process.communicate()
        retcode = process.returncode
        
        # Debug: Tüm çıktıları göster
        if stdout:
            stdout_str = stdout.decode('utf-8', errors='ignore')
            print('  → vehicle-detection.py stdout:')
            print(stdout_str)
        if stderr:
            stderr_str = stderr.decode('utf-8', errors='ignore')
            print('  → vehicle-detection.py stderr:')
            print(stderr_str)
        
        if retcode != 0:
            print('⚠️  vehicle-detection.py hatası (retcode: {})'.format(retcode))

        # Araç tespit edildi mi kontrol et (DOSYA ADI UYUŞMAZLIKLARINA DAYANIKLI)
        expected_car_file = os.path.join(temp_output_dir, '{}_cars.txt'.format(base_name))
        car_file = expected_car_file

        # Eğer beklenen isimde yoksa, output klasöründe herhangi bir *_cars.txt ara
        if not os.path.exists(car_file):
            try:
                candidates = [
                    os.path.join(temp_output_dir, f)
                    for f in os.listdir(temp_output_dir)
                    if f.endswith('_cars.txt')
                ]
                if candidates:
                    # en yeni dosyayı seç
                    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    car_file = candidates[0]
                    print('  → cars.txt farklı isimle bulundu: {}'.format(car_file))
            except Exception:
                pass

        print('  → Kontrol ediliyor: {}'.format(car_file))
        print('  → Dosya var mı: {}'.format(os.path.exists(car_file)))

        # Output dizinindeki tüm dosyaları listele
        if os.path.exists(temp_output_dir):
            files_in_output = os.listdir(temp_output_dir)
            print('  → Output dizinindeki dosyalar: {}'.format(files_in_output))

        # FALLBACK: araç bulunamazsa tüm görüntü üzerinde plaka tespiti dene
        if not os.path.exists(car_file):
            print('⚠️  Araç tespit edilemedi → Tüm görüntüde plaka tespiti (WPOD) deneniyor...')

            try:
                from src.keras_utils import load_model, detect_lp
                from src.utils import im2single
                from src.label import Shape, writeShapes

                wpod = load_model('data/lp-detector/wpod-net_update1.h5')

                ratio = float(max(input_image.shape[:2])) / min(input_image.shape[:2])
                side = int(ratio * 288.)
                bound_dim = min(side + (side % (2**4)), 608)

                # Daha agresif eşik
                lp_threshold = 0.3

                Llp, LlpImgs, _ = detect_lp(wpod, im2single(input_image), bound_dim, 2**4, (240, 80), lp_threshold)

                if LlpImgs:
                    # Tek araç varsayarak dosya isimlerini base_name ile üret
                    # license-plate-ocr.py, *_lp.png dosyalarını tarıyor
                    lp_bname = '{}_0car'.format(base_name)

                    Ilp = LlpImgs[0]
                    if Ilp.dtype != np.uint8:
                        Ilp_to_save = (Ilp * 255.).astype(np.uint8)
                    else:
                        Ilp_to_save = Ilp

                    # OCR scripti gri+BGR bekliyor
                    Ilp_gray = cv2.cvtColor(Ilp_to_save, cv2.COLOR_BGR2GRAY)
                    Ilp_bgr = cv2.cvtColor(Ilp_gray, cv2.COLOR_GRAY2BGR)

                    cv2.imwrite(os.path.join(temp_output_dir, '{}_lp.png'.format(lp_bname)), Ilp_bgr)
                    writeShapes(os.path.join(temp_output_dir, '{}_lp.txt'.format(lp_bname)), [Shape(Llp[0].pts)])

                    # OCR
                    print('📝 OCR (fallback) başlatılıyor...')
                    ocr_cmd = [sys.executable, 'license-plate-ocr.py', temp_output_dir]
                    process = subprocess.Popen(ocr_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
                    ocr_stdout, ocr_stderr = process.communicate()
                    if process.returncode != 0 and ocr_stderr:
                        print('⚠️  license-plate-ocr.py (fallback) hatası: {}'.format(ocr_stderr.decode('utf-8', errors='ignore')[:500]))

                    # gen-outputs ile görüntü üret
                    print('🎨 Sonuç görüntüsü (fallback) oluşturuluyor...')
                    gen_cmd = [sys.executable, 'gen-outputs.py', temp_input_dir, temp_output_dir]
                    process = subprocess.Popen(gen_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
                    gen_stdout, gen_stderr = process.communicate()
                    if process.returncode != 0 and gen_stderr:
                        print('⚠️  gen-outputs.py (fallback) hatası: {}'.format(gen_stderr.decode('utf-8', errors='ignore')[:500]))

                    # Output görüntüyü oku
                    output_image_path = os.path.join(temp_output_dir, '{}_output.png'.format(base_name))
                    if os.path.exists(output_image_path):
                        output_image = cv2.imread(output_image_path) or input_image
                    else:
                        output_image = input_image

                    # stdout'tan plakayı parse et
                    plates = []
                    if gen_stdout:
                        lines = gen_stdout.decode('utf-8', errors='ignore').strip().split('\n')
                        for line in lines:
                            if line and ',' in line:
                                parts = line.split(',')
                                for plate in parts[1:]:
                                    p = plate.strip()
                                    if p:
                                        plates.append(p)

                    processing_time = round(time.time() - start_time, 2)

                    # Temizlik
                    import shutil
                    shutil.rmtree(temp_input_dir, ignore_errors=True)
                    shutil.rmtree(temp_output_dir, ignore_errors=True)

                    if plates:
                        result_text = "\n".join(["Plaka: {}".format(p) for p in plates])
                        return output_image, result_text, plates, 0, len(plates), processing_time

                # fallback başarısız
                print('⚠️  Fallback plaka tespiti başarısız')

            except Exception as e:
                print('⚠️  Fallback hatası: {}'.format(str(e)))
                traceback.print_exc()

            processing_time = round(time.time() - start_time, 2)
            import shutil
            shutil.rmtree(temp_input_dir, ignore_errors=True)
            shutil.rmtree(temp_output_dir, ignore_errors=True)
            return input_image, "Araç bulunamadı", [], 0, 0, processing_time

        print('✅ Araç tespit edildi')

        # Step 2: license-plate-detection.py
        print('🔍 Plaka tespiti başlatılıyor...')
        lp_model_path = 'data/lp-detector/wpod-net_update1.h5'
        lp_cmd = [sys.executable, 'license-plate-detection.py', temp_output_dir, lp_model_path]
        process = subprocess.Popen(lp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            if stderr:
                print('⚠️  license-plate-detection.py hatası: {}'.format(stderr.decode('utf-8', errors='ignore')[:500]))

        # Step 3: license-plate-ocr.py
        print('📝 OCR başlatılıyor...')
        ocr_cmd = [sys.executable, 'license-plate-ocr.py', temp_output_dir]
        process = subprocess.Popen(ocr_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            if stderr:
                print('⚠️  license-plate-ocr.py hatası: {}'.format(stderr.decode('utf-8', errors='ignore')[:500]))
        
        # Step 4: gen-outputs.py
        print('🎨 Sonuç görüntüsü oluşturuluyor...')
        gen_cmd = [sys.executable, 'gen-outputs.py', temp_input_dir, temp_output_dir]
        process = subprocess.Popen(gen_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=BASE_DIR)
        stdout, stderr = process.communicate()
        
        if process.returncode != 0:
            print('⚠️  gen-outputs.py hatası (retcode: {})'.format(process.returncode))
            if stderr:
                print('Hata: {}'.format(stderr.decode('utf-8', errors='ignore')))
        
        # Output görüntüyü oku
        output_image_path = os.path.join(temp_output_dir, '{}_output.png'.format(base_name))
        if not os.path.exists(output_image_path):
            print('⚠️  Output görüntü bulunamadı: {}'.format(output_image_path))
            output_image = input_image
        else:
            output_image = cv2.imread(output_image_path)
            if output_image is None:
                print('⚠️  Output görüntü okunamadı')
                output_image = input_image
        
        # Plakaları parse et (gen-outputs.py'nin stdout'undan)
        plates = []
        if stdout:
            result_lines = stdout.decode('utf-8', errors='ignore').strip().split('\n')
            for line in result_lines:
                if line and ',' in line:
                    parts = line.split(',')
                    if len(parts) > 1:
                        for plate in parts[1:]:
                            plate_clean = plate.strip()
                            if plate_clean:
                                plates.append(plate_clean)
        
        # Araç sayısını hesapla
        from src.label import lread
        try:
            Lcar = lread(car_file)
            vehicle_count = len(Lcar) if Lcar else 0
        except:
            vehicle_count = 1 if os.path.exists(car_file) else 0
        
        plate_count = len(plates)
        
        # Format results
        if plates:
            result_text = "\n".join(["Araç {}: {}".format(i+1, plate) for i, plate in enumerate(plates)])
        else:
            result_text = "Araç bulundu ancak plaka tespit edilemedi" if vehicle_count > 0 else "Araç bulunamadı"
        
        print('✅ İşlem tamamlandı: {} araç, {} plaka'.format(vehicle_count, plate_count))
        
        # Temizlik
        import shutil
        shutil.rmtree(temp_input_dir, ignore_errors=True)
        shutil.rmtree(temp_output_dir, ignore_errors=True)
        
        processing_time = round(time.time() - start_time, 2)
        return output_image, result_text, plates, vehicle_count, plate_count, processing_time
        
    except Exception as e:
        error_msg = "Hata oluştu: {}\n{}".format(str(e), traceback.format_exc())
        print(error_msg)
        traceback.print_exc()
        processing_time = round(time.time() - start_time, 2)
        return input_image, error_msg, [], 0, 0, processing_time


@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Tek görüntü veya video yükleme ve işleme."""
    try:
        # Debug: Request bilgilerini yazdır
        print('📤 Upload isteği alındı')
        print('  → Files: {}'.format(list(request.files.keys())))
        print('  → Form: {}'.format(list(request.form.keys())))
        
        # Dosya kontrolü
        if 'file' not in request.files:
            error_msg = 'Dosya bulunamadı. Gönderilen keys: {}'.format(list(request.files.keys()))
            print('❌ {}'.format(error_msg))
            return jsonify({'error': error_msg}), 400
        
        file = request.files['file']
        print('  → Dosya adı: {}'.format(file.filename))
        print('  → Content type: {}'.format(file.content_type))
        
        if not file or file.filename == '':
            error_msg = 'Dosya seçilmedi veya dosya adı boş'
            print('❌ {}'.format(error_msg))
            return jsonify({'error': error_msg}), 400

        # Uzantı kontrolü
        if not allowed_file(file.filename):
            error_msg = 'Desteklenmeyen dosya türü: {}'.format(file.filename)
            print('❌ {}'.format(error_msg))
            return jsonify({'error': error_msg}), 400

        # Dosyayı geçici dizine kaydet
        filename = secure_filename(file.filename)
        saved_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(saved_path)
        print('✅ Dosya kaydedildi: {}'.format(saved_path))

        # Video mu, görüntü mü?
        ext = splitext(filename)[1].lower()
        print('  → Uzantı: {}'.format(ext))
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        if ext in video_extensions:
            # Frame skip parametresini al
            frame_skip = int(request.form.get('frame_skip', 5))
            if frame_skip < 1:
                frame_skip = 1
            print('  → Frame skip: {}'.format(frame_skip))
            
            # Video: kare kare işleyip SSE ile döndür
            def generate_video_frames():
                cap = cv2.VideoCapture(saved_path)
                if not cap.isOpened():
                    yield "data: {}\n\n".format(json.dumps({'type': 'error', 'message': 'Video açılamadı'}))
                    return
                frame_idx = 0
                toplam_plakalar = []
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    frame_idx += 1
                    # Frame skip değerine göre frame'leri işle
                    if frame_idx % frame_skip == 0:
                        # process_image, tek görüntü için eski pipeline'ı kullanır
                        output_image, result_text, plates, vehicle_count, plate_count, _ = process_image(frame, filename)
                        # Yeni plakaları biriktir (geçerli plakaları filtrele ve birleştir)
                        for p in plates:
                            if p and is_valid_turkish_plate(p):
                                normalized_p = normalize_plate(p)
                                # Benzer plaka var mı kontrol
                                found_similar = False
                                for i, existing in enumerate(toplam_plakalar):
                                    if plates_are_similar(p, existing):
                                        # Benzer plaka bulundu - en iyi versiyonu seç
                                        existing_norm = normalize_plate(existing)
                                        if len(normalized_p) > len(existing_norm):
                                            toplam_plakalar[i] = p
                                        elif len(normalized_p) == len(existing_norm):
                                            # Aynı uzunlukta - alfanumerik karakter sayısına bak
                                            norm_alpha = sum(c.isalnum() for c in normalized_p)
                                            exist_alpha = sum(c.isalnum() for c in existing_norm)
                                            if norm_alpha > exist_alpha:
                                                toplam_plakalar[i] = p
                                        found_similar = True
                                        break
                                if not found_similar:
                                    toplam_plakalar.append(p)
                        # JPEG sıkıştır ve base64
                        ok, buf = cv2.imencode('.jpg', output_image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if not ok:
                            continue
                        img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
                        payload = {
                            'type': 'frame',
                            'frame_number': frame_idx,
                            'image': img_b64,
                            'vehicle_count': vehicle_count,
                            'plate_count': plate_count,
                            'plates': plates,
                            'total_plates': toplam_plakalar,
                            'message': result_text
                        }
                        yield "data: {}\n\n".format(json.dumps(payload))
                cap.release()
                # Tamamlandı bilgisi
                yield "data: {}\n\n".format(json.dumps({
                    'type': 'complete',
                    'total_frames': frame_idx,
                    'total_plates': toplam_plakalar
                }))
                # Geçici dosyayı sil
                try:
                    os.remove(saved_path)
                except Exception:
                    pass
            return Response(generate_video_frames(), mimetype='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
        else:
            # Görüntü: tek seferde işle ve JSON dön
            # WebP desteği için önce OpenCV dene, olmazsa PIL kullan
            img = cv2.imread(saved_path)
            if img is None and ext in {'.webp'}:
                # PIL ile webp oku
                try:
                    from PIL import Image
                    pil_img = Image.open(saved_path)
                    # RGB'ye çevir (PIL RGB, OpenCV BGR)
                    if pil_img.mode != 'RGB':
                        pil_img = pil_img.convert('RGB')
                    img_array = np.array(pil_img)
                    # RGB'den BGR'ye çevir (OpenCV formatı)
                    img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    print('  → WebP dosyası PIL ile okundu')
                except Exception as e:
                    print('  ⚠️  WebP okuma hatası: {}'.format(str(e)))
                    return jsonify({'error': 'WebP görüntüsü okunamadı: {}'.format(str(e))}), 400
            
            if img is None:
                return jsonify({'error': 'Görüntü okunamadı'}), 400
            output_image, result_text, plates, vehicle_count, plate_count, processing_time = process_image(img, filename)
            
            # Plakaları filtrele ve birleştir (Türkiye formatı kontrolü ve benzer plaka birleştirme)
            filtered_plates = merge_plates(plates) if plates else []
            
            ok, buf = cv2.imencode('.jpg', output_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return jsonify({'error': 'Sonuç görüntüsü oluşturulamadı'}), 500
            img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
            # Geçici dosyayı sil
            try:
                os.remove(saved_path)
            except Exception:
                pass
            return jsonify({
                'success': True,
                'image': 'data:image/jpeg;base64,' + img_b64,
                'result_text': result_text,
                'plates': filtered_plates,
                'vehicle_count': vehicle_count,
                'plate_count': len(filtered_plates),
                'processing_time': processing_time
            })
    except Exception as e:
        # Genel hata yakalama
        error_msg = 'İşleme hatası: {}'.format(str(e))
        print('❌ {}'.format(error_msg))
        traceback.print_exc()
        return jsonify({'error': error_msg}), 500

@app.route('/upload-video', methods=['POST'])
def upload_video():
    """Video yükleme ve işleme endpoint'i"""
    try:
        # Debug: Request bilgilerini yazdır
        print('🎬 Video upload isteği alındı')
        print('  → Files: {}'.format(list(request.files.keys())))
        print('  → Form: {}'.format(list(request.form.keys())))
        
        # Dosya kontrolü
        if 'file' not in request.files:
            error_msg = 'Dosya bulunamadı. Gönderilen keys: {}'.format(list(request.files.keys()))
            print('❌ {}'.format(error_msg))
            return jsonify({'success': False, 'error': error_msg}), 400
        
        file = request.files['file']
        print('  → Dosya adı: {}'.format(file.filename))
        print('  → Content type: {}'.format(file.content_type))
        
        if not file or file.filename == '':
            error_msg = 'Dosya seçilmedi veya dosya adı boş'
            print('❌ {}'.format(error_msg))
            return jsonify({'success': False, 'error': error_msg}), 400
        
        # Video uzantısı kontrolü
        filename = secure_filename(file.filename)
        ext = splitext(filename)[1].lower()
        print('  → Uzantı: {}'.format(ext))
        if ext not in {'.mp4', '.avi', '.mov', '.mkv', '.webm'}:
            error_msg = 'Desteklenmeyen video formatı: {}'.format(ext)
            print('❌ {}'.format(error_msg))
            return jsonify({'success': False, 'error': error_msg}), 400
        
        # Dosyayı geçici dizine kaydet
        saved_path = os.path.join(app.config['VIDEO_UPLOAD_FOLDER'], filename)
        file.save(saved_path)
        file_size = os.path.getsize(saved_path)
        
        # Parametreleri al
        frame_skip = int(request.form.get('frame_skip', 5))  # Varsayılan: her 5. frame
        max_frames = request.form.get('max_frames', '')
        max_frames = int(max_frames) if max_frames and max_frames.isdigit() else None
        
        # video-processing.py'yi import et ve kullan
        import sys
        import importlib.util
        video_processing_path = os.path.join(BASE_DIR, 'video-processing.py')
        spec = importlib.util.spec_from_file_location("video_processing", video_processing_path)
        video_processing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(video_processing)
        process_video = video_processing.process_video
        
        # Video'yu işle
        print('🎬 Video işleme başlatılıyor: {}'.format(filename))
        print('  → Frame skip: {}'.format(frame_skip))
        print('  → Max frames: {}'.format(max_frames))
        
        result = process_video(
            video_path=saved_path,
            output_path=None,  # Web için output video oluşturma
            frame_skip=frame_skip,
            max_frames=max_frames,
            progress_callback=None  # İlerleme için callback eklenebilir
        )
        
        # Geçici dosyayı sil
        try:
            os.remove(saved_path)
        except Exception:
            pass
        
        if 'error' in result:
            error_msg = 'Video işleme hatası: {}'.format(result['error'])
            print('❌ {}'.format(error_msg))
            return jsonify({'success': False, 'error': error_msg}), 500
        
        print('✅ Video işleme tamamlandı')
        print('  → İşlenen frame: {}/{}'.format(result.get('processed_frames', 0), result.get('total_frames', 0)))
        print('  → Toplam araç: {}'.format(result.get('total_vehicles', 0)))
        print('  → Toplam plaka: {}'.format(result.get('total_plates', 0)))
        print('  → Benzersiz plakalar: {}'.format(len(result.get('all_plates', []))))
        
        # Frontend'in beklediği formata dönüştür
        return jsonify({
            'success': True,
            'file_size': file_size,
            'filename': filename,
            'total_frames': result.get('total_frames', 0),
            'processed_frames': result.get('processed_frames', 0),
            'all_plates': result.get('all_plates', []),
            'total_vehicles': result.get('total_vehicles', 0),
            'total_plates': result.get('total_plates', 0),
            'processing_time': result.get('processing_time', 0),
            'fps': result.get('fps', 0),
            'width': result.get('width', 0),
            'height': result.get('height', 0)
        })
        
    except Exception as e:
        error_msg = 'Video işleme hatası: {}'.format(str(e))
        print('❌ {}'.format(error_msg))
        traceback.print_exc()
        return jsonify({'success': False, 'error': error_msg}), 500


@app.route('/upload-batch', methods=['POST'])
def upload_batch():
    """Toplu görüntü yükleme"""
    try:
        if 'files[]' not in request.files:
            return jsonify({'error': 'Dosya bulunamadı'}), 400
        
        files = request.files.getlist('files[]')
        if not files:
            return jsonify({'error': 'Dosya seçilmedi'}), 400
        
        results = []
        for file in files:
            try:
                # Dosya uzantısını kontrol et
                file_ext = splitext(file.filename)[1].lower()
                
                # WebP için özel işlem
                if file_ext == '.webp':
                    try:
                        from PIL import Image
                        import io
                        file_bytes = file.read()
                        pil_img = Image.open(io.BytesIO(file_bytes))
                        if pil_img.mode != 'RGB':
                            pil_img = pil_img.convert('RGB')
                        img_array = np.array(pil_img)
                        img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    except Exception as e:
                        results.append({
                            'filename': file.filename,
                            'error': 'WebP okuma hatası: {}'.format(str(e))
                        })
                        continue
                else:
                    # Diğer formatlar için OpenCV
                    file_bytes = file.read()
                    nparr = np.frombuffer(file_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if img is not None:
                    output_image, result_text, plates, vehicle_count, plate_count, processing_time = process_image(img, file.filename)
                    # Base64'e çevir
                    ok, buf = cv2.imencode('.jpg', output_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        img_base64 = 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('utf-8')
                    else:
                        img_base64 = None
                    
                    results.append({
                        'filename': file.filename,
                        'image': img_base64,
                        'result_text': result_text,
                        'plates': plates,
                        'vehicle_count': vehicle_count,
                        'plate_count': plate_count,
                        'processing_time': processing_time
                    })
            except Exception as e:
                results.append({
                    'filename': file.filename,
                    'error': str(e)
                })
        
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/live-mobese')
def live_mobese():
    """Canlı MOBESE sayfası"""
    return render_template('live_mobese.html')


@app.route('/api/live-mobese/stream')
def live_mobese_stream():
    """Server-Sent Events stream for live MOBESE processing"""
    def generate():
        cap = None
        try:
            # Modül importları
            from src.label import Label
            from src.utils import crop_region, im2single, nms
            from src.keras_utils import load_model, detect_lp
            from src.drawing_utils import draw_label, draw_losangle, write2img
            try:
                import darknet.python.darknet as dn
                from darknet.python.darknet import detect
                from src.label import dknet_label_conversion
                darknet_available = True
            except Exception:
                dn = None
                detect = None
                dknet_label_conversion = None
                darknet_available = False
            
            # Processor
            class ALPRProcessor:
                def __init__(self):
                    self.darknet_available = darknet_available
                    self.dn = dn
                    self.detect = detect
                    self.dknet_label_conversion = dknet_label_conversion
                    # WPOD yükle
                    self.wpod_net = load_model('data/lp-detector/wpod-net_update1.h5')
                    self.lp_threshold = 0.01
                    self.vehicle_threshold = 0.1
                    self.ocr_threshold = 0.05
                def process_frame(self, frame):
                    output_frame = frame.copy()
                    all_plates = []
                    vehicle_count = 0
                    plate_count = 0
                    # Basit akış: sadece WPOD ile plaka yakala (araç kutusu çizimi örneği için placeholder)
                    # Gerçek araç tespiti (YOLO) burada devre dışı; mevcut kodunuzdaki YOLO kısmı eklenebilir.
                    ratio = float(max(frame.shape[:2])) / min(frame.shape[:2])
                    side = int(ratio * 288.)
                    bound_dim = min(side + (side % (2**4)), 608)
                    Llp, LlpImgs, _ = detect_lp(self.wpod_net, im2single(frame), bound_dim, 2**4, (240, 80), self.lp_threshold)
                    if LlpImgs:
                        for j, lp_img in enumerate(LlpImgs):
                            if lp_img.dtype != np.uint8:
                                lp_img = (lp_img * 255).astype(np.uint8)
                            ptspx = Llp[j].pt * np.array(frame.shape[1::-1], dtype=float).reshape((2, 1))
                            draw_losangle(output_frame, ptspx, (0, 255, 0), 3)
                            plate_count += 1
                    vehicle_count = 1 if plate_count > 0 else 0
                    return output_frame, all_plates, vehicle_count, plate_count
            
            processor = ALPRProcessor()
            
            # RTSP akışını aç (URL'nizi uyarlayın)
            stream_url = "rtsp://admin:admin123@192.168.1.64:554/cam/realmonitor?"
            cap = cv2.VideoCapture(stream_url)
            if not cap.isOpened():
                yield "data: {}\n\n".format(json.dumps({'type': 'error', 'message': 'RTSP akışı açılamadı'}))
                return
            
            frame_idx = 0
            toplam_plakalar = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                        break
                frame_idx += 1
                if frame_idx % 5 == 0:
                    output_frame, plates, vehicle_count, plate_count = processor.process_frame(frame)
                    ok, buf = cv2.imencode('.jpg', output_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if not ok:
                        continue
                    img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
                    yield "data: {}\n\n".format(json.dumps({
                        'type': 'frame',
                        'frame_number': frame_idx,
                        'image': img_b64,
                        'vehicle_count': vehicle_count,
                        'plate_count': plate_count,
                        'plates': plates,
                        'total_plates': toplam_plakalar
                    }))
            # tamamlandı
            yield "data: {}\n\n".format(json.dumps({
                'type': 'complete',
                'total_frames': frame_idx,
                'total_plates': toplam_plakalar
            }))
        except Exception as e:
            err_msg = str(e)
            try:
                yield "data: {}\n\n".format(json.dumps({'type': 'error', 'message': err_msg}))
            except Exception:
                pass
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
    return Response(generate(), mimetype='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    print("=" * 50)
    print("  ALPR - Otomatik Plaka Tanıma Sistemi")
    print("  Web Arayüzü Başlatılıyor...")
    print("=" * 50)
    print("\nWeb sunucusu başlatılıyor...")
    print("🌐 Ana Sunucu: http://localhost:5001")
    print("🌐 Ağ Erişimi: http://0.0.0.0:5001")
    print("\n⚠️  NOT: Debug mode aktif - reloader için ek bir process görünebilir,")
    print("   ancak asıl sunucu yukarıdaki port'ta çalışıyor.\n")
    app.run(host='0.0.0.0', port=5001, debug=True, use_reloader=True)
