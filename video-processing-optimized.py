#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Optimized Video Processing Script for ALPR
Processes video files frame by frame with pre-loaded models for maximum speed
"""

import sys
import cv2
import numpy as np
import tempfile
import traceback
import os
from os.path import splitext, basename
from src.label import Label, dknet_label_conversion
from src.utils import crop_region, im2single, nms
from src.keras_utils import load_model, detect_lp
from src.drawing_utils import draw_label, draw_losangle, write2img
import time
import darknet.python.darknet as dn
from darknet.python.darknet import detect


class ALPRProcessor:
    """Optimized ALPR processor with pre-loaded models"""
    
    def __init__(self):
        print('Modeller yükleniyor...')
        start_load = time.time()
        
        # Load vehicle detection model
        vehicle_weights = 'data/vehicle-detector/yolo-voc.weights'
        vehicle_netcfg = 'data/vehicle-detector/yolo-voc.cfg'
        vehicle_dataset = 'data/vehicle-detector/voc.data'
        self.vehicle_net = dn.load_net(vehicle_netcfg, vehicle_weights, 0)
        self.vehicle_meta = dn.load_meta(vehicle_dataset)
        print('  ✓ Araç tespiti modeli yüklendi')
        
        # Load license plate detection model
        lp_model_path = 'data/lp-detector/wpod-net_update1.h5'
        self.wpod_net = load_model(lp_model_path)
        print('  ✓ Plaka tespiti modeli yüklendi')
        
        # Load OCR model
        ocr_weights = 'data/ocr/ocr-net.weights'
        ocr_netcfg = 'data/ocr/ocr-net.cfg'
        ocr_dataset = 'data/ocr/ocr-net.data'
        self.ocr_net = dn.load_net(ocr_netcfg, ocr_weights, 0)
        self.ocr_meta = dn.load_meta(ocr_dataset)
        print('  ✓ OCR modeli yüklendi')
        
        load_time = time.time() - start_load
        print('Modeller yüklendi (%.2f saniye)\n' % load_time)
        
        # Thresholds
        self.vehicle_threshold = 0.6  # Araç tespiti için daha düşük güven
        self.lp_threshold = 0.6      # Plaka tespiti için daha düşük güven
        self.ocr_threshold = 0.5      # OCR için daha düşük güven

    def detect_vehicles(self, image, image_path):
        """Detect vehicles in image"""
        # Save temporarily for darknet
        temp_path = image_path.replace('.jpg', '_temp.jpg')
        cv2.imwrite(temp_path, image)
        
        try:
            R, _ = detect(self.vehicle_net, self.vehicle_meta, temp_path, thresh=self.vehicle_threshold)
            R = [r for r in R if r[0] in ['car', 'bus']]
            
            if len(R) == 0:
                os.remove(temp_path)
                return []
            
            WH = np.array(image.shape[1::-1], dtype=float)
            Lcars = []
            
            for i, r in enumerate(R):
                cx, cy, w, h = (np.array(r[2]) / np.concatenate((WH, WH))).tolist()
                tl = np.array([cx - w/2., cy - h/2.])
                br = np.array([cx + w/2., cy + h/2.])
                label = Label(0, tl, br)
                Lcars.append(label)
            
            os.remove(temp_path)
            return Lcars
            
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return []
    
    def detect_license_plates(self, image, car_label):
        """Detect license plates in vehicle region"""
        try:
            # Crop vehicle region
            Ivehicle = crop_region(image, car_label)
            
            # Ensure uint8
            if Ivehicle.dtype != np.uint8:
                Ivehicle = (Ivehicle * 255).astype(np.uint8)
            
            # Ensure 3 channels
            if len(Ivehicle.shape) == 2:
                Ivehicle = cv2.cvtColor(Ivehicle, cv2.COLOR_GRAY2BGR)
            elif Ivehicle.shape[2] == 4:
                Ivehicle = cv2.cvtColor(Ivehicle, cv2.COLOR_BGRA2BGR)
            
            # Calculate bound dimension
            ratio = float(max(Ivehicle.shape[:2])) / min(Ivehicle.shape[:2])
            side = int(ratio * 288.)
            bound_dim = min(side + (side % (2**4)), 608)
            
            # Detect license plate
            Llp, LlpImgs, _ = detect_lp(
                self.wpod_net,
                im2single(Ivehicle),
                bound_dim,
                2**4,
                (240, 80),
                self.lp_threshold
            )
            
            if len(LlpImgs) == 0:
                return None, None
            
            # Get first detected plate
            Ilp = LlpImgs[0]
            Ilp = cv2.cvtColor(Ilp, cv2.COLOR_BGR2GRAY)
            Ilp = cv2.cvtColor(Ilp, cv2.COLOR_GRAY2BGR)
            
            # Adjust points to original image coordinates
            lp_shape = Llp[0]
            pts = lp_shape.pts * car_label.wh().reshape((2, 1)) + car_label.tl().reshape((2, 1))
            
            return pts, Ilp
            
        except Exception as e:
            print('  Plaka tespiti hatası: %s' % str(e))
            return None, None
    
    def read_license_plate(self, lp_image):
        """Read license plate text using OCR"""
        try:
            # Save temporarily for darknet
            temp_path = tempfile.mktemp(suffix='.png')
            cv2.imwrite(temp_path, (lp_image * 255).astype(np.uint8))
            
            try:
                R, (width, height) = detect(self.ocr_net, self.ocr_meta, temp_path, thresh=self.ocr_threshold, nms=None)
                
                if len(R) == 0:
                    os.remove(temp_path)
                    return ''
                
                L = dknet_label_conversion(R, width, height)
                L = nms(L, 0.45)
                L.sort(key=lambda x: x.tl()[0])
                lp_str = ''.join([chr(l.cl()) for l in L])
                
                os.remove(temp_path)
                return lp_str
                
            except:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return ''
                
        except Exception as e:
            return ''
    
    def process_frame(self, frame):
        """Process a single frame and return annotated image and plates"""
        try:
            output_frame = frame.copy()
            all_plates = []
            vehicle_count = 0
            plate_count = 0
            
            # Step 1: Detect vehicles
            temp_path = tempfile.mktemp(suffix='.jpg')
            cv2.imwrite(temp_path, frame)
            Lcars = self.detect_vehicles(frame, temp_path)
            os.remove(temp_path)
            
            if len(Lcars) == 0:
                return output_frame, [], 0, 0
            
            vehicle_count = len(Lcars)
            
            # Step 2 & 3: For each vehicle, detect and read license plate
            YELLOW = (0, 255, 255)
            RED = (0, 0, 255)
            
            for i, lcar in enumerate(Lcars):
                # Draw vehicle bounding box
                draw_label(output_frame, lcar, color=YELLOW, thickness=3)
                
                # Detect license plate
                lp_pts, lp_image = self.detect_license_plates(frame, lcar)
                
                if lp_pts is not None and lp_image is not None:
                    # Draw license plate
                    ptspx = lp_pts * np.array(frame.shape[1::-1], dtype=float).reshape((2, 1))
                    draw_losangle(output_frame, ptspx, RED, 3)
                    
                    # Read license plate text
                    lp_str = self.read_license_plate(lp_image)
                    
                    if lp_str:
                        all_plates.append(lp_str)
                        plate_count += 1
                        
                        # Write text on image
                        llp = Label(0, tl=lp_pts.min(1), br=lp_pts.max(1))
                        write2img(output_frame, llp, lp_str)
            
            return output_frame, all_plates, vehicle_count, plate_count
            
        except Exception as e:
            print('Frame işleme hatası: %s' % str(e))
            traceback.print_exc()
            return frame, [], 0, 0


def process_video(video_path, output_path=None, frame_skip=5, max_frames=None, progress_callback=None):
    """
    Process video file frame by frame with optimized model loading
    
    Args:
        video_path: Input video file path
        output_path: Output video file path (optional)
        frame_skip: Process every Nth frame (default: 5 for speed)
        max_frames: Maximum number of frames to process (None = all)
        progress_callback: Function(frame_number, total_frames, plates) called for each processed frame
    
    Returns:
        Dictionary with processing results
    """
    try:
        # Initialize processor (loads models once)
        processor = ALPRProcessor()
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {'error': 'Video dosyası açılamadı'}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print('Video özellikleri:')
        print('  FPS: %d' % fps)
        print('  Boyut: %dx%d' % (width, height))
        print('  Toplam frame: %d' % total_frames)
        print('  Frame skip: %d' % frame_skip)
        print('  İşlenecek frame: ~%d\n' % (total_frames // frame_skip))
        
        # Setup output video writer
        output_video = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_number = 0
        processed_frame_count = 0
        all_plates = []
        total_vehicles = 0
        total_plates = 0
        
        print('Frame işleme başlıyor...\n')
        start_time = time.time()
        last_print_time = start_time
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if needed
            if frame_number % frame_skip != 0:
                frame_number += 1
                if output_video:
                    output_video.write(frame)  # Write original frame
                continue
            
            # Check max frames limit
            if max_frames and processed_frame_count >= max_frames:
                # Write remaining frames as original
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if output_video:
                        output_video.write(frame)
                break
            
            # Process frame
            processed_frame_count += 1
            
            # Progress update every 5 seconds
            current_time = time.time()
            if current_time - last_print_time >= 5.0:
                elapsed = current_time - start_time
                fps_actual = processed_frame_count / elapsed if elapsed > 0 else 0
                print('  İşlenen: %d/%d frame (%.1f fps)' % (
                    processed_frame_count,
                    total_frames // frame_skip,
                    fps_actual
                ))
                last_print_time = current_time
            
            output_frame, plates, vehicle_count, plate_count = processor.process_frame(frame)
            
            # Collect results
            all_plates.extend(plates)
            total_vehicles += vehicle_count
            total_plates += plate_count
            
            # Write processed frame to output video
            if output_video:
                output_video.write(output_frame)
            
            # Call progress callback
            if progress_callback:
                progress_callback(processed_frame_count, total_frames // frame_skip, plates)
            
            frame_number += 1
        
        # Write remaining unprocessed frames if frame_skip > 1
        if frame_skip > 1 and output_video:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                output_video.write(frame)
        
        # Release resources
        cap.release()
        if output_video:
            output_video.release()
        
        processing_time = time.time() - start_time
        
        result = {
            'success': True,
            'total_frames': total_frames,
            'processed_frames': processed_frame_count,
            'fps': fps,
            'width': width,
            'height': height,
            'all_plates': list(set(all_plates)),  # Unique plates
            'total_vehicles': total_vehicles,
            'total_plates': total_plates,
            'processing_time': round(processing_time, 2),
            'output_path': output_path,
            'processing_fps': round(processed_frame_count / processing_time, 2) if processing_time > 0 else 0
        }
        
        print('\n' + '='*50)
        print('İşleme tamamlandı!')
        print('='*50)
        print('  İşlenen frame: %d/%d' % (processed_frame_count, total_frames))
        print('  Toplam araç: %d' % total_vehicles)
        print('  Toplam plaka: %d' % total_plates)
        print('  Benzersiz plakalar: %d' % len(result['all_plates']))
        print('  İşlem süresi: %.2f saniye' % processing_time)
        print('  İşleme hızı: %.2f frame/saniye' % result['processing_fps'])
        if output_path:
            print('  Çıktı video: %s' % output_path)
        print('='*50 + '\n')
        
        return result
        
    except Exception as e:
        error_msg = 'Video işleme hatası: %s\n%s' % (str(e), traceback.format_exc())
        print(error_msg)
        return {'error': error_msg}


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Kullanım: python video-processing-optimized.py <video_path> [output_path] [frame_skip] [max_frames]')
        print('  video_path: İşlenecek video dosyası')
        print('  output_path: Çıktı video dosyası (opsiyonel)')
        print('  frame_skip: Her N frame\'i işle (varsayılan: 5, hız için)')
        print('  max_frames: Maksimum işlenecek frame sayısı (opsiyonel)')
        sys.exit(1)
    
    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    frame_skip = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else None
    
    if not os.path.exists(video_path):
        print('HATA: Video dosyası bulunamadı: %s' % video_path)
        sys.exit(1)
    
    if output_path is None:
        # Generate output path automatically
        base_name = splitext(basename(video_path))[0]
        output_dir = os.path.dirname(video_path) or '.'
        output_path = os.path.join(output_dir, '%s_processed.mp4' % base_name)
    
    result = process_video(video_path, output_path, frame_skip, max_frames)
    
    if 'error' in result:
        print('HATA: %s' % result['error'])
        sys.exit(1)
    
    print('Başarıyla tamamlandı!')
    sys.exit(0)
