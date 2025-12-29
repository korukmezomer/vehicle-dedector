#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Video Processing Script for ALPR
Processes video files frame by frame and creates output video with detected license plates
"""

import sys
import cv2
import numpy as np
import tempfile
import traceback
import subprocess
import os
from os.path import splitext, basename, isfile, isdir, join
from os import makedirs
import time


def process_frame(input_image, frame_number, temp_input_dir, temp_output_dir):
    """
    Process a single frame using existing project scripts
    Returns: (output_image, plates_list, vehicle_count, plate_count)
    """
    try:
        # Save frame with unique name
        frame_filename = 'frame_{:06d}.jpg'.format(frame_number)
        frame_path = os.path.join(temp_input_dir, frame_filename)
        cv2.imwrite(frame_path, input_image)
        
        # Script dizinini bul
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Step 1: Run vehicle-detection.py
        vehicle_cmd = [sys.executable, os.path.join(script_dir, 'vehicle-detection.py'), temp_input_dir, temp_output_dir]
        retcode = subprocess.call(vehicle_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=script_dir)
        if retcode != 0:
            return input_image, [], 0, 0
        
        # Check if any cars were found
        bname = splitext(frame_filename)[0]
        car_file = os.path.join(temp_output_dir, '{}_cars.txt'.format(bname))
        if not os.path.exists(car_file):
            # No vehicles found, return original frame
            return input_image, [], 0, 0
        
        # Step 2: Run license-plate-detection.py
        lp_model_path = os.path.join(script_dir, 'data/lp-detector/wpod-net_update1.h5')
        lp_cmd = [sys.executable, os.path.join(script_dir, 'license-plate-detection.py'), temp_output_dir, lp_model_path]
        subprocess.call(lp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=script_dir)
        
        # Step 3: Run license-plate-ocr.py
        ocr_cmd = [sys.executable, os.path.join(script_dir, 'license-plate-ocr.py'), temp_output_dir]
        subprocess.call(ocr_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=script_dir)
        
        # Step 4: Run gen-outputs.py to create final output
        gen_cmd = [sys.executable, os.path.join(script_dir, 'gen-outputs.py'), temp_input_dir, temp_output_dir]
        process = subprocess.Popen(gen_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=script_dir)
        stdout, stderr = process.communicate()
        if process.returncode != 0:
            return input_image, [], 0, 0
        
        # Read the output image
        output_image_path = os.path.join(temp_output_dir, '{}_output.png'.format(bname))
        if not os.path.exists(output_image_path):
            return input_image, [], 0, 0
        
        output_image = cv2.imread(output_image_path)
        if output_image is None:
            return input_image, [], 0, 0
        
        # Parse results from gen-outputs.py output
        plates = {}
        result_lines = stdout.strip().split('\n')
        for line in result_lines:
            if line and ',' in line:
                parts = line.split(',')
                if len(parts) > 1:
                    plate_text = parts[1].strip()
                    confidence = float(parts[2].strip()) if len(parts) > 2 else 0.0
                    if plate_text in plates:
                        # Update if higher confidence
                        plates[plate_text] = max(plates[plate_text], confidence)
                    else:
                        plates[plate_text] = confidence

        # Sort plates by confidence
        sorted_plates = sorted(plates.items(), key=lambda x: x[1], reverse=True)
        plates = [plate for plate, _ in sorted_plates]

        # Count vehicles and plates
        vehicle_count = 1 if os.path.exists(car_file) else 0
        plate_count = len(plates)
        
        # Clean up frame-specific files
        for f in os.listdir(temp_output_dir):
            if f.startswith(bname):
                try:
                    os.remove(os.path.join(temp_output_dir, f))
                except:
                    pass
        
        return output_image, plates, vehicle_count, plate_count
        
    except Exception as e:
        print('Frame {} işleme hatası: {}'.format(frame_number, str(e)))
        return input_image, [], 0, 0


def process_video(video_path, output_path=None, frame_skip=1, max_frames=None, progress_callback=None):
    """
    Process video file frame by frame
    
    Args:
        video_path: Input video file path
        output_path: Output video file path (optional)
        frame_skip: Process every Nth frame (1 = all frames, 2 = every other frame, etc.)
        max_frames: Maximum number of frames to process (None = all)
        progress_callback: Function(frame_number, total_frames, plates) called for each processed frame
    
    Returns:
        Dictionary with processing results
    """
    try:
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {'error': 'Video dosyası açılamadı'}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print('Video özellikleri:')
        print('  FPS: {}'.format(fps))
        print('  Boyut: {}x{}'.format(width, height))
        print('  Toplam frame: {}'.format(total_frames))
        print('  Frame skip: {}'.format(frame_skip))
        
        # Create temporary directories
        temp_input_dir = tempfile.mkdtemp()
        temp_output_dir = tempfile.mkdtemp()
        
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
        
        print('\nFrame işleme başlıyor...')
        start_time = time.time()
        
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
            print('  Frame {}/{} işleniyor...'.format(processed_frame_count, total_frames // frame_skip))
            
            output_frame, plates, vehicle_count, plate_count = process_frame(
                frame, frame_number, temp_input_dir, temp_output_dir
            )
            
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
        
        # Clean up temp directories
        import shutil
        shutil.rmtree(temp_input_dir)
        shutil.rmtree(temp_output_dir)
        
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
            'output_path': output_path
        }
        
        print('\nİşleme tamamlandı!')
        print('  İşlenen frame: {}/{}'.format(processed_frame_count, total_frames))
        print('  Toplam araç: {}'.format(total_vehicles))
        print('  Toplam plaka: {}'.format(total_plates))
        print('  Benzersiz plakalar: {}'.format(len(result['all_plates'])))
        print('  İşlem süresi: {:.2f} saniye'.format(processing_time))
        if output_path:
            print('  Çıktı video: {}'.format(output_path))
        
        return result
        
    except Exception as e:
        error_msg = 'Video işleme hatası: {}\n{}'.format(str(e), traceback.format_exc())
        print(error_msg)
        return {'error': error_msg}


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Kullanım: python video-processing.py <video_path> [output_path] [frame_skip] [max_frames]')
        print('  video_path: İşlenecek video dosyası')
        print('  output_path: Çıktı video dosyası (opsiyonel)')
        print('  frame_skip: Her N frame\'i işle (varsayılan: 1)')
        print('  max_frames: Maksimum işlenecek frame sayısı (opsiyonel)')
        sys.exit(1)
    
    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    frame_skip = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else None
    
    if not os.path.exists(video_path):
        print('HATA: Video dosyası bulunamadı: {}'.format(video_path))
        sys.exit(1)
    
    if output_path is None:
        # Generate output path automatically
        base_name = splitext(basename(video_path))[0]
        output_dir = os.path.dirname(video_path) or '.'
        output_path = os.path.join(output_dir, '{}_processed.mp4'.format(base_name))
    
    result = process_video(video_path, output_path, frame_skip, max_frames)
    
    if 'error' in result:
        print('HATA: {}'.format(result['error']))
        sys.exit(1)
    
    print('\nBaşarıyla tamamlandı!')
    sys.exit(0)
