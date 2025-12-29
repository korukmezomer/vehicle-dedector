#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv11/v12 Test Script
Ultralytics YOLO modellerini test eder
"""

import sys

print("=" * 60)
print("YOLOv11/v12 Model Test Script")
print("=" * 60)

# Python versiyonu kontrolü
print("\nPython Version: {}".format(sys.version))

# Ultralytics YOLO kontrolü
try:
    from ultralytics import YOLO
    print("✅ Ultralytics YOLO yüklü!")
except ImportError:
    print("❌ Ultralytics YOLO yüklü değil!")
    print("\nKurulum için:")
    print("  pip install ultralytics")
    print("  veya")
    print("  pip3 install ultralytics")
    sys.exit(1)

# Model testi
print("\n" + "=" * 60)
print("Model Testi")
print("=" * 60)

models_to_test = [
    'yolo12n.pt',  # Nano (en hızlı)
    'yolo12s.pt',  # Small
    'yolo12m.pt',  # Medium
    'yolo12l.pt',  # Large
    'yolo12x.pt',  # XLarge (en iyi)
    'yolo11n.pt',  # YOLOv11 Nano
    'yolo11s.pt',  # YOLOv11 Small
    'yolo11m.pt',  # YOLOv11 Medium
    'yolo11l.pt',  # YOLOv11 Large
    'yolo11x.pt',  # YOLOv11 XLarge
    'yolov8n.pt',  # YOLOv8 Nano
    'yolov8s.pt',  # YOLOv8 Small
    'yolov8m.pt',  # YOLOv8 Medium
    'yolov8l.pt',  # YOLOv8 Large
    'yolov8x.pt',  # YOLOv8 XLarge
]

print("\nMevcut modelleri test ediyor...")
print("-" * 60)

available_models = []

for model_name in models_to_test:
    try:
        print("  🔍 {} test ediliyor...".format(model_name), end=" ")
        model = YOLO(model_name)
        print("✅ BAŞARILI")
        available_models.append(model_name)
    except Exception as e:
        print("❌ BAŞARISIZ: {}".format(str(e)[:50]))

print("\n" + "=" * 60)
print("Sonuç")
print("=" * 60)

if available_models:
    print("\n✅ Kullanılabilir modeller:")
    for model in available_models:
        print("  - {}".format(model))
    print("\n💡 Sistem otomatik olarak ilk kullanılabilir modeli seçecek.")
    print("   Öncelik sırası: YOLOv12 > YOLOv11 > YOLOv8")
else:
    print("\n❌ Hiçbir model yüklenemedi!")
    print("\nModeller ilk kullanımda otomatik indirilir.")
    print("İnternet bağlantınızı kontrol edin.")

print("\n" + "=" * 60)

