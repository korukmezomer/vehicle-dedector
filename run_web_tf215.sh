#!/bin/bash

# TensorFlow 2.15 Ortamında Web Uygulamasını Çalıştır

echo "=========================================="
echo "ALPR Web Uygulaması - TensorFlow 2.15"
echo "=========================================="
echo ""

# Conda ortamını kontrol et
if conda env list | grep -q "alpr_tf215"; then
    echo "✅ alpr_tf215 ortamı bulundu"
    echo ""
    echo "Ortam aktif ediliyor..."
    
    # Conda initialization
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate alpr_tf215
    
    echo ""
    echo "Python versiyonu:"
    python --version
    
    echo ""
    echo "TensorFlow versiyonu:"
    python -c "import tensorflow as tf; print(tf.__version__)" 2>/dev/null || echo "TensorFlow bulunamadı!"
    
    echo ""
    echo "Web uygulaması başlatılıyor..."
    echo ""
    
    # Web uygulamasını başlat (conda ortamındaki Python'u kullan)
    # Hata mesajlarını görmek için stderr'i stdout'a yönlendir
    python web_app.py 2>&1
else
    echo "❌ alpr_tf215 ortamı bulunamadı!"
    echo ""
    echo "Ortamı oluşturmak için:"
    echo "  conda create -n alpr_tf215 python=3.11"
    echo "  conda activate alpr_tf215"
    echo "  pip install tensorflow==2.15.0 opencv-python numpy ultralytics easyocr flask"
    echo ""
    exit 1
fi

