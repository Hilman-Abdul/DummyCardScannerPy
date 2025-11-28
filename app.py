import cv2
import numpy as np
import json
from flask import Flask, request, jsonify
from flask_cors import CORS # Pastikan import ini ada!
from io import BytesIO
from PIL import Image

# Import detektor
from detector import process_frame 

app = Flask(__name__)

# PASTIKAN PANGGILAN CORS INI ADA DAN BERJALAN DENGAN BAIH
# Ini akan menambahkan header 'Access-Control-Allow-Origin: *' ke semua respons
CORS(app) 

@app.route('/api/scan-ktp', methods=['POST'])
def scan_ktp():
    try:
        # Periksa apakah request memiliki file gambar
        if 'image' not in request.files:
            return jsonify({'success': False, 'message': 'No image file provided'}), 400

        image_file = request.files['image']
        
        # Baca file gambar sebagai byte
        image_bytes = image_file.read()

        # Konversi bytes ke array NumPy (frame) yang dapat diproses OpenCV
        img = Image.open(BytesIO(image_bytes)).convert('RGB')
        frame = np.array(img)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) # Konversi dari RGB ke BGR (standar OpenCV)
        
        # Panggil fungsi deteksi dari detector.py
        result, distance = process_frame(frame)

        if result:
            x, y, w, h, _ = result
            return jsonify({
                'success': True,
                'detected': True,
                'bounding_box': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                'distance_mm': round(distance, 2),
                'message': 'KTP successfully detected and bounding box returned.'
            })
        else:
            return jsonify({
                'success': True,
                'detected': False,
                'message': 'No KTP-like object detected.'
            })

    except Exception as e:
        print(f"Error during processing: {e}")
        # Jika terjadi error 500 (seperti np.int0 sebelumnya), kembalikan response yang ramah
        return jsonify({'success': False, 'message': f'Internal server error during image processing: {e}'}), 500

if __name__ == '__main__':
    # Pastikan Anda menjalankan ini dari venv setelah menginstal flask-cors
    app.run(host='0.0.0.0', port=5000, debug=True)