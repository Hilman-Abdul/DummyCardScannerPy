import cv2
import numpy as np
import sys
import json 

# --- KONFIGURASI DETEKSI KARTU (Fokus Jarak Dekat) ---
# MIN_AREA_RATIO: Dibuat lebih KECIL (misalnya 150),
# Ini akan membuat MIN_AREA menjadi LEBIH BESAR.
# Artinya, hanya objek BESAR di JANGKAUAN DEKAT yang akan diproses.
MIN_AREA_RATIO = 150 

# Rentang Aspect Ratio diperluas (Universal Card)
ASPECT_RATIO_MIN = 1.1 
ASPECT_RATIO_MAX = 2.5
# Threshold Canny yang lebih rendah untuk menangkap lebih banyak tepi
CANNY_THRESHOLD_1 = 50 
CANNY_THRESHOLD_2 = 150 

def process_frame(frame):
    
    h, w = frame.shape[:2]
    # MIN_AREA sekarang akan menjadi nilai yang lebih besar (misal: 600*800/150 = 3200 pixel)
    MIN_AREA = (h * w) / MIN_AREA_RATIO
    
    # Pre-processing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0) 
    
    # Deteksi tepi
    edged = cv2.Canny(blur, CANNY_THRESHOLD_1, CANNY_THRESHOLD_2)
    
    # Operasi: Dilasi untuk menutup celah pada tepi yang terdeteksi
    kernel = np.ones((5, 5), np.uint8)
    edged = cv2.dilate(edged, kernel, iterations=1) 

    # Temukan Kontur
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_bbox = None
    max_area_found = 0 

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            # Kontur yang terlalu kecil (seperti noise background) dilewati
            continue
            
        perimeter = cv2.arcLength(cnt, True)
        # Aproksimasi (0.025)
        approx = cv2.approxPolyDP(cnt, 0.025 * perimeter, True) 
        
        # Cek Bentuk (Harus 4 sudut untuk kartu)
        if len(approx) == 4:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            
            # Normalisasi w dan h untuk memastikan w > h (agar rasio selalu >= 1)
            if h_box > w_box:
                w_box, h_box = h_box, w_box 
            
            aspect_ratio = float(w_box) / h_box
            
            if aspect_ratio < ASPECT_RATIO_MIN or aspect_ratio > ASPECT_RATIO_MAX:
                # Rasio tidak sesuai kartu, lewati
                continue
            
            # Jika lolos semua cek (4 sudut, rasio, dan area besar)
            if area > max_area_found:
                max_area_found = area
                best_bbox = (x, y, w_box, h_box, area) 
            
    if best_bbox:
        return best_bbox, max_area_found
    else:
        return None, None