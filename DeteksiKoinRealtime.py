# =====================================================
# PROJECT UAS PENGOLAHAN CITRA DIGITAL
# DETEKSI NOMINAL KOIN + ANOMALI 
# =====================================================

import cv2
import numpy as np

# =====================================================
# FUNGSI KLASIFIKASI OBJEK & NOMINAL
# =====================================================
def classify_object(roi_bgr, area):
    if roi_bgr.size == 0:
        return "ANOMALI", 0

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    
    # Ambil sampel warna dari tengah objek (menghindari warna background meja)
    center_hsv = hsv[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]
    
    if center_hsv.size == 0:
        center_hsv = hsv

    mean_hue = np.mean(center_hsv[:, :, 0])
    mean_sat = np.mean(center_hsv[:, :, 1])

    # ===============================
    # RULE 1: KOIN SILVER
    # ===============================
    if mean_sat < 60:
        # Rentang area (Kalibrasi sesuai jarak HP Anda)
        if area < 4800:
            return "100_SILVER", 100
        elif 4800 <= area < 5800:
            return "200_SILVER", 200
        else: # Area > 5800
            return "500_SILVER", 500
            
    # ===============================
    # RULE 2: KOIN EMAS (Rp 500 Kuning)
    # ===============================
    elif 10 <= mean_hue <= 50 and mean_sat >= 60:
        return "500_EMAS", 500
        
    # ===============================
    # RULE 3: ANOMALI (Tutup Botol, dll)
    # ===============================
    else:
        return "ANOMALI", 0

# =====================================================
# PROGRAM UTAMA
# =====================================================
def detect_coins_realtime():

    # PASTIKAN URL INI SESUAI DENGAN IP WEBCAM DI HP ANDA
    ip_webcam_url = "http://192.168.100.154:8080/video" 
    
    print(f"Mencoba terhubung ke: {ip_webcam_url}")
    cap = cv2.VideoCapture(ip_webcam_url)

    if not cap.isOpened():
        print("Kamera tidak dapat dibuka! Cek koneksi WiFi dan URL.")
        return

    cap.set(3, 640)
    cap.set(4, 480)

    print("=== PROGRAM DETEKSI NOMINAL KOIN & ANOMALI ===")
    print("Tekan 'q' pada keyboard untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        original = frame.copy()

        # =====================================================
        # PREPROCESSING & DETEKSI TEPI (SENSITIVITAS TINGGI)
        # =====================================================
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)

        # Nilai Canny diturunkan menjadi 20 & 80 agar garis tepi tutup botol pucat terbaca
        edges = cv2.Canny(blur, 20, 80) 
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed_edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_rupiah = 0
        count_koin = 0
        count_anomali = 0

        for c in contours:
            area = cv2.contourArea(c)

            # Filter ukuran debu/noise vs objek sebenarnya
            if 1000 < area < 25000:
                peri = cv2.arcLength(c, True)
                if peri == 0: continue
                
                # Cek tingkat kebulatan (Mentoleransi sudut kemiringan kamera)
                circularity = 4 * np.pi * (area / (peri * peri))

                # Toleransi kebulatan dilonggarkan ke 0.60 agar tutup botol terbaca
                if 0.60 < circularity <= 1.2:
                    
                    x, y, w, h = cv2.boundingRect(c)
                    aspect_ratio = float(w) / h
                    
                    # Memastikan bentuk Bounding Box kotak, bukan persegi panjang
                    if 0.8 <= aspect_ratio <= 1.2:
                        roi_bgr = frame[y:y+h, x:x+w]

                        # Klasifikasi koin/anomali
                        jenis, nominal = classify_object(roi_bgr, area)
                        
                        if "100" in jenis:
                            warna = (200, 200, 200) # Abu-abu
                            teks = "Rp 100"
                            total_rupiah += 100
                            count_koin += 1
                        elif "200" in jenis:
                            warna = (255, 255, 255) # Putih
                            teks = "Rp 200"
                            total_rupiah += 200
                            count_koin += 1
                        elif "500_SILVER" in jenis:
                            warna = (255, 150, 150) # Agak kebiruan
                            teks = "Rp 500"
                            total_rupiah += 500
                            count_koin += 1
                        elif "500_EMAS" in jenis:
                            warna = (0, 215, 255) # Kuning Emas
                            teks = "Rp 500"
                            total_rupiah += 500
                            count_koin += 1
                        else:
                            warna = (0, 0, 255) # Merah
                            teks = "ANOMALI"
                            count_anomali += 1

                        # Gambar lingkar kontur dan teks di layar
                        cv2.drawContours(original, [c], -1, warna, 3)
                        cv2.putText(original, teks, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)
                        cv2.putText(original, f"Area: {int(area)}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # =====================================================
        # TAMPILKAN PANEL INFORMASI (HUD)
        # =====================================================
        cv2.rectangle(original, (0, 0), (640, 80), (0, 0, 0), -1)
        
        cv2.putText(original, f"Total Koin: {count_koin} | Anomali: {count_anomali}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(original, f"TOTAL: Rp {total_rupiah}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.imshow("Deteksi Nominal Koin", original)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_coins_realtime()