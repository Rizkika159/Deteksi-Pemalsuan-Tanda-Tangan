import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

EKSTENSI_GAMBAR = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

def ekstraksi_fitur_tanda_tangan(image_path, save_steps=False, output_dir="hasil_proses"):
    # a. Membaca gambar sekaligus mengubahnya ke Grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
        
    filename = os.path.basename(image_path)
    name_without_ext = os.path.splitext(filename)[0]

    # Simpan hasil Grayscale
    if save_steps:
        os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(os.path.join(output_dir, f"{name_without_ext}_1_grayscale.jpg"), img)

    # b1. Binarisasi Otsu (Invert: Tinta jadi putih 255, background jadi hitam 0)
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Simpan hasil Otsu
    if save_steps:
        cv2.imwrite(os.path.join(output_dir, f"{name_without_ext}_2_otsu_invert.jpg"), thresh)

    # b2. Auto-crop bounding box (memotong area kosong)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = thresh[y:y + h, x:x + w]
    else:
        cropped = thresh  # Jika gambar benar-benar kosong

    # Simpan hasil Crop
    if save_steps:
        cv2.imwrite(os.path.join(output_dir, f"{name_without_ext}_3_cropped.jpg"), cropped)

    # b3. Resize ke ukuran seragam 200x200 piksel
    resized = cv2.resize(cropped, (200, 200))
    
    # Simpan hasil Resize
    if save_steps:
        cv2.imwrite(os.path.join(output_dir, f"{name_without_ext}_4_resized_200x200.jpg"), resized)

    # c. Ekstraksi Fitur
    total_pixels = 200 * 200
    
    # Fitur 1: Pixel Density (Kerapatan piksel tinta)
    pixel_density = np.sum(resized > 0) / total_pixels
    
    # Fitur 2 & 3: Center of Gravity (Cx dan Cy)
    M = cv2.moments(resized)
    if M["m00"] != 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
    else:
        cx, cy = 100.0, 100.0  # Titik tengah default jika tidak ada tinta
        
    # Normalisasi Cx dan Cy ke skala 0-1
    cx_norm = cx / 200.0
    cy_norm = cy / 200.0
    
    # Fitur 4: Edge Density (Deteksi tepi Canny)
    edges = cv2.Canny(resized, 100, 200)
    edge_density = np.sum(edges > 0) / total_pixels
    
    # Simpan hasil Canny Edge
    if save_steps:
        cv2.imwrite(os.path.join(output_dir, f"{name_without_ext}_5_canny_edges.jpg"), edges)

    return [pixel_density, cx_norm, cy_norm, edge_density]

# =====================================================
# TAHAP BARU UAS : KLASIFIKASI SVM
# =====================================================
def klasifikasi_svm(df):
    kolom_fitur = ["Pixel_Density", "Cx_Norm", "Cy_Norm", "Edge_Density"]

    # a. Pisahkan fitur (X) dan label (y). Label diubah ke angka: asli = 0, palsu = 1
    X = df[kolom_fitur].values
    y = df["Label"].map({"asli": 0, "palsu": 1}).values

    # b. Bagi data: 80% latih dan 20% uji
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print("\nData latih:", len(X_latih), "| Data uji:", len(X_uji))

    # c. Standardisasi fitur (Z-Score): z = (x - mean) / std
    scaler = StandardScaler()
    X_latih = scaler.fit_transform(X_latih)
    X_uji = scaler.transform(X_uji)

    # d. Training model SVM
    model = SVC(kernel="linear", class_weight="balanced", random_state=42)
    model.fit(X_latih, y_latih)

    # e. Prediksi data uji
    y_prediksi = model.predict(X_uji)

    # f. Evaluasi (Confusion Matrix + 5 Metrik Utama: Accuracy, Precision, Recall, Spesifisitas, F1-Score)
    print("\nConfusion Matrix (baris = aktual, kolom = prediksi, urutan: asli=0, palsu=1)")
    cm = confusion_matrix(y_uji, y_prediksi)
    print(cm)

    # Ambil nilai TN, FP, FN, TP (kelas positif = palsu/1, kelas negatif = asli/0)
    tn, fp, fn, tp = cm.ravel()
    print(f"TN (asli -> asli)   : {tn}")
    print(f"FP (asli -> palsu)  : {fp}")
    print(f"FN (palsu -> asli)  : {fn}")
    print(f"TP (palsu -> palsu) : {tp}")

    # Hitung 5 metrik evaluasi utama (sesuai perhitungan manual di Excel)
    accuracy = accuracy_score(y_uji, y_prediksi)
    precision = precision_score(y_uji, y_prediksi, pos_label=1)
    recall = recall_score(y_uji, y_prediksi, pos_label=1)
    spesifisitas = tn / (tn + fp)
    f1 = f1_score(y_uji, y_prediksi, pos_label=1)

    print("\n5 METRIK EVALUASI UTAMA (Kelas Positif = palsu)")
    print(f"1. Accuracy     : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"2. Precision    : {precision:.4f} ({precision * 100:.2f}%)")
    print(f"3. Recall       : {recall:.4f} ({recall * 100:.2f}%)")
    print(f"4. Spesifisitas : {spesifisitas:.4f} ({spesifisitas * 100:.2f}%)")
    print(f"5. F1-Score     : {f1:.4f} ({f1 * 100:.2f}%)")

    print("\nClassification Report (Rincian per Kelas)")
    print(classification_report(y_uji, y_prediksi, target_names=["asli", "palsu"]))

    # g. Parameter model (dipakai untuk perhitungan manual di Excel)
    print("Bobot w        :", model.coef_[0])
    print("Intercept b    :", model.intercept_[0])
    print("Mean (latih)   :", scaler.mean_)
    print("Std (latih)    :", scaler.scale_)

    # h. Simpan gambar Confusion Matrix untuk laporan (lengkap dengan label TN/FP/FN/TP & 5 metrik)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["asli (0)", "palsu (1)"], fontsize=11)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["asli (0)", "palsu (1)"], fontsize=11)
    ax.set_xlabel("Prediksi", fontsize=12, fontweight="bold")
    ax.set_ylabel("Aktual", fontsize=12, fontweight="bold")
    ax.set_title("Confusion Matrix SVM Linear (40 Data Uji)", fontsize=13, fontweight="bold", pad=12)

    label_sel = [["TN", "FP"], ["FN", "TP"]]
    batas_warna = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            warna_teks = "white" if cm[i, j] > batas_warna else "#1F2937"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({label_sel[i][j]})",
                ha="center", va="center",
                fontsize=16, fontweight="bold", color=warna_teks,
            )

    ringkasan_metrik = (
        f"Accuracy: {accuracy * 100:.2f}%   |   Precision: {precision * 100:.2f}%   |   "
        f"Recall: {recall * 100:.2f}%\nSpesifisitas: {spesifisitas * 100:.2f}%   |   "
        f"F1-Score: {f1 * 100:.2f}%"
    )
    fig.text(0.5, 0.02, ringkasan_metrik, ha="center", va="bottom", fontsize=10, color="#1F3864",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#EDF2F8", edgecolor="#2F5597"))
    plt.tight_layout(rect=[0, 0.11, 1, 1])
    plt.savefig("confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    dataset_dir = "dataset"
    kategori = ["asli", "palsu"]
    data_fitur = []
    data_label = []
    data_file = []
    gagal = 0
    
    # SET TRUE agar gambar setiap proses tersimpan untuk bahan presentasi/screenshot
    SIMPAN_GAMBAR_PROSES = True 

    print("Mulai membaca gambar dan mengekstraksi fitur, mohon tunggu...")
    
    # Membaca gambar dari folder "asli" dan "palsu"
    for label in kategori:
        folder_path = os.path.join(dataset_dir, label)
        if not os.path.exists(folder_path):
            print(f"Error: Folder '{folder_path}' tidak ditemukan!")
            continue
            
        for filename in sorted(os.listdir(folder_path)):
            if not filename.lower().endswith(EKSTENSI_GAMBAR):
                continue
            image_path = os.path.join(dataset_dir, label, filename)
            
            # Panggil fungsi ekstraksi
            fitur = ekstraksi_fitur_tanda_tangan(image_path, save_steps=SIMPAN_GAMBAR_PROSES)
            
            if fitur is None:
                gagal += 1
                print(f"Peringatan: '{image_path}' gagal dibaca, dilewati.")
                continue
                
            data_fitur.append(fitur)
            data_label.append(label)
            data_file.append(filename)
            
    if len(data_fitur) == 0:
        print("Tidak ada gambar yang berhasil diproses.")
        return
        
    # d. Menyimpan fitur ke CSV 
    df = pd.DataFrame(data_fitur, columns=["Pixel_Density", "Cx_Norm", "Cy_Norm", "Edge_Density"])
    df.insert(0, "Nama_File", data_file)
    df["Label"] = data_label
    csv_filename = "hasil_hitungan_fitur.csv"
    df.to_csv(csv_filename, index=False)
    
    # Ringkasan hasil ekstraksi
    kolom_fitur = ["Pixel_Density", "Cx_Norm", "Cy_Norm", "Edge_Density"]
    print("\n" + "=" * 50)
    print("HASIL EKSTRAKSI FITUR (SELESAI)")
    print("=" * 50)
    print(f"Total gambar diproses : {len(df)}")
    print(f"Gambar gagal dibaca   : {gagal}")
    print(f"Jumlah per kelas      : {df['Label'].value_counts().to_dict()}")
    print(f"File fitur tersimpan  : {csv_filename}")
    
    if SIMPAN_GAMBAR_PROSES:
        print(f"\n[INFO SUKSES] Gambar hasil setiap tahapan telah disimpan di folder: 'hasil_proses/'")
        print("[INFO SUKSES] Silakan buka folder tersebut dan screenshot untuk dimasukkan ke Slide Excel presentasi Anda.")
        
    print("\n5 BARIS PERTAMA HASIL EKSTRAKSI:")
    print(df.head().to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nRATA-RATA FITUR PER KELAS:")
    print(df.groupby("Label")[kolom_fitur].mean().round(4).to_string())

    klasifikasi_svm(df)

if __name__ == "__main__":
    main()