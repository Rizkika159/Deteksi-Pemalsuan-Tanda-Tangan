import os
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# =====================================================
# 1. FUNGSI EKSTRAKSI FITUR & PREPROCESSING GAMBAR
# =====================================================
def proses_gambar_tanda_tangan(image_path):
    """Membaca gambar, melakukan preprocessing, dan mengekstraksi 4 fitur."""
    # a. Baca gambar dalam mode Grayscale
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        return None, None

    # b1. Binarisasi Otsu (Invert: tinta jadi putih 255, background jadi hitam 0)
    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # b2. Auto-crop bounding box (memotong area kosong)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = thresh[y:y + h, x:x + w]
    else:
        cropped = thresh

    # b3. Resize ke ukuran seragam 200x200 piksel
    resized = cv2.resize(cropped, (200, 200))

    # c. Ekstraksi 4 Fitur
    total_pixels = 200 * 200

    # Fitur 1: Pixel Density
    pixel_density = np.sum(resized > 0) / total_pixels

    # Fitur 2 & 3: Center of Gravity (Cx_Norm, Cy_Norm)
    M = cv2.moments(resized)
    if M["m00"] != 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
    else:
        cx, cy = 100.0, 100.0
    cx_norm = cx / 200.0
    cy_norm = cy / 200.0

    # Fitur 4: Edge Density (Canny Edge)
    edges = cv2.Canny(resized, 100, 200)
    edge_density = np.sum(edges > 0) / total_pixels

    fitur = [pixel_density, cx_norm, cy_norm, edge_density]
    tahapan = {
        "1. Grayscale": img_gray,
        "2. Otsu Invert": thresh,
        "3. Cropped": cropped,
        "4. Resize 200x200": resized,
        "5. Canny Edge": edges,
    }
    return fitur, tahapan


# =====================================================
# 2. FUNGSI MELATIH MODEL SVM & MENGHITUNG EVALUASI
# =====================================================
def latih_model_svm(csv_path="hasil_hitungan_fitur.csv"):
    """Melatih model SVM dari file CSV fitur dan mengembalikan model, scaler, serta metrik."""
    df = pd.read_csv(csv_path)
    kolom_fitur = ["Pixel_Density", "Cx_Norm", "Cy_Norm", "Edge_Density"]

    X = df[kolom_fitur].values
    y = df["Label"].map({"asli": 0, "palsu": 1}).values

    # Bagi data: 80% latih dan 20% uji (40 data uji)
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardisasi fitur (Z-Score)
    scaler = StandardScaler()
    X_latih_scaled = scaler.fit_transform(X_latih)
    X_uji_scaled = scaler.transform(X_uji)

    # Latih model SVM Linear
    model = SVC(kernel="linear", class_weight="balanced", random_state=42)
    model.fit(X_latih_scaled, y_latih)

    # Evaluasi pada data uji
    y_prediksi = model.predict(X_uji_scaled)
    cm = confusion_matrix(y_uji, y_prediksi)
    tn, fp, fn, tp = cm.ravel()

    metrik = {
        "jumlah_uji": len(y_uji),
        "accuracy": accuracy_score(y_uji, y_prediksi),
        "precision": precision_score(y_uji, y_prediksi, pos_label=1),
        "recall": recall_score(y_uji, y_prediksi, pos_label=1),
        "specificity": tn / (tn + fp),
        "f1_score": f1_score(y_uji, y_prediksi, pos_label=1),
    }
    return model, scaler, metrik


# =====================================================
# 3. APLIKASI GUI TKINTER
# =====================================================
class AplikasiDeteksiTandaTangan:
    def __init__(self, root):
        self.root = root
        self.root.title("Deteksi Keaslian Tanda Tangan - SVM")
        self.root.geometry("950x650")
        self.root.configure(bg="#F4F6F9")

        # Muat dan latih model saat aplikasi dibuka
        try:
            self.model, self.scaler, self.metrik = latih_model_svm("hasil_hitungan_fitur.csv")
        except Exception as e:
            messagebox.showerror("Error", f"Gagal memuat dataset fitur:\n{e}")
            self.root.destroy()
            return

        self.image_refs = []  # Menyimpan referensi gambar agar tidak terhapus oleh garbage collector
        self.buat_tampilan()

    def buat_tampilan(self):
        # --- Header ---
        header = tk.Frame(self.root, bg="#1F3864", pady=15)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Sistem Deteksi Keaslian Tanda Tangan (SVM)",
            font=("Segoe UI", 16, "bold"),
            fg="white",
            bg="#1F3864",
        ).pack()

        # --- Tombol Aksi ---
        frame_tombol = tk.Frame(self.root, bg="#F4F6F9", pady=15)
        frame_tombol.pack()

        tk.Button(
            frame_tombol,
            text="Upload & Deteksi Tanda Tangan",
            font=("Segoe UI", 11, "bold"),
            bg="#2F5597",
            fg="white",
            padx=16,
            pady=8,
            cursor="hand2",
            command=self.pilih_dan_deteksi,
        ).pack(side="left", padx=10)

        tk.Button(
            frame_tombol,
            text="Lihat Evaluasi Model",
            font=("Segoe UI", 11, "bold"),
            bg="#1E7E34",
            fg="white",
            padx=16,
            pady=8,
            cursor="hand2",
            command=self.buka_jendela_evaluasi,
        ).pack(side="left", padx=10)

        # --- Nama File & Hasil Prediksi ---
        self.label_file = tk.Label(
            self.root, text="Belum ada gambar yang dipilih", font=("Segoe UI", 10), bg="#F4F6F9", fg="#555"
        )
        self.label_file.pack()

        self.label_hasil = tk.Label(
            self.root,
            text="HASIL DETEKSI: -",
            font=("Segoe UI", 18, "bold"),
            bg="#F4F6F9",
            fg="#333",
            pady=10,
        )
        self.label_hasil.pack()

        # --- Nilai 4 Fitur ---
        frame_fitur = tk.LabelFrame(
            self.root, text="Nilai Ekstraksi 4 Fitur", font=("Segoe UI", 10, "bold"), bg="white", padx=20, pady=10
        )
        frame_fitur.pack(padx=20, pady=5, fill="x")

        self.label_fitur = tk.Label(
            frame_fitur,
            text="Pixel Density: -   |   Cx_Norm: -   |   Cy_Norm: -   |   Edge Density: -",
            font=("Consolas", 11),
            bg="white",
            fg="#1F2937",
        )
        self.label_fitur.pack()

        # --- Tahapan Preprocessing ---
        self.frame_tahapan = tk.LabelFrame(
            self.root, text="Tahapan Preprocessing Gambar", font=("Segoe UI", 10, "bold"), bg="white", padx=10, pady=15
        )
        self.frame_tahapan.pack(padx=20, pady=15, fill="both", expand=True)

        self.label_info_tahapan = tk.Label(
            self.frame_tahapan,
            text="Silakan upload gambar tanda tangan untuk melihat tahapan preprocessing.",
            font=("Segoe UI", 10),
            bg="white",
            fg="#777",
        )
        self.label_info_tahapan.pack(expand=True)

    def pilih_dan_deteksi(self):
        # Buka dialog pilih file gambar
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar Tanda Tangan",
            filetypes=[("File Gambar", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not file_path:
            return

        # Proses gambar & ekstrak fitur
        fitur, tahapan = proses_gambar_tanda_tangan(file_path)
        if fitur is None:
            messagebox.showerror("Error", "Gambar gagal dibaca!")
            return

        # Prediksi menggunakan model SVM
        fitur_scaled = self.scaler.transform([fitur])
        prediksi = self.model.predict(fitur_scaled)[0]

        # Update label file dan hasil prediksi
        self.label_file.config(text=f"File: {os.path.basename(file_path)}")
        if prediksi == 0:
            self.label_hasil.config(text="HASIL DETEKSI: TANDA TANGAN ASLI", fg="#1E7E34")
        else:
            self.label_hasil.config(text="HASIL DETEKSI: TANDA TANGAN PALSU", fg="#C82333")

        # Update nilai 4 fitur
        self.label_fitur.config(
            text=(
                f"Pixel Density: {fitur[0]:.4f}   |   "
                f"Cx_Norm: {fitur[1]:.4f}   |   "
                f"Cy_Norm: {fitur[2]:.4f}   |   "
                f"Edge Density: {fitur[3]:.4f}"
            )
        )

        # Tampilkan 5 gambar tahapan preprocessing
        for widget in self.frame_tahapan.winfo_children():
            widget.destroy()
        self.image_refs.clear()

        for judul, img_cv in tahapan.items():
            kotak = tk.Frame(self.frame_tahapan, bg="white", padx=8)
            kotak.pack(side="left", expand=True)

            # Konversi gambar OpenCV (Grayscale) ke format Tkinter
            img_pil = Image.fromarray(img_cv)
            img_pil.thumbnail((155, 155))
            img_tk = ImageTk.PhotoImage(img_pil)
            self.image_refs.append(img_tk)

            tk.Label(kotak, image=img_tk, bg="#E5E7EB", relief="solid", bd=1).pack()
            tk.Label(kotak, text=judul, font=("Segoe UI", 9, "bold"), bg="white", pady=5).pack()

    def buka_jendela_evaluasi(self):
        # Buka jendela baru untuk evaluasi model
        jendela = tk.Toplevel(self.root)
        jendela.title("Evaluasi Model SVM")
        jendela.geometry("560x620")
        jendela.configure(bg="white")

        tk.Label(
            jendela,
            text=f"Evaluasi Model SVM ({self.metrik['jumlah_uji']} Data Uji)",
            font=("Segoe UI", 14, "bold"),
            bg="white",
            fg="#1F3864",
            pady=12,
        ).pack()

        # Tampilkan 5 metrik utama
        teks_metrik = (
            f"Accuracy    : {self.metrik['accuracy']:.4f} ({self.metrik['accuracy'] * 100:.2f}%)\n"
            f"Precision   : {self.metrik['precision']:.4f} ({self.metrik['precision'] * 100:.2f}%)\n"
            f"Recall      : {self.metrik['recall']:.4f} ({self.metrik['recall'] * 100:.2f}%)\n"
            f"Specificity : {self.metrik['specificity']:.4f} ({self.metrik['specificity'] * 100:.2f}%)\n"
            f"F1-Score    : {self.metrik['f1_score']:.4f} ({self.metrik['f1_score'] * 100:.2f}%)"
        )
        tk.Label(
            jendela,
            text=teks_metrik,
            font=("Consolas", 11),
            bg="#EDF2F8",
            fg="#1F2937",
            justify="left",
            padx=20,
            pady=12,
            relief="groove",
            bd=1,
        ).pack(pady=5)

        # Tampilkan gambar Confusion Matrix
        cm_path = "confusion_matrix.png"
        if os.path.exists(cm_path):
            img_cm = Image.open(cm_path)
            img_cm.thumbnail((460, 380))
            img_cm_tk = ImageTk.PhotoImage(img_cm)
            lbl_cm = tk.Label(jendela, image=img_cm_tk, bg="white")
            lbl_cm.image = img_cm_tk  # Simpan referensi gambar
            lbl_cm.pack(pady=12)
        else:
            tk.Label(
                jendela, text="File confusion_matrix.png tidak ditemukan.", font=("Segoe UI", 10), bg="white", fg="red"
            ).pack(pady=20)


if __name__ == "__main__":
    root = tk.Tk()
    app = AplikasiDeteksiTandaTangan(root)
    root.mainloop()
