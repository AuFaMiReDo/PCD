# Concrete Crack Segmentation — GUI PCD

Aplikasi Streamlit untuk demonstrasi segmentasi citra retakan beton dengan tampilan dashboard yang diperbarui. Metode yang dibandingkan:

1. **Adaptive Gaussian Thresholding** (`ADAPTIVE_THRESH_GAUSSIAN_C`, `THRESH_BINARY_INV`).
2. **Otsu Thresholding** (`THRESH_BINARY_INV + THRESH_OTSU`).

Aplikasi memproses satu citra pada satu waktu. Ground-truth mask bersifat opsional dan hanya digunakan sesudah prediksi dibuat, yaitu untuk evaluasi.

## Fitur

- Antarmuka dashboard dengan panel input, ringkasan citra, dan visualisasi hasil yang terpisah.
- Unggah citra beton berformat PNG, JPG/JPEG, BMP, atau TIFF.
- Unggah ground-truth mask pasangan secara opsional.
- Konversi citra RGB menjadi grayscale.
- Adaptive Gaussian dengan pilihan `blockSize` 11, 21, 31 dan `C` 2, 5, 10.
- Nilai awal parameter mengikuti hasil validation: `blockSize=11` dan `C=10`.
- Otsu Thresholding dengan ambang global otomatis.
- Visualisasi citra asli, grayscale, mask Adaptive Gaussian, mask Otsu, dan ground-truth jika tersedia.
- Penghitungan dan grafik proporsi piksel retakan.
- Jika ground-truth berukuran sama dengan citra, aplikasi menghitung TP, TN, FP, FN, Precision, Recall, F1-score, IoU, Accuracy, dan MSE diagnostik.
- Unduh citra, mask, CSV evaluasi, dan konfigurasi eksperimen dalam satu ZIP.

## Persyaratan

- Windows 10/11 (dapat disesuaikan untuk sistem operasi lain)
- Python 3.10–3.12; Python 3.11 direkomendasikan
- Koneksi internet saat pertama kali memasang dependensi

## Instalasi dan menjalankan di Windows

1. Ekstrak ZIP ke folder kerja.
2. Buka folder `PCD_Concrete_Crack_GUI` di VS Code atau terminal.
3. Buat virtual environment:

   ```powershell
   py -m venv .venv
   ```

4. Aktifkan virtual environment:

   ```powershell
   .venv\\Scripts\\activate
   ```

5. Perbarui pip dan pasang dependensi:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Jalankan aplikasi:

   ```powershell
   python -m streamlit run app.py
   ```

7. Buka alamat berikut di browser bila tidak terbuka otomatis:

   ```text
   http://localhost:8501
   ```

8. Untuk menghentikan aplikasi, tekan `Ctrl + C` pada terminal.

## Cara menggunakan

1. Pada panel kiri **Concrete Crack Analysis**, unggah satu citra beton.
2. (Opsional) Unggah ground-truth mask yang benar-benar berpasangan dengan citra tersebut.
3. Pastikan dimensi citra dan mask sama. Aplikasi **tidak** melakukan resize otomatis.
4. Pilih `blockSize` dan `C` untuk Adaptive Gaussian. Nilai awal adalah `11` dan `10`.
5. Tinjau citra asli, grayscale, dan hasil kedua metode.
6. Bila ground-truth valid tersedia, tinjau evaluasi kuantitatif.
7. Tekan **Unduh hasil analisis · ZIP** untuk menyimpan hasil.

## Konvensi dan definisi

- Kelas positif: piksel retakan (*foreground*).
- Mask prediksi ditampilkan dengan retakan berwarna putih dan latar belakang hitam.
- Ground-truth dikonversi ke grayscale lalu dibinarisasi menggunakan aturan `mask > 127`.
- TP: piksel retakan acuan yang diprediksi sebagai retakan.
- TN: piksel latar belakang acuan yang diprediksi sebagai latar belakang.
- FP: piksel latar belakang yang salah diprediksi sebagai retakan.
- FN: piksel retakan acuan yang tidak terdeteksi.
- Metrik dengan penyebut nol ditampilkan sebagai **Tidak terdefinisi**, bukan dipaksakan menjadi nol.
- MSE disertakan sebagai diagnostik tambahan; pada mask biner 0/1, nilainya setara dengan proporsi piksel yang tidak cocok.

## Batasan penggunaan

- GUI ini untuk demonstrasi satu citra pada satu waktu. Evaluasi seluruh split test (226 citra) tetap dilakukan melalui notebook eksperimen.
- Mengubah parameter di GUI tidak mengubah parameter final eksperimen pada notebook.
- Proporsi piksel bukan ukuran fisik panjang/lebar retakan dalam cm, luas fisik dalam cm², kedalaman retakan, atau penilaian keamanan struktur.
- Aplikasi ini tidak menggantikan inspeksi dan penilaian teknis oleh tenaga ahli.

## Struktur folder

```text
PCD_Concrete_Crack_GUI/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```
