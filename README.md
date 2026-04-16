# AITF Pipeline Project

Repository ini berisi seluruh pipeline untuk pengembangan model bahasa, mulai dari pengumpulan data, tahap pelatihan (Continuous Pre-Training), hingga evaluasi performa model (Testing). Pipeline ini sudah dikonfigurasi agar bisa berjalan di server mandiri maupun di platform seperti Google Colab.

## Struktur Direktori

Berikut adalah penjelasan mengenai setiap folder dan isinya:

### 1. CRAWL/
Berisi kumpulan script untuk mengambil data dari berbagai sumber di internet dan membersihkannya. Proses pembersihan data (contohnya menggunakan `data_cleaner_v2.py`) merupakan langkah awal agar data mentah menjadi data berkualitas yang formatnya siap pakai untuk training.

### 2. TRAINING/
Folder ini adalah inti untuk proses Continuous Pre-Training (CPT).
- `1_CPT_forserver_testing_mkn-1.py`: Script berformat Python murni untuk menjalankan CPT di mesin server. Script ini sudah dilengkapi dukungan QLoRA, integrasi laporan Weights & Biases (WandB), serta pengaturan untuk mencegah "catastrophic forgetting". Parameter `GENERAL_DATA_SIZE` bisa diatur untuk menggabungkan data domain spesifik dengan data umum (seperti Wikipedia).
- `CPT_scrap.ipynb`: Versi notebook Jupyter dari proses CPT. Lebih praktis untuk dijalankan secara bertahap atau dijalankan di Google Colab.
- `.env`: File konfigurasi rahasia untuk menyimpan API Key (perlu dibuat manual, detailnya ada di panduan instalasi).

### 3. Tambahan/
Bagian ini fokus pada evaluasi. Berisi script untuk membandingkan kemampuan model dasar (base model) dengan model hasil CPT kamu.
- `Testing_score05B.py`: Digunakan untuk memuat dan menguji model berukuran 0.5B. Pengujian mencakup skor kefasihan bahasa (Perplexity), serta tes penalaran menggunakan dataset MMLU dan XCOPA (bahasa Indonesia).
- `Testing_score9B.py`: Fungsinya sama seperti script di atas, namun dikhususkan atau dioptimasi untuk memuat model berukuran 9B.

## Persiapan Environment

Sebelum menjalankan script training atau testing yang butuh akses internet (seperti WandB atau Hugging Face Hub), atur kredensial kamu dengan aman agar tidak menyebar ke dalam kode.

Buat file baru bernama `.env` di dalam folder `TRAINING/` dan salin format berikut:

```env
# Hugging Face Token (pastikan role-nya adalah WRITE jika ingin push model)
HF_TOKEN=hf_token_kamu_di_sini

# Weights & Biases API Key untuk tracking grafik training
WANDB_API_KEY=wandb_api_key_kamu_di_sini
```

Script akan otomatis membaca file ini menggunakan library python-dotenv.

## Panduan Penggunaan

### Langkah 1: Persiapan Data
Jalankan script di folder `CRAWL` untuk mengumpulkan dan membersihkan data. Pastikan output yang dihasilkan menggunakan format JSONL untuk training (tiap baris mewakili satu teks dokumen) dan format JSON list-of-dict untuk file evaluasi (berisi pertanyaan dan jawaban).

### Langkah 2: Proses Training
Masuk ke pengaturan di dalam file `TRAINING/1_CPT_forserver_testing_mkn-1.py` atau `CPT_scrap.ipynb`. Sesuaikan alamat (path) letak data JSONL kamu. Atur juga persentase penggabungan data Wikipedia untuk menjaga ingatan dasar model.

Lalu jalankan di terminal server:
```bash
cd TRAINING
python 1_CPT_forserver_testing_mkn-1.py
```

### Langkah 3: Pengujian Model
Jika training sudah beres (atau jika kamu ingin mengukur kinerja awal model sebelum ditraining), gunakan script yang ada di folder Tambahan. Siapkan dua file JSON yang masing-masing berisi dataset tanya-jawab domain spesifik dan dataset umum.

Jalankan perintah pengujian:
```bash
cd Tambahan
python Testing_score05B.py --dataset_domain path/ke/pengujian_domain.json --dataset_general path/ke/pengujian_general.json
```
Ganti nama script menjadi `Testing_score9B.py` apabila yang diuji adalah model besar berukuran 9B. Tunggu hingga proses selesai, hasil akhirnya akan dicetak dalam bentuk tabel di layar console dan disimpan sebagai laporan berformat JSON.
