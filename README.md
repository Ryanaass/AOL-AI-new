# Distraction Tracker (scikit-learn)

Program untuk mengklasifikasikan **tingkat distraksi mahasiswa** (rendah, sedang, tinggi) berdasarkan kebiasaan harian: media sosial, YouTube, game, jam belajar, dan pemakaian HP. Algoritma yang dipakai adalah **Decision Tree** dengan kriteria **Entropy** (Information Gain) dari scikit-learn.

Proyek akhir mata kuliah Artificial Intelligence. [Isi: nama penulis / kelompok, kampus]

## Daftar Isi

- [Cara kerja singkat](#cara-kerja-singkat)
- [Isi repository](#isi-repository)
- [Instalasi dari nol](#instalasi-dari-nol)
- [Menjalankan program](#menjalankan-program)
- [Hasil](#hasil)
- [Keterbatasan](#keterbatasan)
- [Masalah umum](#masalah-umum)

## Cara kerja singkat

1. **Membuat label.** Dataset tidak punya kolom tingkat distraksi, jadi label dibuat dari rumus skor:

   ```
   skor = 1 x media sosial + 0,5 x YouTube + 1 x game + 0,25 x HP - 0,5 x belajar
   ```

   Batas kelas memakai persentil 33% dan 67% dari skor semua data (hasilnya 5,9 dan 8,96): skor ≤ 5,9 rendah, ≤ 8,96 sedang, selebihnya tinggi.

2. **Membuat fitur.** Lima isian diringkas menjadi tiga fitur untuk pohon: `hiburan_efektif` (= 1 x media sosial + 0,5 x YouTube + 1 x game), jam belajar, dan jam HP.

3. **Melatih model.** Data dibagi 80% latih dan 20% uji. `DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=80)` dilatih dari data latih.

4. **Memprediksi.** Isian mahasiswa baru ditelusuri dari akar ke daun pohon. Hasilnya berupa tingkat distraksi, keyakinan model, jalur keputusan, dan saran.

> Persen di UI adalah **keyakinan model** (proporsi kelas terpilih di daun pohon), bukan "persentase distraksi".

## Isi repository

```
.
├── distraction_tracker_sklearn.py   # program utama
├── ui_distraction_tracker.html      # tampilan web (dibuka otomatis oleh program)
├── requirements.txt                 # daftar library
└── README.md
```

File dataset **tidak disertakan**. Unduh sendiri dari Kaggle (lihat langkah 4 di bawah).

## Instalasi dari nol

### 1. Pasang Python

Unduh Python versi 3.9 atau lebih baru dari [python.org/downloads](https://www.python.org/downloads/).

- **Windows:** saat instalasi, **centang "Add python.exe to PATH"** di jendela pertama, lalu klik Install Now.
- **macOS:** pasang dari python.org, atau dengan Homebrew: `brew install python`.
- **Linux (Ubuntu/Debian):** `sudo apt install python3 python3-pip python3-venv`.

Cek instalasi di terminal (CMD atau PowerShell di Windows):

```bash
python --version
```

Jika muncul "python is not recognized" di Windows, coba `py --version`. Di macOS dan Linux, coba `python3 --version`. Jika salah satunya berhasil, pakai perintah itu (`py` atau `python3`) di semua langkah berikutnya.

### 2. Unduh proyek

Dengan Git:

```bash
git clone https://github.com/<username>/<nama-repository>.git
cd <nama-repository>
```

Atau klik **Code → Download ZIP** di halaman GitHub, ekstrak, lalu buka foldernya di terminal.

### 3. Pasang library

Disarankan memakai virtual environment supaya library tidak tercampur dengan proyek lain.

```bash
python -m venv venv
```

Aktifkan:

| Sistem | Perintah |
|---|---|
| Windows (CMD) | `venv\Scripts\activate` |
| Windows (PowerShell) | `venv\Scripts\Activate.ps1` |
| macOS / Linux | `source venv/bin/activate` |

Jika PowerShell menolak dengan pesan tentang *execution policy*, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, lalu ulangi perintah aktivasi.

Setelah aktif, di awal baris terminal muncul `(venv)`. Lalu pasang library:

```bash
pip install -r requirements.txt
```

Ini memasang `scikit-learn` dan `pandas` (NumPy dan SciPy ikut terpasang otomatis). Cek hasilnya:

```bash
python -c "import sklearn, pandas; print(sklearn.__version__)"
```

Jika muncul nomor versi, instalasi berhasil.

### 4. Unduh dataset

Unduh dataset **Student Productivity & Distraction Dataset (20.000 baris)** dari Kaggle: [isi: link dataset Kaggle].

Taruh file `student_productivity_distraction_dataset_20000.csv` **di folder yang sama** dengan `distraction_tracker_sklearn.py`. Nama filenya harus persis seperti itu, atau tunjuk lokasinya dengan opsi `--csv` (lihat di bawah).

## Menjalankan program

Pastikan terminal berada di folder proyek (dan virtual environment aktif, jika dipakai).

| Perintah | Fungsi |
|---|---|
| `python distraction_tracker_sklearn.py` | Melatih model lalu membuka UI di browser (default) |
| `python distraction_tracker_sklearn.py ui` | Sama seperti di atas |
| `python distraction_tracker_sklearn.py train` | Melatih model dan menampilkan akurasi, precision/recall/F1, confusion matrix, pengaruh fitur, aturan pohon, dan demo |
| `python distraction_tracker_sklearn.py demo` | Menjalankan 5 skenario contoh |
| `python distraction_tracker_sklearn.py predict` | Mengisi kebiasaan harian lewat terminal |

Memakai file dataset di lokasi lain:

```bash
python distraction_tracker_sklearn.py train --csv "D:\data\dataset.csv"
```

### Memakai UI

1. Jalankan `python distraction_tracker_sklearn.py`. Tunggu beberapa detik sampai muncul alamat seperti `http://127.0.0.1:xxxxx/`.
2. Browser terbuka otomatis. Jika tidak, salin alamat itu ke browser.
3. Geser slider atau ketik jam per hari untuk lima isian, lalu lihat tingkat distraksi, keyakinan, jalur keputusan, dan saran.
4. Untuk berhenti, klik tombol **Keluar dari program** di UI, atau tekan `Ctrl + C` di terminal.

UI berjalan di komputermu sendiri (127.0.0.1) dan tidak mengirim data ke internet.

### Menjalankan di VS Code

1. `File → Open Folder`, pilih folder proyek.
2. Buka terminal bawaan dengan `` Ctrl + ` ``.
3. Jalankan perintah di tabel di atas.

Jika memakai tombol Run (segitiga) dan muncul `ModuleNotFoundError: No module named 'sklearn'`, klik versi Python di pojok kanan bawah VS Code lalu pilih interpreter yang sama dengan tempat library dipasang (misalnya `venv`).

## Hasil

Diuji dengan scikit-learn 1.9.1 dan pandas 3.0.6, split 80/20 dengan seed 42:

| Metrik | Nilai |
|---|---|
| Akurasi data uji | 87,62% |
| Akurasi data latih | 87,23% |
| Baseline (tebak kelas terbanyak) | 34,05% |
| Jumlah daun pohon | 31 |
| Pengaruh fitur | hiburan_efektif 63,5%, jam belajar 25,7%, HP 10,8% |

Akurasi latih dan uji hampir sama, jadi pohon tidak overfitting.

## Keterbatasan

- **Label berasal dari rumus**, bukan pengukuran distraksi nyata. Akurasi menunjukkan seberapa baik pohon meniru aturan pelabelan, bukan seberapa baik ia menebak distraksi sebenarnya.
- **Bobot rumus adalah asumsi** (misalnya YouTube 0,5 dan HP 0,25). Bobot bisa diubah di `BOBOT` pada `distraction_tracker_sklearn.py`.
- **Dataset kemungkinan sintetis**, sehingga polanya belum tentu mewakili mahasiswa sungguhan.

## Masalah umum

| Pesan atau gejala | Penyebab dan solusi |
|---|---|
| `python is not recognized` | Python belum ada di PATH. Pasang ulang dan centang "Add python.exe to PATH", atau pakai `py` (Windows) atau `python3` (macOS/Linux). |
| `pip is not recognized` | Pakai `python -m pip install -r requirements.txt`. |
| `ModuleNotFoundError: No module named 'sklearn'` | Library belum terpasang di Python yang dipakai. Aktifkan virtual environment lalu jalankan `pip install -r requirements.txt`. |
| `FileNotFoundError ... student_productivity_distraction_dataset_20000.csv` | File dataset belum ada di folder proyek, atau namanya berbeda. Taruh di folder yang sama atau pakai `--csv`. |
| `[!] File UI tidak ditemukan` | `ui_distraction_tracker.html` harus berada di folder yang sama dengan program. |
| Browser tidak terbuka | Salin alamat `http://127.0.0.1:...` dari terminal ke browser secara manual. |
| Halaman UI menampilkan "terputus" | Program di terminal sudah berhenti. Jalankan ulang. |

## Lisensi

[Isi: lisensi yang dipilih, misalnya MIT]
