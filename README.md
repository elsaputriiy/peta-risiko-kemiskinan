# Web Klasifikasi Tingkat Kemiskinan (Flask)

Web ini menampilkan prediksi tingkat kemiskinan kabupaten/kota dari model Random Forest, SVM, dan Decision Tree.
Semua file `.pkl` di folder `models/` dimuat otomatis, jadi model anggota lain cukup ditaruh di folder itu.

## Isi folder

```
web-kemiskinan/
├── app.py                 otak web: memuat model, validasi input, prediksi, halaman
├── riwayat.py             penyimpanan riwayat prediksi (SQLite, otomatis dibuat)
├── ikon.py                ikon Lucide (lisensi ISC) dalam bentuk SVG
├── konten.py              teks penjelasan model, seleksi fitur, dan indikator untuk Beranda
├── requirements.txt       daftar library Python
├── package.json           perintah untuk compile Tailwind
├── models/                taruh rf.pkl, svm.pkl, dt.pkl di sini
├── data/                  data_referensi.csv, dan riwayat.db yang dibuat otomatis
├── templates/             halaman HTML (Jinja)
│   └── _komponen.html     potongan yang dipakai ulang: tab model, isian, skala risiko, panel hasil
└── static/
    ├── src/input.css      SUMBER tampilan: warna, huruf, komponen, mode gelap (edit di sini)
    ├── css/output.css     hasil compile Tailwind (jangan diedit langsung)
    └── fonts/             DM Sans dan Gelasio (lisensi OFL), jadi web tetap rapi tanpa internet
```

Halaman:

0. **Beranda** (halaman pertama saat web dibuka): tentang web, cara kerja, arti label, penjelasan tiap model,
   dan arti setiap indikator beserta kegunaannya. Teksnya diubah di `konten.py`.
1. **Prediksi daerah**: pilih provinsi dan kab/kota, angka terisi otomatis dan bisa diubah untuk simulasi.
2. **Input manual**: form indikator, pilih model anggota lewat tab, atau nyalakan "Bandingkan semua model".
3. **Riwayat prediksi**: semua prediksi tersimpan otomatis. Ada ringkasan, pencarian, saringan, urutkan kolom,
   hapus satu atau banyak, dan halaman detail per prediksi.
4. **Prioritas provinsi**: kab/kota dalam satu provinsi diurutkan dari risiko tertinggi.
5. **Perbandingan model**: metrik ketiga model dan isi tiap model.
6. **Tentang**: sumber data, arti label, metode, keterbatasan.

Menu ada di panel gelap yang mengambang di kiri (di HP menjadi dock di bawah). Nama menu muncul saat ikon di-hover.
Tombol matahari/bulan di kanan atas mengganti mode terang dan gelap. Pilihan disimpan di browser.
Untuk mengosongkan riwayat, matikan web lalu hapus file `data/riwayat.db`.

## Tampilan dengan Tailwind CSS v4

File `static/css/output.css` sudah di-compile, jadi web **langsung bisa dijalankan** tanpa Node.js dan tanpa internet.

Kalau mengubah kelas di template atau `static/src/input.css`, compile ulang:

```bash
npm install          # sekali saja, butuh Node.js
npm run dev          # compile otomatis setiap file disimpan (biarkan terminal ini terbuka)
npm run build        # compile sekali dan diperkecil, jalankan sebelum presentasi
```

Jalankan `python app.py` di terminal lain. Kalau tampilan tidak berubah, muat ulang browser dengan Cmd + Shift + R.

### Palet dan token

Palet: Racing Green `#05513D`, Championship White `#F1F1EE`, Off-Black `#1A191B`, Acid Green `#8FFE09`.
Setiap token punya nilai terang dan gelap di `input.css`, jadi cukup pakai nama tokennya, tidak perlu `dark:`.

| Token | Contoh kelas | Dipakai untuk |
|---|---|---|
| `latar`, `permukaan`, `permukaan-2` | `bg-latar`, `bg-permukaan` | latar halaman, kartu, kepala tabel |
| `tinta`, `pudar` | `text-tinta`, `text-pudar` | teks utama dan keterangan |
| `garis`, `garis-tegas` | `border-garis` | garis tipis dan garis isian |
| `hijau`, `hijau-teks`, `hijau-muda` | `bg-hijau`, `text-hijau-teks` | tombol utama, tautan, risiko tidak tinggi. Di mode gelap berubah menjadi Acid Green |
| `racing`, `asam` | `bg-racing text-asam` | aksen merek: logo, menu aktif, lencana "Terbaik" |
| `tinggi`, `tinggi-muda` | `text-tinggi`, `bg-tinggi-muda` | **khusus** risiko tinggi |
| `waspada`, `waspada-muda` | `text-waspada` | peringatan dan angka yang diubah |
| `font-sans` (DM Sans), `font-merek` (Gelasio italic) | | teks / nama aplikasi |

### Komponen siap pakai

| Kebutuhan | Kelas |
|---|---|
| Kotak putih bersudut bulat | `kartu` |
| Isian dengan label di garis atas | `<div class="bidang"><label>..</label>{{ ikon(..) }}<input></div>` |
| Tombol utama / bergaris / teks | `tombol` / `tombol-garis` / `tombol-teks` |
| Pesan | `pesan pesan-salah`, `pesan pesan-waspada`, `pesan pesan-ok` |
| Lencana | `lencana lencana-tinggi`, `lencana-rendah`, `lencana-seri`, `lencana-terbaik` |
| Tabel | `<table class="tabel">` di dalam `kartu` |
| Judul halaman | `judul-halaman`, `sub-halaman` |
| Ikon | `{{ ikon('riwayat', 'size-5') }}`, daftar nama ada di `ikon.py` |
| Ikon dalam kotak berwarna | `{{ ubin('riwayat', 'besar'/'sedang'/'kecil', 'merek'/'lembut'/'netral'/'bahaya') }}` |
| Kepala halaman (jejak, ikon, judul, keterangan) | `{{ kepala_halaman('riwayat', 'Judul', 'Keterangan', jejak=[...]) }}` |
| Judul bagian | `{{ judul_bagian('lapisan', 'Judul bagian', 'Keterangan') }}` |

Ukuran ikon baku: sidebar dan kepala halaman 24px (`size-6`), judul bagian dan isian 20px (`size-5`),
teks dan tombol kecil 16px (`size-4`). Setiap halaman baru diawali `kepala_halaman` supaya seragam.

### Aturan gaya

- Pakai token di atas saja. Jangan memakai warna bawaan Tailwind seperti `blue-500` atau `gray-100`.
- Merah (`tinggi`) hanya untuk risiko tinggi. Acid Green hanya untuk aksen kecil, jangan untuk latar besar di mode terang.
- Huruf kapital hanya di awal kalimat. Jangan membuat label huruf kapital semua.
- Teks tombol menyebut aksinya, misalnya "Hitung risiko", bukan "Submit".
- Animasi hanya untuk respons aksi pengguna: sidebar melebar, titik skala bergeser, ikon tema berputar.

Saat vibe coding, tempel bagian ini ke prompt, contoh:
*"Ikuti aturan di bagian 'Tampilan dengan Tailwind CSS v4' di README. Pakai token dan komponen yang sudah ada."*

---

## Langkah 1. Siapkan file dari Google Colab

### a. Data referensi (untuk isi otomatis)

Jalankan di Colab, setelah `df` dibaca:

```python
df.to_csv('/content/drive/My Drive/tubes/data_referensi.csv', index=False)
```

Unduh file itu dan taruh di `data/data_referensi.csv`.
Nama kolom **jangan diubah**, karena web mencocokkan nama kolom persis dengan nama fitur di model.

Kalau nanti ada data BPS terbaru, cukup ganti isi CSV ini dengan nama kolom yang sama. Kode web tidak perlu diubah.

### b. File model (format wajib untuk semua anggota)

Jalankan di Colab setelah model terbaik didapat. Contoh untuk Random Forest:

```python
import joblib
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, accuracy_score

h = hasil_semua['MRMR']                     # metode terbaik
kolom = h['ranking'][:h['k']]
model_terbaik = h['model'].best_estimator_
X_test_best = X_test[:, kolom]

pred  = model_terbaik.predict(X_test_best)
proba = model_terbaik.predict_proba(X_test_best)[:, 1]

paket_model = {
    'algoritma': 'Random Forest',           # 'SVM' / 'Decision Tree'
    'model': model_terbaik,                 # SVM: WAJIB Pipeline(scaler + SVC)
    'fitur': h['fitur'],                    # nama kolom persis seperti dataset, sesuai urutan input model
    'min_latih': X_train[:, kolom].min(axis=0),
    'max_latih': X_train[:, kolom].max(axis=0),
    'metode_seleksi': 'MRMR',
    'params': h['params'],
    'metrik': {
        'f1_cv': h['f1_cv'],
        'f1_test': f1_score(y_test, pred),
        'recall_test': recall_score(y_test, pred),
        'precision_test': precision_score(y_test, pred),
        'roc_auc_test': roc_auc_score(y_test, proba),
        'akurasi_test': accuracy_score(y_test, pred),
    },
}
joblib.dump(paket_model, '/content/drive/My Drive/tubes/rf.pkl')   # svm.pkl / dt.pkl
```

Unduh file `.pkl` dan taruh di folder `models/`.

**Catatan untuk anggota SVM dan Decision Tree**

- Setelan harus sama: `test_size=0.3`, `random_state=0`, `stratify=y`, scoring `f1`.
- P0, Provinsi, dan Kab/Kota **tidak** dipakai sebagai fitur.
- **SVM wajib disimpan dalam `Pipeline` bersama scaler-nya**, contoh:
  `Pipeline([('scaler', StandardScaler()), ('svm', SVC(probability=True))])`.
  Kalau scaler tidak ikut tersimpan, angka dari web tidak di-scaling dan prediksinya kacau.
- SVM butuh `probability=True` supaya web bisa menampilkan persentase risiko.
- Kalau model dilatih dengan DataFrame (bukan array), tidak masalah. Web otomatis menyesuaikan.
- Kalau ada kolom yang ditransformasi log sebelum dilatih (misalnya PDRB), simpan namanya di `'log_cols'`.
  Web akan menerapkan `np.log1p` ke kolom itu sebelum memprediksi.
- `min_latih` dan `max_latih` boleh berupa array (urut sesuai `fitur`) atau dict `{nama fitur: nilai}`.
- Nama file harus berakhiran `.pkl`. File seperti `rf.pkl copy` tidak akan dimuat.

---

## Langkah 2. Samakan versi library

File `.pkl` sensitif terhadap versi scikit-learn. Cek versi di Colab:

```python
import sklearn; print(sklearn.__version__)
```

Lalu ubah baris `scikit-learn` di `requirements.txt`, misalnya menjadi `scikit-learn==1.6.1`.

## Langkah 3. Jalankan di laptop

```bash
cd web-kemiskinan
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Buka `http://127.0.0.1:5000` di browser.

Di terminal akan muncul pesan seperti `[OK] rf.pkl dimuat: Random Forest (4 fitur)`.
Kalau muncul `[PERINGATAN] ... gagal dimuat`, biasanya versi scikit-learn berbeda dengan versi di Colab.

## Langkah 4. Menambah model teman

1. Taruh `svm.pkl` dan `dt.pkl` di folder `models/`.
2. Hentikan web (Ctrl+C), lalu jalankan lagi `python app.py`.
3. Algoritma baru otomatis muncul di pilihan, di halaman perbandingan, dan di opsi "Bandingkan semua model".
   Model dengan F1 CV tertinggi otomatis ditandai "terbaik" dan menjadi pilihan awal.

Kalau model teman memakai fitur yang belum ada di form, kolom input baru juga muncul otomatis.
