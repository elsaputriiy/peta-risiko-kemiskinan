"""
Web deploy Klasifikasi Tingkat Kemiskinan Kabupaten/Kota di Indonesia.

Cara kerja singkat:
1. Saat web dijalankan, semua file .pkl di folder models/ dimuat otomatis.
2. Data indikator tiap kab/kota dibaca dari data/data_referensi.csv (untuk isi otomatis).
3. Pengguna memilih daerah atau mengisi angka sendiri, lalu memilih algoritma.
4. Web menampilkan prediksi: "Kemiskinan tinggi" atau "Tidak tinggi" + persentase risiko.

Menambah model teman: cukup taruh svm.pkl / dt.pkl di folder models/, lalu jalankan ulang web.
"""

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, url_for

import konten
import riwayat
from ikon import ikon

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "data_referensi.csv"

KOLOM_PROVINSI = "Provinsi"
KOLOM_KABKOTA = "Kab/Kota"

# Nama kolom HARUS sama persis dengan nama kolom di dataset Kaggle.
# label  : nama pendek untuk ditampilkan di web
# satuan : satuan angka
# min/max: batas yang mustahil dilewati (input di luar ini ditolak)
INFO_FITUR = {
    "Rata-rata Lama Sekolah Penduduk 15+ (Tahun)": {
        "label": "Rata-rata lama sekolah (usia 15+)", "satuan": "tahun", "min": 0, "max": 20,
        "kelompok": "Pendidikan dan kesehatan", "ikon": "pendidikan", "satuan_pendek": "tahun"},
    "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)": {
        "label": "Pengeluaran per kapita disesuaikan", "satuan": "ribu rupiah per orang per tahun", "min": 0, "max": None,
        "kelompok": "Ekonomi", "ikon": "uang", "satuan_pendek": "ribu Rp"},
    "Indeks Pembangunan Manusia": {
        "label": "Indeks Pembangunan Manusia (IPM)", "satuan": "indeks 0 sampai 100", "min": 0, "max": 100,
        "kelompok": "Pendidikan dan kesehatan", "ikon": "indeks", "satuan_pendek": "0-100"},
    "Umur Harapan Hidup (Tahun)": {
        "label": "Umur harapan hidup", "satuan": "tahun", "min": 0, "max": 100,
        "kelompok": "Pendidikan dan kesehatan", "ikon": "kesehatan", "satuan_pendek": "tahun"},
    "Persentase rumah tangga yang memiliki akses terhadap sanitasi layak": {
        "label": "Rumah tangga dengan sanitasi layak", "satuan": "persen", "min": 0, "max": 100,
        "kelompok": "Infrastruktur dasar", "ikon": "sanitasi", "satuan_pendek": "%"},
    "Persentase rumah tangga yang memiliki akses terhadap air minum layak": {
        "label": "Rumah tangga dengan air minum layak", "satuan": "persen", "min": 0, "max": 100,
        "kelompok": "Infrastruktur dasar", "ikon": "air", "satuan_pendek": "%"},
    "Tingkat Pengangguran Terbuka": {
        "label": "Tingkat pengangguran terbuka (TPT)", "satuan": "persen", "min": 0, "max": 100,
        "kelompok": "Ketenagakerjaan", "ikon": "kerja", "satuan_pendek": "%"},
    "Tingkat Partisipasi Angkatan Kerja": {
        "label": "Tingkat partisipasi angkatan kerja (TPAK)", "satuan": "persen", "min": 0, "max": 100,
        "kelompok": "Ketenagakerjaan", "ikon": "orang", "satuan_pendek": "%"},
    "PDRB atas Dasar Harga Konstan menurut Pengeluaran (Rupiah)": {
        "label": "PDRB atas dasar harga konstan", "satuan": "satuan sama dengan dataset", "min": 0, "max": None,
        "kelompok": "Ekonomi", "ikon": "pabrik", "satuan_pendek": ""},
}
URUTAN_FITUR = list(INFO_FITUR.keys())
URUTAN_KELOMPOK = ["Pendidikan dan kesehatan", "Ekonomi", "Ketenagakerjaan", "Infrastruktur dasar", "Lainnya"]

# Singkatan nama algoritma untuk label kecil di form dan skala risiko
SINGKATAN = {"random forest": "RF", "support vector machine": "SVM", "svm": "SVM",
             "decision tree": "DT", "dt": "DT", "rf": "RF"}

BATAS_KEPUTUSAN = 0.5

LABEL_KELAS = {0: "Tidak tinggi", 1: "Kemiskinan tinggi"}

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Memuat model dan data referensi
# ---------------------------------------------------------------------------
def tebak_algoritma(model, cadangan):
    """Nama algoritma dari jenis model, kalau paket tidak menyimpan 'algoritma'."""
    inti = model
    if hasattr(model, "steps"):          # Pipeline: ambil langkah terakhir
        inti = model.steps[-1][1]
    if hasattr(inti, "best_estimator_"):  # GridSearchCV
        inti = inti.best_estimator_
    nama = type(inti).__name__
    return {"RandomForestClassifier": "Random Forest", "DecisionTreeClassifier": "Decision Tree",
            "SVC": "SVM", "LinearSVC": "SVM"}.get(nama, cadangan.upper())


def normalisasi_paket(paket, nama_file):
    """Samakan format paket dari tiap anggota supaya web bisa membacanya."""
    paket["fitur"] = list(paket["fitur"])
    paket.setdefault("algoritma", tebak_algoritma(paket["model"], nama_file))
    paket.setdefault("params", {})
    paket.setdefault("metrik", {})
    paket["log_cols"] = list(paket.get("log_cols") or [])
    if not paket.get("metode_seleksi"):
        paket["metode_seleksi"] = "tidak dicatat"
    # f1_cv boleh disimpan di luar 'metrik' (format lama)
    if "f1_cv" in paket and "f1_cv" not in paket["metrik"]:
        paket["metrik"]["f1_cv"] = paket["f1_cv"]
    # min_latih / max_latih boleh berupa daftar (urut sesuai fitur) atau dict {nama fitur: nilai}
    for kunci in ("min_latih", "max_latih"):
        if isinstance(paket.get(kunci), dict):
            paket[kunci] = [paket[kunci].get(f) for f in paket["fitur"]]
    return paket


def muat_model():
    """Muat semua file .pkl di folder models/ dan urutkan dari F1 CV tertinggi."""
    models = {}
    MODEL_DIR.mkdir(exist_ok=True)
    for path in sorted(MODEL_DIR.glob("*.pkl")):
        try:
            paket = joblib.load(path)
        except Exception as e:  # file rusak atau beda versi library
            print(f"[PERINGATAN] {path.name} gagal dimuat: {e}")
            continue
        if not isinstance(paket, dict) or "model" not in paket or "fitur" not in paket:
            print(f"[PERINGATAN] {path.name} dilewati: format paket tidak sesuai (butuh 'model' dan 'fitur').")
            continue

        paket = normalisasi_paket(paket, path.stem)
        models[path.stem] = paket
        print(f"[OK] {path.name} dimuat: {paket['algoritma']} ({len(paket['fitur'])} fitur)")

    for lain in MODEL_DIR.iterdir():
        if lain.is_file() and lain.suffix != ".pkl" and not lain.name.startswith("."):
            print(f"[PERINGATAN] {lain.name} tidak dimuat karena namanya tidak berakhiran .pkl. Ganti namanya, misalnya rf.pkl.")

    return dict(sorted(models.items(),
                       key=lambda kv: kv[1]["metrik"].get("f1_cv", -1),
                       reverse=True))


def fitur_gabungan(models):
    """Semua fitur yang dipakai minimal satu model, mengikuti urutan dataset."""
    dipakai = {f for p in models.values() for f in p["fitur"]}
    urut = [f for f in URUTAN_FITUR if f in dipakai]
    lain = sorted(dipakai - set(URUTAN_FITUR))
    return urut + lain


def muat_referensi(fitur_form):
    """Data indikator tiap kab/kota untuk isi otomatis dan halaman prioritas."""
    if not DATA_PATH.exists():
        print(f"[INFO] {DATA_PATH} belum ada. Fitur isi otomatis dinonaktifkan.")
        return None
    df = pd.read_csv(DATA_PATH)
    if KOLOM_PROVINSI not in df.columns or KOLOM_KABKOTA not in df.columns:
        print("[PERINGATAN] data_referensi.csv harus punya kolom 'Provinsi' dan 'Kab/Kota'.")
        return None
    kolom = [KOLOM_PROVINSI, KOLOM_KABKOTA] + [f for f in fitur_form if f in df.columns]
    return df[kolom].sort_values([KOLOM_PROVINSI, KOLOM_KABKOTA]).reset_index(drop=True)


riwayat.siapkan()
MODELS = muat_model()
MODEL_TERBAIK = next(iter(MODELS), None)
FITUR_FORM = fitur_gabungan(MODELS)
REF = muat_referensi(FITUR_FORM)


def referensi_json():
    """{provinsi: {kab/kota: {fitur: nilai}}} untuk diisi otomatis lewat JavaScript."""
    if REF is None:
        return {}
    hasil = {}
    for _, baris in REF.iterrows():
        nilai = {f: (None if pd.isna(baris[f]) else float(baris[f]))
                 for f in REF.columns if f not in (KOLOM_PROVINSI, KOLOM_KABKOTA)}
        hasil.setdefault(baris[KOLOM_PROVINSI], {})[baris[KOLOM_KABKOTA]] = nilai
    return hasil


# ---------------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------------
def info_fitur(nama):
    return INFO_FITUR.get(nama, {"label": nama, "satuan": "", "min": None, "max": None,
                                 "kelompok": "Lainnya", "ikon": "indeks", "satuan_pendek": "0-100"})


def singkat(nama_algoritma):
    return SINGKATAN.get(nama_algoritma.strip().lower(), nama_algoritma)


def dipakai_oleh(fitur):
    return [singkat(p["algoritma"]) for p in MODELS.values() if fitur in p["fitur"]]


def kelompok_fitur():
    """Kolom input dikelompokkan per tema supaya form lebih mudah dibaca."""
    grup = {}
    for f in FITUR_FORM:
        info = info_fitur(f)
        grup.setdefault(info.get("kelompok", "Lainnya"), []).append(
            {"nama": f, **info, "dipakai_oleh": dipakai_oleh(f)})
    return [(k, grup[k]) for k in URUTAN_KELOMPOK if k in grup]


def baca_input(form):
    """Ubah isian form menjadi angka dan tolak nilai yang mustahil."""
    nilai, error = {}, []
    for f in FITUR_FORM:
        teks = (form.get(f) or "").strip()
        if teks == "":
            continue
        label = info_fitur(f)["label"]
        try:
            v = float(teks)
        except ValueError:
            error.append(f"{label} harus berupa angka.")
            continue
        batas_min, batas_max = info_fitur(f)["min"], info_fitur(f)["max"]
        if batas_min is not None and v < batas_min:
            error.append(f"{label} tidak boleh kurang dari {batas_min}.")
            continue
        if batas_max is not None and v > batas_max:
            error.append(f"{label} tidak boleh lebih dari {batas_max}.")
            continue
        nilai[f] = v
    return nilai, error


def siapkan_X(model, fitur, nilai):
    """Susun satu baris input sesuai urutan fitur saat model dilatih."""
    baris = [[nilai[f] for f in fitur]]
    nama_latih = getattr(model, "feature_names_in_", None)
    if nama_latih is None:  # model dilatih dengan array numpy
        return np.array(baris, dtype=float)
    nama_latih = list(nama_latih)
    df = pd.DataFrame(baris, columns=fitur)
    if set(nama_latih) == set(fitur):
        return df[nama_latih]
    # nama kolom saat latih berbeda: anggap urutannya sama dengan 'fitur'
    return pd.DataFrame(baris, columns=nama_latih)


def prediksi_satu(kunci, nilai):
    paket = MODELS[kunci]
    fitur = paket["fitur"]
    kurang = [info_fitur(f)["label"] for f in fitur if f not in nilai]
    if kurang:
        return {"kunci": kunci, "algoritma": paket["algoritma"], "singkatan": singkat(paket["algoritma"]),
                "error": "Isi dulu: " + ", ".join(kurang) + "."}

    model = paket["model"]
    # Kolom yang saat latih ditransformasi log (misalnya PDRB di model SVM) diubah dengan cara yang sama
    nilai_model = {f: (float(np.log1p(v)) if f in paket["log_cols"] else v) for f, v in nilai.items()}
    X = siapkan_X(model, fitur, nilai_model)
    kelas = int(model.predict(X)[0])

    risiko = None
    if hasattr(model, "predict_proba"):
        try:
            risiko = float(model.predict_proba(X)[0][1])
        except Exception:
            risiko = None

    peringatan = []
    if "min_latih" in paket and "max_latih" in paket:
        for i, f in enumerate(fitur):
            if paket["min_latih"][i] is None or paket["max_latih"][i] is None:
                continue
            lo, hi = float(paket["min_latih"][i]), float(paket["max_latih"][i])
            if not lo <= nilai[f] <= hi:
                peringatan.append(
                    f"{info_fitur(f)['label']} = {angka(nilai[f])} berada di luar rentang data latih "
                    f"({angka(lo)} sampai {angka(hi)}). Hasil prediksi kurang bisa dipercaya.")

    return {"kunci": kunci, "algoritma": paket["algoritma"], "singkatan": singkat(paket["algoritma"]), "kelas": kelas,
            "label": LABEL_KELAS.get(kelas, str(kelas)), "risiko": risiko,
            "peringatan": peringatan, "fitur": [info_fitur(f)["label"] for f in fitur],
            "metode_seleksi": paket["metode_seleksi"]}


# ---------------------------------------------------------------------------
# Format angka gaya Indonesia
# ---------------------------------------------------------------------------
def angka(x, desimal=2):
    if x is None:
        return "-"
    teks = f"{x:,.{desimal}f}"
    teks = teks.replace(",", "#").replace(".", ",").replace("#", ".")
    if "," in teks:
        teks = teks.rstrip("0").rstrip(",")
    return teks


@app.template_filter("persen")
def filter_persen(x):
    return "-" if x is None else f"{angka(x * 100, 1)}%"


@app.template_filter("nama_provinsi")
def filter_nama_provinsi(nama):
    """'PAPUA BARAT' menjadi 'Papua Barat', singkatan DKI dan DI tetap kapital."""
    kata = str(nama).title().split()
    return " ".join(k.upper() if k.upper() in ("DKI", "DI") else k for k in kata)


BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


@app.template_filter("waktu")
def filter_waktu(w):
    """datetime menjadi '12 Des 2026, 12.40'"""
    return f"{w.day} {BULAN[w.month - 1]} {w.year}, {w.hour:02d}.{w.minute:02d}"


@app.template_filter("angka")
def filter_angka(x):
    return angka(x)


@app.template_filter("inisial")
def filter_inisial(nama):
    kata = [k for k in str(nama).replace("Kabupaten", "").replace("Kota", "").split() if k[:1].isalnum()]
    if len(kata) == 1:
        return kata[0][:2].upper()
    return "".join(k[0] for k in kata[:2]).upper() or "?"


@app.template_filter("metrik")
def filter_metrik(x):
    return "-" if x is None else f"{x:.3f}".replace(".", ",")


def loop_id(nama):
    """Nama kolom panjang menjadi id HTML yang aman."""
    return "".join(c if c.isalnum() else "-" for c in nama.lower()).strip("-")[:40]


def peta_fitur_model():
    """{kunci model: {'nama': ..., 'fitur': [...]}} untuk meredupkan kolom yang tidak dipakai model terpilih."""
    return {k: {"nama": p["algoritma"], "fitur": p["fitur"]} for k, p in MODELS.items()}


# Dipakai di semua template, termasuk potongan di _komponen.html
app.jinja_env.globals.update(MODELS=MODELS, MODEL_TERBAIK=MODEL_TERBAIK, info_fitur=info_fitur,
                             singkat=singkat, ikon=ikon, loop_id=loop_id,
                             konten_model=konten.model, peta_fitur_model=peta_fitur_model)


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
def kesimpulan_dari(hasil):
    """Kesimpulan utama: hasil model terpilih, atau suara terbanyak kalau semua model dibandingkan."""
    sukses = [h for h in hasil if "error" not in h]
    if not sukses:
        return None
    tinggi = sum(h["kelas"] == 1 for h in sukses)
    return {"tinggi": tinggi, "total": len(sukses),
            "kelas": 1 if tinggi * 2 > len(sukses) else 0,
            "seri": tinggi * 2 == len(sukses)}


def halaman_prediksi(mode):
    hasil, error, id_riwayat = [], [], None
    form = request.form if request.method == "POST" else {}
    model_terpilih = form.get("model", MODEL_TERBAIK or "")
    bandingkan = bool(form.get("bandingkan")) if request.method == "POST" else len(MODELS) > 1
    algoritma = "semua" if bandingkan else model_terpilih

    if request.method == "POST" and MODELS:
        nilai, error = baca_input(form)
        if mode == "daerah" and not form.get("kabkota"):
            error.insert(0, "Pilih kabupaten atau kota terlebih dahulu.")
        if not error:
            kunci_dipakai = list(MODELS) if algoritma == "semua" else [algoritma]
            hasil = [prediksi_satu(k, nilai) for k in kunci_dipakai if k in MODELS]

    kesimpulan = kesimpulan_dari(hasil)

    daerah = None
    if mode == "daerah" and form.get("kabkota"):
        daerah = {"kabkota": form.get("kabkota"), "provinsi": form.get("provinsi", "")}

    # Simpan setiap prediksi yang berhasil ke riwayat
    if kesimpulan:
        if mode == "daerah":
            nama, provinsi = daerah["kabkota"], daerah["provinsi"]
            asli = (referensi_json().get(provinsi, {}) or {}).get(nama)
        else:
            nama = (form.get("nama_data") or "").strip() or "Data manual tanpa nama"
            provinsi, asli = form.get("provinsi_manual", ""), None
        id_riwayat = riwayat.simpan(mode, nama, provinsi, algoritma, kesimpulan, nilai, asli, hasil)

    provinsi_list = sorted(REF[KOLOM_PROVINSI].unique()) if REF is not None else []
    return render_template("prediksi.html" if mode == "daerah" else "manual.html",
                           mode=mode, kelompok=kelompok_fitur(), form=form,
                           model_terpilih=model_terpilih, bandingkan=bandingkan, algoritma=algoritma,
                           hasil=hasil, error=error, kesimpulan=kesimpulan, daerah=daerah,
                           batas=BATAS_KEPUTUSAN, id_riwayat=id_riwayat, provinsi_list=provinsi_list,
                           referensi=referensi_json() if mode == "daerah" else {})


@app.route("/")
def beranda():
    # Contoh hasil untuk ilustrasi di bagian atas beranda (bukan data asli)
    contoh_peluang = [0.68, 0.74, 0.41]
    contoh = []
    for i, (kunci, p) in enumerate(MODELS.items()):
        r = contoh_peluang[i % 3]
        contoh.append({"kunci": kunci, "algoritma": p["algoritma"], "singkatan": singkat(p["algoritma"]),
                       "risiko": r, "kelas": int(r >= BATAS_KEPUTUSAN)})
    model_info = [{"kunci": k, "algoritma": p["algoritma"], "singkatan": singkat(p["algoritma"]),
                   "metode_seleksi": p["metode_seleksi"], "seleksi": konten.seleksi(p["metode_seleksi"]),
                   "fitur": [info_fitur(f)["label"] for f in p["fitur"]],
                   "f1_cv": p["metrik"].get("f1_cv"), **konten.model(p["algoritma"])}
                  for k, p in MODELS.items()]
    indikator = []
    for kelompok in URUTAN_KELOMPOK:
        daftar = [{"nama": f, **info_fitur(f), **konten.FITUR.get(f, {}), "dipakai_oleh": dipakai_oleh(f)}
                  for f in URUTAN_FITUR if info_fitur(f)["kelompok"] == kelompok]
        if daftar:
            indikator.append((kelompok, daftar))
    return render_template("beranda.html", contoh=contoh, model_info=model_info, indikator=indikator,
                           batas=BATAS_KEPUTUSAN, jumlah_daerah=0 if REF is None else len(REF))


@app.route("/prediksi", methods=["GET", "POST"])
def prediksi_daerah():
    return halaman_prediksi("daerah")


@app.route("/manual", methods=["GET", "POST"])
def input_manual():
    return halaman_prediksi("manual")


@app.route("/prioritas")
def prioritas():
    provinsi_list = sorted(REF[KOLOM_PROVINSI].unique()) if REF is not None else []
    provinsi = request.args.get("provinsi", provinsi_list[0] if provinsi_list else "")
    algoritma = request.args.get("algoritma", MODEL_TERBAIK or "")

    baris, pesan = [], None
    if REF is None:
        pesan = "Data referensi belum tersedia. Taruh file data/data_referensi.csv terlebih dahulu."
    elif algoritma not in MODELS:
        pesan = "Belum ada model. Taruh file .pkl di folder models/."
    else:
        kurang = [f for f in MODELS[algoritma]["fitur"] if f not in REF.columns]
        if kurang:
            pesan = "Data referensi belum punya kolom: " + ", ".join(info_fitur(f)["label"] for f in kurang)
        else:
            for _, r in REF[REF[KOLOM_PROVINSI] == provinsi].iterrows():
                nilai = {f: float(r[f]) for f in MODELS[algoritma]["fitur"] if not pd.isna(r[f])}
                h = prediksi_satu(algoritma, nilai)
                h["kabkota"] = r[KOLOM_KABKOTA]
                baris.append(h)
            baris.sort(key=lambda h: (h.get("risiko") is None, -(h.get("risiko") or h.get("kelas", 0))))

    return render_template("prioritas.html", provinsi_list=provinsi_list, provinsi=provinsi,
                           algoritma=algoritma, baris=baris, pesan=pesan)


@app.route("/riwayat")
def daftar_riwayat():
    data = riwayat.semua()
    hari_ini = datetime.now().date()
    perbandingan_semua = [d for d in data if d["algoritma"] == "semua" and d["total"] > 1]
    ringkasan = {
        "total": len(data),
        "hari_ini": sum(d["waktu"].date() == hari_ini for d in data),
        "tinggi": sum(d["kelas"] == 1 for d in data),
        "rendah": sum(d["kelas"] == 0 for d in data),
        "seri": sum(d["kelas"] is None for d in data),
        "perbandingan": len(perbandingan_semua),
        "sepakat": sum(d["tinggi"] in (0, d["total"]) for d in perbandingan_semua),
    }
    return render_template("riwayat.html", data=data, ringkasan=ringkasan,
                           pesan=request.args.get("pesan"))


@app.route("/riwayat/<int:id_>")
def detail_riwayat(id_):
    d = riwayat.ambil(id_)
    if d is None:
        abort(404)
    # Indikator yang dipakai, lengkap dengan angka referensi kalau ada
    baris = []
    urutan = [f for f in URUTAN_FITUR if f in d["nilai"]] + [f for f in d["nilai"] if f not in URUTAN_FITUR]
    for f in urutan:
        v = d["nilai"][f]
        asli = (d["asli"] or {}).get(f)
        baris.append({**info_fitur(f), "nilai": v, "asli": asli,
                      "diubah": asli is not None and abs(asli - v) > 1e-9,
                      "dipakai_oleh": [h["singkatan"] for h in d["hasil"]
                                       if "error" not in h and info_fitur(f)["label"] in h["fitur"]]})
    kesimpulan = {"tinggi": d["tinggi"], "total": d["total"],
                  "kelas": d["kelas"] if d["kelas"] is not None else 0, "seri": d["kelas"] is None}
    return render_template("detail.html", d=d, baris=baris, kesimpulan=kesimpulan, batas=BATAS_KEPUTUSAN)


@app.route("/riwayat/hapus", methods=["POST"])
def hapus_riwayat():
    jumlah = riwayat.hapus(request.form.getlist("id"))
    return redirect(url_for("daftar_riwayat", pesan=f"{jumlah} riwayat dihapus."))


@app.route("/perbandingan")
def perbandingan():
    baris = []
    for kunci, p in MODELS.items():
        baris.append({"kunci": kunci, "algoritma": p["algoritma"], "singkatan": singkat(p["algoritma"]),
                      "metode_seleksi": p["metode_seleksi"],
                      "jumlah_fitur": len(p["fitur"]),
                      "fitur": [info_fitur(f)["label"] for f in p["fitur"]],
                      "params": p["params"], "metrik": p["metrik"]})
    return render_template("perbandingan.html", baris=baris)


@app.route("/tentang")
def tentang():
    return render_template("tentang.html", ada_referensi=REF is not None,
                           jumlah_daerah=0 if REF is None else len(REF))


if __name__ == "__main__":
    app.run(debug=True, port=5001)
