"""
Penyimpanan riwayat prediksi memakai SQLite (bawaan Python, tidak perlu install apa pun).
File database: data/riwayat.db, dibuat otomatis saat web pertama kali dijalankan.
Hapus file itu kalau ingin mengosongkan riwayat.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "riwayat.db"


def _koneksi():
    DB_PATH.parent.mkdir(exist_ok=True)
    kon = sqlite3.connect(DB_PATH)
    kon.row_factory = sqlite3.Row
    return kon


def siapkan():
    with _koneksi() as kon:
        kon.execute("""
            CREATE TABLE IF NOT EXISTS riwayat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu TEXT NOT NULL,
                sumber TEXT NOT NULL,          -- 'daerah' atau 'manual'
                nama TEXT NOT NULL,            -- nama kab/kota atau nama data manual
                provinsi TEXT,
                algoritma TEXT NOT NULL,       -- kunci model, atau 'semua'
                kelas INTEGER,                 -- kesimpulan: 1 tinggi, 0 tidak tinggi, NULL belum sepakat
                tinggi INTEGER NOT NULL,       -- jumlah model yang menilai tinggi
                total INTEGER NOT NULL,        -- jumlah model yang berhasil memprediksi
                peluang REAL,                  -- rata-rata peluang risiko tinggi
                nilai TEXT NOT NULL,           -- angka indikator yang dipakai (JSON)
                asli TEXT,                     -- angka referensi sebelum diubah (JSON), khusus sumber 'daerah'
                hasil TEXT NOT NULL            -- hasil tiap model (JSON)
            )""")


def simpan(sumber, nama, provinsi, algoritma, kesimpulan, nilai, asli, hasil):
    sukses = [h for h in hasil if "error" not in h]
    peluang = [h["risiko"] for h in sukses if h.get("risiko") is not None]
    kelas = None if kesimpulan.get("seri") else kesimpulan.get("kelas")
    with _koneksi() as kon:
        cur = kon.execute(
            "INSERT INTO riwayat (waktu, sumber, nama, provinsi, algoritma, kelas, tinggi, total, peluang, nilai, asli, hasil)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), sumber, nama, provinsi or "", algoritma, kelas,
             kesimpulan.get("tinggi", 0), kesimpulan.get("total", 0),
             sum(peluang) / len(peluang) if peluang else None,
             json.dumps(nilai), json.dumps(asli) if asli else None, json.dumps(hasil)))
        return cur.lastrowid


def _baris(r):
    d = dict(r)
    d["nilai"] = json.loads(d["nilai"])
    d["asli"] = json.loads(d["asli"]) if d["asli"] else None
    d["hasil"] = json.loads(d["hasil"])
    d["waktu"] = datetime.fromisoformat(d["waktu"])
    return d


def semua():
    with _koneksi() as kon:
        return [_baris(r) for r in kon.execute("SELECT * FROM riwayat ORDER BY id DESC")]


def ambil(id_):
    with _koneksi() as kon:
        r = kon.execute("SELECT * FROM riwayat WHERE id = ?", (id_,)).fetchone()
        return _baris(r) if r else None


def hapus(ids):
    ids = [int(i) for i in ids]
    if not ids:
        return 0
    with _koneksi() as kon:
        cur = kon.execute(f"DELETE FROM riwayat WHERE id IN ({','.join('?' * len(ids))})", ids)
        return cur.rowcount
