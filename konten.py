"""
Teks penjelasan untuk halaman beranda: model, metode seleksi fitur, dan arti setiap indikator.
Ubah teks di sini kalau ingin memperbaiki penjelasan, tanpa menyentuh template.
"""

# Penjelasan algoritma. Kunci = nama algoritma huruf kecil (sesuai 'algoritma' di file .pkl)
MODEL = {
    "random forest": {
        "ikon": "hutan",
        "cara_kerja": "Menggabungkan ratusan pohon keputusan yang masing-masing belajar dari sampel data dan "
                      "fitur yang berbeda. Hasil akhirnya adalah suara terbanyak dari semua pohon.",
        "kelebihan": "Stabil, tidak mudah terlalu menghafal data latih, dan mampu menangkap hubungan yang tidak lurus.",
    },
    "svm": {
        "ikon": "belah",
        "cara_kerja": "Mencari garis batas terbaik yang memisahkan daerah berisiko tinggi dan tidak tinggi "
                      "dengan jarak selebar mungkin dari kedua kelompok.",
        "kelebihan": "Bekerja baik pada data berukuran kecil sampai sedang, asalkan skala angkanya disamakan dulu.",
    },
    "support vector machine": None,  # memakai penjelasan "svm"
    "decision tree": {
        "ikon": "jaringan",
        "cara_kerja": "Menyusun pertanyaan bertingkat, misalnya apakah IPM di bawah angka tertentu, "
                      "sampai akhirnya tiba pada keputusan di ujung cabang.",
        "kelebihan": "Paling mudah dijelaskan, karena aturan keputusannya bisa dibaca langsung.",
    },
}
MODEL["support vector machine"] = MODEL["svm"]

# Penjelasan metode seleksi fitur
SELEKSI = {
    "mrmr": "Memilih indikator yang paling banyak memberi informasi tentang label, sekaligus menghindari "
            "indikator yang isinya mirip dengan yang sudah terpilih.",
    "f-score": "Mengurutkan indikator dari selisih rata-rata terbesar antara daerah berisiko tinggi dan tidak tinggi.",
    "relieff": "Menilai indikator dari kemampuannya membedakan daerah yang kondisinya mirip tetapi labelnya berbeda.",
    "fisher score": "Mengurutkan indikator dari perbandingan jarak rata-rata antar kelas dengan sebaran di dalam kelas. "
                    "Urutannya sama dengan F-score, karena keduanya memakai prinsip yang sama.",
    "chi-square": "Mengukur seberapa kuat hubungan setiap indikator dengan label. Dipakai sebagai pembanding Fisher score.",
}

# Penjelasan indikator. Kunci = nama kolom di dataset
FITUR = {
    "Rata-rata Lama Sekolah Penduduk 15+ (Tahun)": {
        "arti": "Rata-rata lama penduduk berusia 15 tahun ke atas menempuh pendidikan formal.",
        "alasan": "Pendidikan yang lebih lama biasanya membuka akses ke pekerjaan dengan penghasilan lebih baik.",
    },
    "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)": {
        "arti": "Rata-rata pengeluaran satu orang dalam setahun, disesuaikan dengan daya beli di daerah tersebut.",
        "alasan": "Kemiskinan di Indonesia diukur dari kemampuan memenuhi kebutuhan, sehingga pengeluaran sangat erat kaitannya.",
    },
    "Indeks Pembangunan Manusia": {
        "arti": "Indeks gabungan dari umur harapan hidup, pendidikan, dan standar hidup layak.",
        "alasan": "Merangkum kualitas hidup penduduk dalam satu angka, sehingga menjadi penentu terkuat di sebagian besar model.",
    },
    "Umur Harapan Hidup (Tahun)": {
        "arti": "Perkiraan rata-rata lama hidup seseorang sejak lahir.",
        "alasan": "Mencerminkan akses layanan kesehatan, gizi, dan lingkungan hidup yang sehat.",
    },
    "Persentase rumah tangga yang memiliki akses terhadap sanitasi layak": {
        "arti": "Persentase rumah tangga yang memiliki fasilitas buang air besar yang layak dan aman.",
        "alasan": "Sanitasi yang buruk sering ditemukan di daerah tertinggal dan berdampak pada kesehatan.",
    },
    "Persentase rumah tangga yang memiliki akses terhadap air minum layak": {
        "arti": "Persentase rumah tangga yang memakai sumber air minum yang layak.",
        "alasan": "Akses air bersih adalah kebutuhan dasar dan bisa langsung diperbaiki lewat program pemerintah.",
    },
    "Tingkat Pengangguran Terbuka": {
        "arti": "Persentase angkatan kerja yang tidak bekerja dan sedang mencari pekerjaan.",
        "alasan": "Menggambarkan peluang kerja. Di daerah pedesaan angkanya bisa rendah karena banyak penduduk bekerja di sektor informal.",
    },
    "Tingkat Partisipasi Angkatan Kerja": {
        "arti": "Persentase penduduk usia kerja yang aktif bekerja atau mencari pekerjaan.",
        "alasan": "Menunjukkan seberapa banyak penduduk yang terlibat dalam kegiatan ekonomi.",
    },
    "PDRB atas Dasar Harga Konstan menurut Pengeluaran (Rupiah)": {
        "arti": "Nilai seluruh barang dan jasa yang dihasilkan daerah, dihitung dengan harga tahun dasar.",
        "alasan": "Mengukur besar ekonomi daerah. Ekonomi yang besar belum tentu merata ke seluruh penduduk.",
    },
}


def model(nama_algoritma):
    return MODEL.get(nama_algoritma.strip().lower()) or {
        "ikon": "lapisan", "cara_kerja": "Model klasifikasi yang dilatih dari data indikator.", "kelebihan": ""}


def seleksi(nama_metode):
    return SELEKSI.get(str(nama_metode).strip().lower(), "")
