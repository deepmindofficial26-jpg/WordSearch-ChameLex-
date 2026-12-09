# Panduan Penggunaan Ekosistem WordSearchChameLex

Sistem ini terdiri dari tiga modul utama dan satu script pendukung:
1. **Word Search Image Extractor** — ekstraksi papan huruf dari gambar menjadi data huruf.
2. **Word Search Engine** — pencarian daftar kata pada papan dua dimensi dalam delapan arah.
3. **Benchmark System** — pengukuran performa dan perbandingan executable engine.
4. **Dependency Setup** — pemeriksaan/penyiapan toolchain dan dependensi serta helper build.

---

## 1. Persiapan Dependensi & Kompilasi

### 1.1 Persyaratan

- Compiler C++17 (`g++` atau `clang++`).
- Dukungan thread/pthread.
- Fitur gambar: OpenCV dengan modul `core`, `imgproc`, `imgcodecs`, `calib3d`; Tesseract OCR; Leptonica; dan data bahasa Inggris `eng.traineddata`.
- Benchmark runner menggunakan fasilitas proses POSIX seperti `fork`, `pipe`, `waitpid`, dan `select`; target utamanya Linux/Unix.

Engine dapat dibangun tanpa OpenCV/Tesseract. Dalam mode tersebut, pemrosesan papan teks tetap tersedia tetapi pemuatan dan render gambar dinonaktifkan.

### 1.2 Jalankan setup helper (opsional)

Dari direktori utama repository:

```bash
bash setup_ws_deps.sh --help
bash setup_ws_deps.sh
```

Opsi yang tersedia pada script:

| Opsi | Fungsi |
|---|---|
| `--deps-only` | Menyiapkan dependensi tanpa build. |
| `--build-only` | Melewati tahap instalasi dependensi dan menjalankan tahap build. |
| `--native` | Menambahkan optimasi `-march=native`; binary menjadi kurang portabel ke CPU lain. |
| `--no-upgrade` | Melewati upgrade paket (script tetap dapat melakukan update repository sesuai alur platform). |
| `--auto-install` | Mengizinkan jalur instalasi paket otomatis pada distro desktop yang didukung script. |
| `--engine <file.cpp>` | Menentukan source engine. |
| `--cxx <compiler>` | Memilih compiler. |
| `--outdir <dir>` | Menentukan direktori output binary. |
| `-j <n>` / `--jobs <n>` | Mengatur paralelisme build bila digunakan oleh script. |

**Perhatian:** script mendeteksi Termux dan menyediakan jalur instalasi paket Termux. Pada desktop Linux, periksa petunjuk paket yang ditampilkan dan tinjau script sebelum memakai `--auto-install`. Script dapat memasang paket, mengubah file helper, dan membangun executable. Jangan menganggap instalasi berhasil sebelum membaca ringkasan dan pesan error terminal.

### 1.3 Kompilasi manual

**Engine tanpa dukungan gambar:**

```bash
g++ -O3 -std=c++17 -pthread engine.cpp -o engine
```

**Engine dengan dukungan gambar:**

```bash
g++ -O3 -std=c++17 -pthread -DWS_WITH_IMAGE \
  engine.cpp utils/WordSearchImageExtractor.cpp \
  $(pkg-config --cflags --libs opencv5 tesseract lept) -o engine
```

**Benchmark runner:**

```bash
g++ -O2 -std=c++17 -pthread utils/benchmark_ws.cpp -o bench_ws
```

Jika `pkg-config` tidak mengenali `opencv5`, periksa nama modul yang tersedia:

```bash
pkg-config --list-all | grep -i opencv
pkg-config --modversion tesseract lept
```

Gunakan nama modul OpenCV yang benar (misalnya `opencv4`) pada perintah kompilasi. Pastikan Tesseract menemukan `eng.traineddata`.

---

## 2. Modul 1: Word Search Image Extractor

Extractor merupakan library C++ yang dipanggil oleh engine, bukan executable mandiri. Source:
- `utils/WordSearchImageExtractor.cpp`
- `utils/WordSearchImageExtractor.hpp`

### Langkah penggunaan

1. Kompilasi engine dengan `-DWS_WITH_IMAGE` dan link OpenCV, Tesseract, serta Leptonica.
2. Jalankan engine:
   ```bash
   ./engine
   ```
3. Muat gambar papan:
   ```text
   /load puzzle.jpg
   ```
4. Engine menjalankan deteksi papan, koreksi perspektif, ekstraksi sel, dan OCR. Selama ekstraksi ditampilkan animasi proses.
5. Jika ekstraksi berhasil, papan hasil OCR ditampilkan dan dapat dipakai untuk pencarian. Lanjutkan dengan `/words` dan `/solve`.

Format gambar: `.jpg`, `.jpeg`, atau `.png`.

### Cara kerja dan output

Extractor melakukan pemeriksaan input, deteksi area papan/grid, koreksi perspektif, pembesaran area sel, dan OCR Tesseract. Hasil disusun dengan urutan **ROW_MAJOR** (kiri ke kanan, lalu atas ke bawah). Konfigurasi default yang terlihat pada header mencakup target ukuran sel 160 px, confidence OCR minimum 65, bahasa `eng`, dan penyimpanan gambar debug aktif.

Laporan ekstraksi berupa file teks berisi antara lain:
- `success`, `failedStage`, dan `error`;
- `rows`, `cols`, dan `cellCount`;
- `recognized` dan `uncertain`;
- urutan data, status estimasi dimensi, dan sumber deteksi grid;
- teks huruf mentah serta confidence/status setiap sel.

Nama/path output ditentukan dari konfigurasi extractor dan nama file input. File debug disimpan di direktori output yang dikonfigurasi; periksa path yang dicetak atau tercatat oleh laporan, jangan mengasumsikan semua gambar memiliki nama tetap.

### Peringatan akurasi OCR

**OCR tidak menjamin setiap huruf terbaca benar.** Extractor menerapkan validasi ketat: hasil sukses tidak boleh mengandung sel `uncertain`, setiap sel harus berupa A-Z, dan jumlah huruf harus sama dengan `rows × cols`. Jika ada sel yang meragukan, ekstraksi dibatalkan dan data tidak diserahkan ke solver.

Jika ekstraksi gagal:
1. Periksa laporan ekstraksi dan nilai `failedStage`/`error`.
2. Periksa gambar debug jika dihasilkan.
3. Gunakan gambar yang lebih jelas, tegak, fokus, dan memiliki kontras yang cukup.
4. Pastikan seluruh papan terlihat utuh, tidak tertutup, dan batas sel dapat dikenali.
5. Hindari memaksa penggunaan hasil OCR yang gagal atau meragukan. Perbaiki gambar sumber lalu ulangi `/load`.

### Batas extractor

Header mendefinisikan batas maksimum 200 baris, 200 kolom, dan 20.000 sel. Konfigurasi default membatasi input pada 25 juta piksel, sisi output 12.000 piksel, dan output 60 juta piksel. Catatan source menyebut `maxInputPixels` diperiksa setelah decoding gambar oleh OpenCV; batas ini bukan proteksi penuh sebelum alokasi decode.

---

## 3. Modul 2: Word Search Engine (`./engine`)

### Alur kerja dasar

1. Jalankan engine:
   ```bash
   ./engine
   ```
2. Muat papan teks atau gambar:
   ```text
   /load board.txt 12 12
   ```
   atau:
   ```text
   /load puzzle.jpg
   ```
3. Muat daftar kata:
   ```text
   /words words.txt
   ```
4. Periksa konfigurasi dan data:
   ```text
   /info
   /board
   ```
5. Jalankan pencarian:
   ```text
   /solve
   ```
6. Tampilkan atau simpan hasil:
   ```text
   /result full
   /save result.txt
   ```

Papan dan daftar kata harus sama-sama dimuat sebelum `/solve`. File papan teks berisi tepat W×H huruf A-Z setelah pembacaan dan validasi. Jika dimensi tidak ditentukan, mode auto-square digunakan. File daftar kata diproses dengan dukungan BOM UTF-8 dan deduplikasi; batas internal yang dilaporkan engine adalah maksimal 100.000 kata dan panjang kata 1.024 karakter.

### Daftar perintah lengkap

| Perintah | Fungsi | Keterangan |
|---|---|---|
| `/load <file.txt> [W H]` | Memuat papan teks | Dimensi opsional; urutan pengisian mengikuti `/fill`. Kegagalan load bersifat transaksional. |
| `/load <gambar.jpg/jpeg/png>` | Memuat papan dari gambar | Hanya tersedia pada build `WS_WITH_IMAGE`; hasil OCR selalu row-major. |
| `/words <file>` | Memuat daftar kata | Membaca daftar kata, normalisasi input, deduplikasi, dan validasi batas. |
| `/solve` | Mencari semua kata | Menjalankan mode aktif, menampilkan laporan dan papan hasil. Untuk papan gambar, menawarkan render gambar jawaban. |
| `/render [file.png]` | Render ulang gambar jawaban | Papan harus berasal dari gambar dan solve lengkap harus tersedia. |
| `/bench [runs]` | Benchmark mode engine | Membandingkan mode serial/paralel dan jalur SIMD yang tersedia; runs 1–20. |
| `/chunkbench [runs]` | Uji ukuran chunk dynamic | Membandingkan auto, 16, 32, 64, 128, 256, dan 512. |
| `/gen W H N [seed]` | Membuat papan dan daftar kata uji | Menghasilkan `board_gen.txt` dan `words_gen.txt`, lalu memuatnya otomatis. |
| `/threads <n>` | Mengatur worker | Rentang 1–256. |
| `/mode direct\|serial\|static\|dynamic` | Memilih mode pencarian | Direct serial, indexed serial, indexed static, atau indexed dynamic. |
| `/simd off\|auto\|sse2\|avx2` | Mengatur jalur SIMD | Jalur harus tersedia pada binary dan didukung CPU/OS. ARM64/non-x86 menggunakan scalar. |
| `/chunk <n>\|auto` | Mengatur chunk dynamic | Nilai 1 sampai batas internal; `auto` mengembalikan formula default. |
| `/fill row\|col` | Mengatur urutan isi papan teks | Berlaku untuk load teks berikutnya; gambar selalu row-major. |
| `/dim <W> <H>\|auto` | Mengatur dimensi default papan teks | Berlaku permanen untuk load teks berikutnya; gambar memakai hasil ekstraksi. |
| `/strict on\|off` | Mengatur validasi karakter | `on` menolak karakter tidak didukung; `off` mengabaikan dan melaporkannya. |
| `/info` | Menampilkan status | Board, kata, mode, worker, SIMD, limit, indeks huruf, memori, RSS, dan status gambar. |
| `/board [full]` | Menampilkan papan asli | `full` menampilkan seluruh baris. |
| `/result [full]` | Menampilkan papan hasil | Sel yang tidak termasuk hasil ditampilkan sebagai titik. |
| `/save <file>` | Menyimpan papan hasil | Hanya tersedia setelah hasil lengkap. |
| `/quit` atau `/exit` | Keluar | Menutup engine. |
| `/help` | Menampilkan bantuan | Menampilkan perintah yang tersedia di terminal. |

### Memahami hasil pencarian

Laporan solve menampilkan jumlah kandidat posisi, pemeriksaan karakter, total kecocokan, kata ditemukan/tidak ditemukan/terlalu panjang, worker, pembagian beban, timing fase, dampak delapan arah, serta penggunaan memori. Koordinat bersifat 0-based. Arah pencarian mengacu pada perubahan baris/kolom dari huruf awal menuju huruf akhir.

`/result` menampilkan mask sel yang menjadi bagian dari kecocokan. `/save` menyimpan papan hasil sebagai teks dengan sel yang tidak ditandai diganti `.`. Jika satu kata mempunyai beberapa kemunculan, hasil dapat mencakup lebih dari satu jalur.

---

## 4. Modul 3: Benchmark System (`./bench_ws`)

Benchmark runner berdiri sebagai executable terpisah dan mengorkestrasi engine melalui proses anak. Ia membutuhkan input papan dan file daftar kata untuk setiap engine yang diuji.

### Langkah penggunaan

1. Kompilasi runner:
   ```bash
   g++ -O2 -std=c++17 -pthread utils/benchmark_ws.cpp -o bench_ws
   ```
2. Jalankan:
   ```bash
   ./bench_ws
   ```
3. Masukkan path executable engine, misalnya `./engine`. Saat ditanya, tambahkan executable lain jika ingin membandingkan.
4. Untuk setiap engine, masukkan file board dan file daftar kata.
5. Masukkan jumlah warm-up dan benchmark runs, lalu ketik `continue` untuk memulai.

Runner menggunakan komunikasi proses/pipe untuk mengirim perintah load, load words, dan solve serta membaca laporan engine. Pastikan executable dapat dijalankan dan file input dapat dibaca dari direktori kerja.

### Mekanisme & metrik

- **Pre-flight/load:** memeriksa keberhasilan memuat board dan daftar kata sebelum mengukur solve.
- **Warm-up dan runs:** warm-up tidak dimasukkan ke statistik utama; run terukur diulang sesuai nilai yang dimasukkan.
- **Performance:** Minimum, Median, Mean, Maximum, dan Standard Deviation untuk total solve dan fase pencarian.
- **Core workload:** kandidat, perbandingan karakter, kecocokan, kata ditemukan/tidak ditemukan/terlalu panjang, jumlah worker, dan share beban terbesar.
- **Phase timing:** candidate collection, parallel search, result aggregation, board extraction/load, index construction, dan word-list loading.
- **Direction impact:** jumlah kemunculan median untuk delapan arah.
- **Memory:** median process peak RSS dan current RSS jika platform menyediakan data.
- **Consistency:** membandingkan ringkasan hasil antar-run; ketidakcocokan perlu diperiksa sebelum membandingkan waktu.

Gunakan median sebagai indikator utama, tetapi bandingkan hanya pengujian dengan board, daftar kata, konfigurasi, dan lingkungan yang setara. Benchmark bukan bukti otomatis bahwa hasil benar; validasi beberapa kasus secara terpisah.

---

## 5. Pemeriksaan dan troubleshooting

| Gejala | Pemeriksaan |
|---|---|
| `/load` gagal | Pastikan path benar, file dapat dibaca, dimensi W×H sesuai jumlah huruf, dan input hanya memakai A-Z sesuai mode strict. |
| `/solve` menolak dijalankan | Muat board dengan `/load` dan daftar kata dengan `/words`. |
| Papan gambar tidak didukung | Build ulang dengan `-DWS_WITH_IMAGE`, source extractor, OpenCV, Tesseract, dan Leptonica. |
| OCR gagal/uncertain | Periksa laporan/debug image, kualitas gambar, bahasa `eng.traineddata`, dan deteksi grid. Jangan gunakan hasil yang gagal. |
| AVX2 tidak tersedia | Gunakan `/simd auto`, `/simd sse2`, atau `/simd off`; jangan memaksa AVX2 pada CPU/OS yang tidak mendukung. |
| Benchmark tidak memperoleh hasil | Pastikan runner dan engine dibangun, executable path benar, input identik dan valid, serta sistem mendukung API proses POSIX. |

