# WordSearchChameLex

**C++17 Word Search engine** untuk mencari daftar kata pada papan huruf dua dimensi, dengan pencarian delapan arah, indeks huruf, thread pool persisten, penjadwalan paralel, dan dispatch SIMD. Integrasi ekstraksi papan dari gambar tersedia sebagai fitur opsional melalui OpenCV dan Tesseract OCR.

> **Catatan cakupan arsip:** paket sumber yang diperiksa berisi satu `engine.cpp`, satu image extractor, satu benchmark runner, dan script setup. Tidak ada kumpulan source versi historis atau hasil benchmark produksi yang disertakan. Versi yang ditampilkan banner engine adalah v1.4; komentar awal file masih menyebut v1.3 untuk integrasi gambar.

## Project overview

WordSearchChameLex memproses dua input: papan huruf (teks atau gambar) dan daftar kata. Engine membangun indeks posisi setiap huruf A-Z, mengumpulkan kandidat posisi awal, lalu memeriksa kecocokan ke delapan arah. Hasil mencakup kata ditemukan/tidak ditemukan, koordinat awal-akhir, arah, statistik workload, dan papan hasil.

## Architecture

1. **Word Search Engine (`engine.cpp`)** — antarmuka interaktif, validasi input, pemuatan papan dan kata, indeks huruf, pencarian serial/paralel, SIMD, pelaporan, generator, dan penyimpanan hasil.
2. **Word Search Image Extractor (`utils/WordSearchImageExtractor.*`)** — deteksi papan pada gambar, koreksi perspektif, pembacaan huruf menggunakan Tesseract, validasi ketat, laporan ekstraksi, dan render gambar jawaban.
3. **Benchmark System (`utils/benchmark_ws.cpp`)** — menjalankan satu atau lebih executable engine pada input yang sama, melakukan warm-up dan runs, mengambil metrik solve, dan membandingkan hasil.
4. **Dependency setup (`setup_ws_deps.sh`)** — menyiapkan compiler, OpenCV/Tesseract sesuai platform yang terdeteksi, build engine/extractor, dan menghasilkan helper build.

### Workflow

```text
Board teks ─────────────────────────────┐
                                       ├─> /load + /words -> index -> /solve -> result
Gambar -> deteksi grid -> OCR -> validasi┘                         └-> gambar jawaban

Executable engine + board + word list -> benchmark_ws -> statistik/perbandingan
```

### Search process

- Board disimpan linear dengan indeks `row * WIDTH + col`.
- Indeks A-Z menyimpan posisi kemunculan tiap huruf untuk mengurangi kandidat awal.
- Setiap kata diperiksa dalam delapan arah: RIGHT, LEFT, UP, DOWN, UP_RIGHT, UP_LEFT, DOWN_RIGHT, dan DOWN_LEFT.
- Mode yang tersedia: direct serial, indexed serial, indexed static, dan indexed dynamic.
- Thread pool persisten menjalankan pekerjaan paralel; hasil worker lokal digabungkan setelah pencarian.
- Jalur SIMD horizontal SSE2/AVX2 dipilih berdasarkan konfigurasi build dan dukungan CPU/OS saat runtime. Pada platform non-x86, jalur scalar tetap tersedia.
- Hasil menyimpan koordinat dan arah setiap kecocokan. Jika satu kata muncul lebih dari sekali, seluruh kemunculan dapat dicatat.

## Quick start

### 1. Requirements

- Compiler C++17 (`g++` atau `clang++`).
- POSIX/Linux untuk benchmark runner (`fork`, `pipe`, `waitpid`, `/proc` untuk sebagian metrik memori).
- `pthread` untuk engine.
- Fitur gambar opsional: OpenCV (core, imgproc, imgcodecs, calib3d), Tesseract OCR, Leptonica, dan data bahasa `eng`.

### 2. Build engine tanpa fitur gambar

```bash
g++ -O3 -std=c++17 -pthread engine.cpp -o engine
```

Mode ini mendukung papan teks. Pemanggilan `/load` ke file gambar tidak tersedia.

### 3. Build engine dengan fitur gambar

Pastikan `pkg-config` dapat menemukan modul OpenCV, Tesseract, dan Leptonica. Nama modul OpenCV dapat berbeda (`opencv5`, `opencv4`, atau `opencv`); sesuaikan perintah dengan hasil `pkg-config --list-all`.

```bash
g++ -O3 -std=c++17 -pthread -DWS_WITH_IMAGE \
  engine.cpp utils/WordSearchImageExtractor.cpp \
  $(pkg-config --cflags --libs opencv5 tesseract lept) -o engine
```

Jika modul OpenCV di sistem bernama `opencv4`, ganti `opencv5` dengan `opencv4`. Pastikan `eng.traineddata` tersedia bagi Tesseract.

### 4. Build benchmark runner

```bash
g++ -O2 -std=c++17 -pthread utils/benchmark_ws.cpp -o bench_ws
```

### 5. Dependency setup helper

```bash
bash setup_ws_deps.sh --help
bash setup_ws_deps.sh
```

Script menargetkan Termux sebagai jalur instalasi paket otomatis utama. Pada Linux desktop, script menampilkan petunjuk paket distro; opsi `--auto-install` mencoba instalasi otomatis pada lingkungan yang didukung script. Tinjau script sebelum menjalankannya karena dapat memasang paket dan membangun helper di direktori kerja. Lihat [GUIDE.md](GUIDE.md) untuk rincian opsi dan kehati-hatian.

## Using the engine

```text
./engine
/load board.txt 12 12
/words words.txt
/info
/solve
/result full
/save result.txt
/quit
```

Papan teks harus berisi tepat `W × H` karakter A-Z setelah aturan whitespace dan validasi diterapkan. Jika dimensi tidak diberikan, engine menggunakan mode auto-square. Format rinci dan daftar perintah tersedia di [GUIDE.md](GUIDE.md).

## Image extraction

Build dengan `-DWS_WITH_IMAGE`, lalu muat gambar:

```text
/load puzzle.jpg
```

Format gambar yang diterima: JPG/JPEG/PNG. Extractor mendeteksi grid, mengubah perspektif, memperbesar sel untuk OCR, dan menyusun huruf secara row-major. Validasi bersifat ketat: semua sel harus terbaca sebagai A-Z dan tidak boleh ada sel `uncertain`. Jika OCR meragukan, hasil tidak diserahkan ke solver. Periksa laporan dan gambar debug, perbaiki gambar sumber, lalu ulangi. Setelah `/solve`, engine menawarkan render jawaban ke gambar asli; `/render [file.png]` dapat mengulang render dari hasil terakhir.

## Benchmarking

Tersedia dua jalur:

- `/bench [runs]` di dalam engine: membandingkan mode pencarian dan jalur SIMD pada board/kata yang sedang dimuat, dengan satu warm-up.
- `./bench_ws`: menjalankan executable engine eksternal untuk satu atau lebih pasangan file board dan daftar kata, dengan jumlah warm-up dan runs yang ditentukan pengguna. Menghasilkan statistik total/search, workload, arah, fase waktu, memori, dan konsistensi hasil.

Gunakan median sebagai pembanding utama, periksa pula konsistensi jumlah kecocokan dan keberhasilan run. Jangan menyimpulkan performa umum dari satu input saja.

## Repository layout

```text
WordSearchChameLex/
├── README.md
├── GUIDE.md
├── SPEC.md
├── VERSIONS.md
├── engine.cpp
├── setup_ws_deps.sh
└── utils/
    ├── WordSearchImageExtractor.cpp
    ├── WordSearchImageExtractor.hpp
    ├── WordSearchImageExtractorTests.cpp
    └── benchmark_ws.cpp
```

## Development status

Arsip ini merupakan source project yang dapat dikembangkan dan diuji. Dokumentasi ini tidak menyatakan adanya rilis stabil resmi: arsip tidak menyertakan file penanda stable, matriks platform yang tervalidasi, atau hasil benchmark lintas perangkat. Jalankan test extractor/helper dan benchmark pada target deployment sebelum menetapkan status produksi.

## License

Arsip WordSearchChameLex yang diberikan tidak menyertakan file lisensi. Penggunaan ulang dan distribusi perlu mengikuti ketentuan pemilik/pembuat source; dokumentasi ini tidak menetapkan lisensi baru.
