# WordSearchChameLex — Spesifikasi File dan Status Pengembangan

**Jenis dokumen:** Inventaris teknis repositori  
**Status proyek:** **SOURCE TERSEDIA; VALIDASI PRODUKSI BELUM DIBUKTIKAN OLEH ARSIP**  
**Dasar penyusunan:** Pemeriksaan file pada arsip `WordSearchChameLex.zip` dan source pembanding dokumentasi Sudoku yang diberikan.

## 1. Tujuan dan ruang lingkup

WordSearchChameLex merupakan ekosistem pencarian kata pada papan dua dimensi. Sistem menggabungkan:
1. ekstraksi huruf papan dari gambar (opsional);
2. pencarian daftar kata pada papan teks/gambar;
3. pengukuran dan perbandingan performa engine.

Alur umum: board dimuat, daftar kata dimuat, indeks huruf dibangun, pencarian delapan arah dijalankan, hasil dilaporkan/disimpan, dan executable dapat diuji melalui benchmark.

## 2. Arsitektur tingkat tinggi

### 2.1 Word Search Image Extractor

`utils/WordSearchImageExtractor.cpp/.hpp` menyediakan API ekstraksi gambar. Implementasi menggunakan OpenCV untuk membaca gambar, menemukan area papan/grid, melakukan koreksi perspektif dan pemrosesan sel, serta Tesseract untuk mengenali huruf. Hasil disusun row-major dan divalidasi sebelum diberikan ke engine. API juga menyediakan render gambar jawaban dengan penanda berwarna per kata.

### 2.2 Word Search Engine

`engine.cpp` merupakan aplikasi C++17 interaktif. Engine memuat board teks atau gambar, memuat daftar kata, membangun indeks posisi A-Z, mengumpulkan kandidat, dan mencari kecocokan ke delapan arah. Implementasi mendukung mode serial dan paralel, thread pool persisten, dynamic/static scheduling, serta jalur SIMD horizontal SSE2/AVX2 dengan pemeriksaan dukungan runtime.

### 2.3 Benchmark System

`utils/benchmark_ws.cpp` merupakan runner terpisah yang menjalankan satu atau lebih executable engine melalui proses anak dan pipe. Runner memuat pasangan file board/word-list, melakukan warm-up dan pengukuran berulang, mem-parsing laporan solve, lalu menghitung statistik waktu, workload, fase, arah, memori, dan konsistensi.

### 2.4 Dependency Setup

`setup_ws_deps.sh` mendeteksi lingkungan, menyiapkan toolchain/dependensi sesuai jalur yang didukung, melakukan smoke test/build, dan menulis helper environment/build. Script memiliki opsi untuk memisahkan instalasi dan build serta memilih compiler/output directory.

## 3. Spesifikasi setiap file

| File | Spesifikasi dan tanggung jawab |
|---|---|
| `README.md` | Ikhtisar proyek, arsitektur, workflow, quick start, build, penggunaan engine, ekstraksi gambar, benchmark, struktur repository, dan batas status. |
| `GUIDE.md` | Panduan pengguna berbahasa Indonesia: prasyarat, setup, kompilasi, extractor, daftar perintah engine, benchmark, dan troubleshooting. |
| `SPEC.md` | Inventaris teknis, rincian arsitektur, batas, metrik, status, dan batasan dokumentasi. |
| `VERSIONS.md` | Catatan versi berdasarkan informasi yang benar-benar terlihat pada source arsip; bukan riwayat commit lengkap. |
| `engine.cpp` | Engine utama satu-file. Berisi thread pool, konfigurasi, mode pencarian, SIMD, validasi dan pemuatan board/words, indeks huruf, pencarian delapan arah, laporan, render integrasi gambar, benchmark internal, generator, serta command handlers. |
| `setup_ws_deps.sh` | Script setup/build. Memeriksa compiler C++17 dan pkg-config, menangani jalur Termux dan petunjuk desktop, mencari modul OpenCV, Tesseract/Leptonica, membangun komponen dan menghasilkan helper build. |
| `utils/WordSearchImageExtractor.hpp` | API publik extractor, konfigurasi, struktur geometri/OCR/hasil, batas maksimum, `WordMatch`, fungsi ekstraksi, validasi, laporan, render, dan helper murni. Tidak memiliki `main()`. |
| `utils/WordSearchImageExtractor.cpp` | Implementasi ekstraksi berbasis OpenCV/Tesseract: validasi konfigurasi, load image, deteksi papan/grid, koreksi perspektif, OCR, laporan, validasi hasil, dan render gambar jawaban. |
| `utils/WordSearchImageExtractorTests.cpp` | Source pengujian untuk extractor/helper. Arsip tidak menyertakan sistem test runner atau hasil test yang sudah dijalankan. |
| `utils/benchmark_ws.cpp` | Benchmark runner POSIX. Menjalankan executable, mengirim perintah melalui pipe, mengumpulkan snapshot, dan menghitung statistik per engine. |

## 4. Rincian modul extractor

### 4.1 API dan konfigurasi

Header mendefinisikan namespace `wsimg` dengan fungsi utama:
- `extractWordSearchImage(imagePath, config)` — mengekstrak papan dari gambar.
- `renderSolvedImage(extraction, matches, outputPath)` — membuat gambar jawaban berdasarkan daftar kecocokan.
- `validateExtractionResult()` — memvalidasi konsistensi hasil.
- `validateExtractionConfig()` — memvalidasi konfigurasi.
- `writeExtractionReport()` — menulis laporan teks.

Struktur penting:
- `ExtractionConfig` — batas input/output, ukuran target sel, skala, confidence OCR, bahasa, tessdata path, mode deteksi, override dimensi, dan opsi debug.
- `CellGeometry` — koordinat sel pada citra rectified dan citra asli.
- `CellOCRResult` — karakter, confidence, status valid/uncertain, indeks, dan debug image.
- `ExtractionResult` — status, dimensi, raw letters, urutan, statistik OCR, path hasil, transformasi perspektif, dan metadata deteksi.
- `WordMatch` — kata, koordinat awal/akhir, arah, dan indeks sel.

### 4.2 Batas dan aturan validasi

Header menetapkan `MAX_ROWS=200`, `MAX_COLS=200`, dan `MAX_CELLS=20000`. Nilai default konfigurasi meliputi:
- `maxInputPixels = 25.000.000`;
- `targetCellPixels = 160`;
- `maxScale = 6.0`;
- `maxOutputSide = 12.000`;
- `maxOutputPixels = 60.000.000`;
- `preDetectMaxSide = 1600`, `preDetectMinSide = 700`;
- `minOcrConfidence = 65.0`;
- `ocrLanguage = "eng"`;
- `multiAttemptOcr = true` dan `saveDebugImages = true`.

Validasi hasil mengharuskan jumlah sel sesuai dimensi, `recognizedCount + uncertainCount == cellCount`, status tiap OCR konsisten, dan karakter valid berada dalam A-Z. Hasil sukses tidak boleh memiliki sel uncertain. `maxInputPixels` diperiksa setelah `cv::imread` mendekode gambar; source secara eksplisit mencatat bahwa ini bukan perlindungan penuh sebelum alokasi decode.

### 4.3 Alur ekstraksi

Source menunjukkan tahapan validasi konfigurasi dan input, pembacaan gambar, pembatasan ukuran pasca-decode, deteksi area/grid, koreksi perspektif, pembesaran sel, OCR multi-attempt, penilaian confidence, dan validasi akhir. Bila ada sel uncertain, hasil ditandai gagal dan tidak boleh diteruskan sebagai board solver.

## 5. Rincian engine

### 5.1 Representasi dan batas

- Board disimpan linear dengan `index = row * WIDTH + col`.
- Huruf dinormalisasi ke uppercase ASCII A-Z.
- Dimensi board maksimum dibatasi oleh `Config::MAX_CELLS = 64 × 1024 × 1024`.
- File board maksimum 4 × MAX_CELLS byte (256 MiB); file word-list maksimum 64 MiB.
- Word-list maksimum 100.000 entri; panjang kata maksimum 1.024 karakter.
- Worker maksimum 256.
- Koordinat laporan 0-based.

### 5.2 Indeks dan kandidat pencarian

Engine membangun indeks posisi untuk setiap huruf A-Z. Kandidat posisi awal dapat dikumpulkan berdasarkan huruf awal kata, sehingga pencarian indexed tidak harus memulai pemeriksaan dari setiap sel board. Mode direct serial tersedia sebagai pembanding baseline.

### 5.3 Delapan arah

Konstanta arah yang didefinisikan engine:
- RIGHT, LEFT;
- UP, DOWN;
- UP_RIGHT, UP_LEFT;
- DOWN_RIGHT, DOWN_LEFT.

Setiap kandidat diperiksa sepanjang panjang kata dan ditolak bila rentang koordinat keluar dari batas board atau karakter tidak cocok. Laporan mengelompokkan jumlah kecocokan berdasarkan delapan arah.

### 5.4 Mode eksekusi

Enum `SearchMode` memuat:
- `DirectSerial` — pencarian serial tanpa jalur indexed utama;
- `IndexedSerial` — pencarian serial menggunakan indeks;
- `IndexedStatic` — pembagian kerja paralel static;
- `IndexedDynamic` — pembagian kerja paralel dynamic.

Engine menggunakan thread pool persisten dan hasil/statistik lokal worker yang digabungkan. Parameter paralelisme adaptif yang terlihat pada source mencakup ambang operasi dan kandidat per worker.

### 5.5 SIMD

Enum SIMD memuat `Off`, `Auto`, `SSE2`, dan `AVX2`. Jalur SIMD diterapkan pada perbandingan horizontal. Source membedakan instruksi yang terkompilasi dari kemampuan CPU/OS saat runtime. `Auto` memilih jalur yang tersedia; non-x86/ARM64 dapat berjalan dengan scalar. Binary hasil `--native` atau `-march=native` tidak boleh dianggap portabel lintas CPU.

### 5.6 Command system dan output

REPL menerima perintah untuk load board, load words, solve, render, benchmark internal, generator, konfigurasi thread/mode/SIMD/chunk, urutan fill/dimensi/strict, info, board/result, save, help, dan quit. `/solve` mencetak statistik dan papan hasil. Untuk board gambar, engine dapat menawarkan render gambar jawaban pada gambar asli.

## 6. Rincian benchmark

### 6.1 Benchmark internal

`/bench [runs]` membandingkan direct serial, indexed serial, indexed parallel static/dynamic, dan varian SIMD yang tersedia. Source membatasi runs pada 1–20 dan melakukan satu warm-up. `/chunkbench [runs]` membandingkan ukuran chunk auto, 16, 32, 64, 128, 256, dan 512.

### 6.2 Benchmark eksternal

`benchmark_ws.cpp` menjalankan satu atau lebih executable engine dengan pasangan file board/word list. Struktur `SolveSnapshot` memuat:
- total time, search time, collect, aggregate, board load, index, dan word load;
- candidates, comparisons, matches, found, not found, too long;
- worker requested/max/active dan share maksimum;
- dimensi board, jumlah sel/kata, mode, SIMD, chunk;
- peak/current RSS dan delapan arah.

`BenchmarkResult` menyimpan keberhasilan/kegagalan run dan statistik Minimum, Maximum, Mean, Median, Standard Deviation untuk total serta search time, dan median metrik workload/fase/arah/memori. Runner memeriksa konsistensi hasil antar-run dan menyediakan ringkasan perbandingan median antar-engine.

## 7. Perintah engine yang didokumentasikan

| Perintah | Fungsi berdasarkan command handler/help source |
|---|---|
| `/load <file.txt> [W H]` | Memuat board teks; dimensi dapat diberikan eksplisit. |
| `/load <gambar.jpg/jpeg/png>` | Mengekstrak board gambar jika build image aktif. |
| `/words <file>` | Memuat daftar kata. |
| `/solve` | Menjalankan pencarian, mencetak laporan dan result board. |
| `/render [file.png]` | Render ulang gambar jawaban untuk board gambar dengan hasil solve lengkap. |
| `/bench [runs]` | Benchmark mode dan SIMD engine internal. |
| `/chunkbench [runs]` | Benchmark variasi chunk dynamic. |
| `/gen W H N [seed]` | Membuat board/word-list uji dan auto-load. |
| `/threads <n>` | Mengatur jumlah worker. |
| `/mode direct\|serial\|static\|dynamic` | Memilih mode pencarian. |
| `/simd off\|auto\|sse2\|avx2` | Mengatur SIMD. |
| `/chunk <n>\|auto` | Mengatur chunk dynamic. |
| `/fill row\|col` | Mengatur urutan isi board teks. |
| `/dim <W> <H>\|auto` | Mengatur dimensi board teks. |
| `/strict on\|off` | Mengatur perlakuan karakter input yang tidak didukung. |
| `/info` | Menampilkan konfigurasi, indeks, limit, memori, dan status gambar. |
| `/board [full]` | Menampilkan board asli. |
| `/result [full]` | Menampilkan board hasil. |
| `/save <file>` | Menyimpan result board ke teks. |
| `/help` | Menampilkan bantuan. |
| `/quit`, `/exit` | Keluar dari engine. |

## 8. Status pengembangan saat ini

Arsip menunjukkan source implementasi untuk engine, extractor, test source, benchmark runner, dan setup script. Namun, **arsip yang diperiksa belum cukup untuk menyatakan proyek telah tervalidasi sebagai production-ready atau memiliki rilis stabil resmi**.

Dasar penilaian:
1. Tidak ada file penanda stable atau metadata rilis formal di arsip.
2. Hanya satu source engine utama disertakan; tidak ada direktori source versi historis atau catatan perubahan lengkap.
3. Banner engine menyebut v1.4, sedangkan komentar header source menjelaskan integrasi gambar v1.3. Ini dicatat sebagai perbedaan metadata internal, bukan disimpulkan sebagai dua rilis terpisah.
4. Arsip tidak menyertakan hasil eksekusi test suite atau laporan benchmark aktual.
5. Extractor bergantung pada versi/library OpenCV, Tesseract, Leptonica, serta data bahasa yang sesuai; dukungan aktual harus diuji pada lingkungan target.
6. Benchmark eksternal menggunakan API proses POSIX sehingga portabilitasnya berbeda dari engine inti yang dapat dibangun tanpa fitur gambar.

## 9. Rekomendasi pekerjaan lanjutan

1. Tetapkan nomor versi dan changelog resmi yang selaras dengan banner serta komentar source.
2. Tambahkan instruksi build/test teruji untuk Termux, Linux desktop, dan target lain yang memang didukung.
3. Jalankan `WordSearchImageExtractorTests.cpp` melalui harness test yang terdokumentasi dan simpan hasilnya.
4. Buat dataset uji pencarian deterministik: kata horizontal, vertikal, diagonal, terbalik, duplikat, tidak ditemukan, terlalu panjang, dan batas tepi.
5. Verifikasi kesetaraan hasil antar-mode serial, static, dynamic, dan SIMD.
6. Simpan hasil benchmark dengan spesifikasi CPU, compiler, flags, OS, konfigurasi thread, dan input.
7. Dokumentasikan kebijakan lisensi dan distribusi; arsip sumber yang diperiksa tidak menyertakan LICENSE.
8. Uji kegagalan OCR, papan miring/kecil, kontras rendah, sel tidak lengkap, serta file gambar berukuran besar.

## 10. Batasan dokumen

Dokumen ini menjelaskan struktur dan perilaku yang dapat diamati pada source yang diberikan. Dokumen tidak mengklaim bahwa semua platform/dependensi telah diuji, tidak menggantikan hasil benchmark, dan tidak menjamin akurasi OCR untuk setiap gambar. Klaim performa atau kesiapan produksi harus didukung pengujian yang dapat direproduksi.
