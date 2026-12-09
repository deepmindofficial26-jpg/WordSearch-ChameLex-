# WordSearchChameLex — Catatan Versi

## Informasi versi yang dapat diverifikasi

Arsip yang diperiksa hanya menyertakan satu `engine.cpp` utama. Banner runtime pada source menampilkan **WORD SEARCH ENGINE v1.4 — ChameLex**. Komentar header source menjelaskan integrasi gambar sebagai **v1.3**. Karena tidak ada source versi terdahulu, tag rilis, atau riwayat commit dalam arsip, dokumen ini tidak merekonstruksi versi perantara.

## Fitur yang tercatat pada source saat ini

| Area | Implementasi yang terlihat |
|---|---|
| Search core | Indexed Parallel Eight-Direction Search. |
| Board storage | Linear storage dengan `index = row * WIDTH + col`. |
| Direction | RIGHT, LEFT, UP, DOWN, UP_RIGHT, UP_LEFT, DOWN_RIGHT, DOWN_LEFT. |
| Execution | Direct serial, indexed serial, indexed static, indexed dynamic. |
| Parallelism | Persistent thread pool, worker-local results, merge, dan adaptive parallelism. |
| SIMD | SSE2/AVX2 horizontal compare dengan compile-time dan runtime dispatch; scalar fallback. |
| Image integration | `/load` JPG/JPEG/PNG, deteksi grid, OCR, validasi ketat, dan render gambar jawaban. |
| Internal benchmark | `/bench` dan `/chunkbench`. |
| External benchmark | `utils/benchmark_ws.cpp` untuk beberapa executable dan input. |

## Catatan metadata

- Banner runtime: `v1.4`.
- Komentar header: `v1.3 — Image Load Integration`.
- Image extractor header: `WordSearchImageExtractor v1.0`.
- Benchmark source: `WORD SEARCH ENGINE BENCHMARK SYSTEM v1.0`.

Label tersebut disalin dari source yang tersedia. Tidak ada bukti dalam arsip untuk menetapkan tanggal rilis, kompatibilitas antarversi, atau status stable.

## Kebijakan pembaruan dokumentasi

Setiap perubahan versi berikutnya sebaiknya mencatat tanggal, file yang berubah, perilaku yang ditambahkan/dihapus, perubahan format input/output, perubahan dependensi, hasil pengujian, dan benchmark yang dapat direproduksi. Jangan menaikkan status menjadi stable hanya berdasarkan keberhasilan kompilasi.
