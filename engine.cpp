// ============================================================================
//  engine.cpp
//  WORD SEARCH ENGINE v1.3 — Image Load Integration (WordSearchImageExtractor)
//  Single-File C++17 Engine + integrasi modul ekstraksi gambar
//
//  Algoritma inti : Indexed Parallel Eight-Direction Search (TIDAK DIUBAH)
//  Penyimpanan    : Linear  (index = row * WIDTH + col)
//  Paralelisme    : Thread pool persisten, static & dynamic scheduling,
//                   adaptive parallelism, worker-local results + merge
//  SIMD           : SSE2 / AVX2 horizontal-only, compile-time + RUNTIME dispatch
//
//  v1.3 (integrasi gambar — memakai API extractor, extractor TIDAK diubah):
//   [I1] /load mendukung .jpg/.jpeg/.png -> ekstraksi gambar jadi huruf panjang
//        row-major (kiri-atas -> kanan -> turun -> kanan-bawah) via
//        wsimg::extractWordSearchImage().
//   [I2] Animasi titik berjalan selama ekstraksi (worker thread + poll).
//   [I3] Validasi ketat: huruf harus bersih, jumlah == rows*cols, tanpa sel
//        ragu. Gagal/ragu -> data DIBUANG, papan aktif tetap, peringatan
//        "perbaiki gambar" + tekan ENTER kembali ke lobby.
//   [I4] Sukses -> board+index dibangun transaksional -> papan tampil di terminal.
//   [I5] Setelah /solve: tanya "jadikan gambar jawaban? y/n"; y ->
//        wsimg::renderSolvedImage() menggambar kotak warna per kata pada gambar
//        ASLI (semua huruf tetap terlihat). n -> lanjut tanpa render.
//   [I6] /render untuk mengulang gambar jawaban dari solve terakhir.
//
//  Build TANPA gambar (portabel, tanpa OpenCV/Tesseract):
//    g++ -O3 -std=c++17 -pthread engine.cpp -o engine
//  Build DENGAN gambar (aktifkan -DWS_WITH_IMAGE + link extractor):
//    g++ -O3 -std=c++17 -pthread -DWS_WITH_IMAGE \
//        engine.cpp WordSearchImageExtractor.cpp \
//        $(pkg-config --cflags --libs opencv5 tesseract lept) -o engine
//  (ARM64/Termux: pkg-config opencv5; tanpa -march=native agar portabel)
// ============================================================================
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// ----------------------------- Dukungan gambar ----------------------------
// [I1] Integrasi opsional: aktifkan dengan -DWS_WITH_IMAGE dan link
// WordSearchImageExtractor.cpp + OpenCV + Tesseract. Tanpa makro ini engine
// tetap bisa dikompilasi sendiri (dukungan gambar dimatikan dengan pesan jelas).
#if defined(WS_WITH_IMAGE)
#  include "utils/WordSearchImageExtractor.hpp"
#  include <opencv2/imgproc.hpp>   // [S2] engine menggambar kapsul sendiri
#  include <opencv2/imgcodecs.hpp>
#  define WS_IMAGE_ENABLED 1
#else
#  define WS_IMAGE_ENABLED 0
#endif

// ----------------------------- SIMD gating --------------------------------
// [v1.2 R3] Bedakan DUA hal berbeda:
//   (a) COMPILED : jalur instruksi ADA di dalam binary (compile-time).
//   (b) CPU_HAS  : CPU + OS yang MENJALANKAN binary benar-benar mendukung.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  define WS_X86 1
#  include <immintrin.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#  if defined(__SSE2__) || defined(_M_X64)
#    define WS_HAVE_SSE2 1
#  endif
#  if defined(__GNUC__) || defined(__clang__)
#    define WS_HAVE_AVX2 1
#    define WS_AVX2_ATTR __attribute__((target("avx2")))
#  elif defined(_MSC_VER)
#    define WS_HAVE_AVX2 1
#    define WS_AVX2_ATTR
#  endif
#endif
#ifndef WS_HAVE_AVX2
#  define WS_HAVE_AVX2 0
#endif
#ifndef WS_HAVE_SSE2
#  define WS_HAVE_SSE2 0
#endif
#ifndef WS_AVX2_ATTR
#  define WS_AVX2_ATTR
#endif
static constexpr bool SSE2_COMPILED = (WS_HAVE_SSE2 != 0);
static constexpr bool AVX2_COMPILED = (WS_HAVE_AVX2 != 0);

static bool detectCpuAVX2() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4];
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return false;                                  // ARM64 / non-x86 -> scalar
#endif
}
static const bool CPU_HAS_AVX2 = detectCpuAVX2();
static constexpr bool CPU_HAS_SSE2 = SSE2_COMPILED;
static const bool AVX2_USABLE = AVX2_COMPILED && CPU_HAS_AVX2;

// ----------------------------- Utilitas dasar -----------------------------
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

static inline double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static inline bool isUpperAlpha(char ch) { return ch >= 'A' && ch <= 'Z'; }
static inline char toUpperASCII(char ch) {
    return (ch >= 'a' && ch <= 'z') ? char(ch - 'a' + 'A') : ch;
}
static inline bool isSpaceASCII(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}
static std::string lowerStr(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return s;
}
static bool parseInt(const std::string& s, long long& v) {
    auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}
static bool hasUTF8BOM(const std::string& s) {
    return s.size() >= 3 &&
           (unsigned char)s[0] == 0xEF &&
           (unsigned char)s[1] == 0xBB &&
           (unsigned char)s[2] == 0xBF;
}
// [I1] Deteksi berkas gambar dari ekstensi (jpg/jpeg/png)
static bool isImagePath(const std::string& path) {
    auto pos = path.find_last_of('.');
    if (pos == std::string::npos) return false;
    std::string ext = lowerStr(path.substr(pos + 1));
    return ext == "jpg" || ext == "jpeg" || ext == "png";
}
static std::vector<std::string> tokenize(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    bool inq = false, has = false;
    for (char ch : s) {
        if (ch == '"') { inq = !inq; has = true; continue; }
        if (!inq && isSpaceASCII(ch)) {
            if (has || !cur.empty()) { out.push_back(cur); cur.clear(); has = false; }
            continue;
        }
        cur += ch;
    }
    if (has || !cur.empty()) out.push_back(cur);
    return out;
}
static bool readWholeFile(const std::string& path, std::string& out, std::string& err,
                          uint64_t maxBytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "file tidak ditemukan / tidak bisa dibuka: " + path; return false; }
    std::streamoff sz = f.tellg();
    if (sz < 0) { err = "gagal membaca ukuran file: " + path; return false; }
    if ((uint64_t)sz > maxBytes) {
        std::ostringstream os;
        os << "ukuran file " << (uint64_t)sz << " byte melebihi batas " << maxBytes
           << " byte untuk " << path << " (ditolak SEBELUM alokasi buffer)";
        err = os.str();
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    if (sz > 0 && !f.read(&out[0], (std::streamsize)sz)) {
        err = "gagal membaca isi file: " + path;
        out.clear();
        return false;
    }
    return true;
}
static void procRSS(uint64_t& peakKB, uint64_t& curKB) {
    peakKB = curKB = 0;
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0)
            peakKB = (uint64_t)std::strtoull(line.c_str() + 6, nullptr, 10);
        else if (line.rfind("VmRSS:", 0) == 0)
            curKB = (uint64_t)std::strtoull(line.c_str() + 6, nullptr, 10);
    }
#endif
}
// [U1] Bersihkan layar terminal (ANSI) untuk "refresh lobby".
static void clearScreen() {
    std::cout << "\033[2J\033[H\033[3J" << std::flush;
}

// ----------------------------- Arah & struktur ----------------------------
// [SPEC 5.1] Delapan arah — TIDAK DIUBAH
struct Direction { int dr, dc; const char* name; };
static constexpr std::array<Direction, 8> DIRS = {{
    { 0,  1, "RIGHT"      },
    { 0, -1, "LEFT"       },
    {-1,  0, "UP"         },
    { 1,  0, "DOWN"       },
    {-1,  1, "UP_RIGHT"   },
    {-1, -1, "UP_LEFT"    },
    { 1,  1, "DOWN_RIGHT" },
    { 1, -1, "DOWN_LEFT"  }
}};

struct Match {
    uint32_t wordId;
    uint32_t start;
    uint32_t end;
    uint8_t  dir;
    uint32_t worker;
};

// [SPEC 8.8] Worker-local results — TIDAK DIUBAH
struct alignas(64) WorkerResult {
    std::vector<Match> matches;
    uint64_t candidates  = 0;
    uint64_t comparisons = 0;
    void reset() { matches.clear(); candidates = 0; comparisons = 0; }
};
struct WorkerStats { uint64_t candidates = 0, comparisons = 0, matches = 0; };
struct WordEntry { std::string text; };

enum class SearchMode { DirectSerial, IndexedSerial, IndexedStatic, IndexedDynamic };
static const char* modeName(SearchMode m) {
    switch (m) {
        case SearchMode::DirectSerial:   return "DIRECT_SERIAL";
        case SearchMode::IndexedSerial:  return "INDEXED_SERIAL";
        case SearchMode::IndexedStatic:  return "INDEXED_PARALLEL_STATIC";
        case SearchMode::IndexedDynamic: return "INDEXED_PARALLEL_DYNAMIC";
    }
    return "?";
}

enum class SimdPath { Scalar, SSE2, AVX2 };
enum class SimdMode { Off, Auto, SSE2, AVX2 };
static const char* simdPathName(SimdPath p) {
    switch (p) {
        case SimdPath::Scalar: return "scalar";
        case SimdPath::SSE2:   return "SSE2";
        case SimdPath::AVX2:   return "AVX2";
    }
    return "?";
}
static const char* simdModeName(SimdMode m) {
    switch (m) {
        case SimdMode::Off:  return "off";
        case SimdMode::Auto: return "auto";
        case SimdMode::SSE2: return "sse2";
        case SimdMode::AVX2: return "avx2";
    }
    return "?";
}
static SimdPath resolveSimd(SimdMode m) {
    switch (m) {
        case SimdMode::Off:  return SimdPath::Scalar;
        case SimdMode::SSE2: return SSE2_COMPILED ? SimdPath::SSE2 : SimdPath::Scalar;
        case SimdMode::AVX2: return AVX2_USABLE ? SimdPath::AVX2 : SimdPath::Scalar;
        case SimdMode::Auto: return AVX2_USABLE ? SimdPath::AVX2
                                                : (SSE2_COMPILED ? SimdPath::SSE2
                                                                 : SimdPath::Scalar);
    }
    return SimdPath::Scalar;
}

struct Config {
    int  width = 0, height = 0;          // 0,0 = auto-square; /dim permanen
    bool colMajor = false;
    bool strict   = true;
    SimdMode simdMode = SimdMode::Auto;
    uint64_t chunkOverride = 0;
    int  threads  = 4;
    SearchMode mode = SearchMode::IndexedDynamic;
    static constexpr uint64_t MAX_CELLS = 64ull * 1024ull * 1024ull;
    static constexpr int      MAX_THREADS = 256;
    static constexpr uint64_t PAR_MIN_OPS = 50000;
    static constexpr uint64_t PAR_MIN_CAND_PER_WORKER = 512;
    static constexpr uint64_t MAX_CHUNK = 1048576;
    static constexpr uint64_t MAX_BOARD_FILE_BYTES = 4ull * MAX_CELLS;      // 256 MiB
    static constexpr uint64_t MAX_WORD_FILE_BYTES  = 64ull * 1024 * 1024;   // 64 MiB
    static constexpr size_t   MAX_WORDS    = 100000;
    static constexpr size_t   MAX_WORD_LEN = 1024;
};

struct SolveReport {
    bool valid = false, complete = false;
    SearchMode mode = SearchMode::IndexedDynamic;
    SimdPath simdPath = SimdPath::Scalar;
    uint64_t chunkOverride = 0;
    int  workersRequested = 0, workersMaxUsed = 0;
    std::vector<std::vector<Match>> perWord;
    std::vector<uint8_t> mask;
    std::vector<WorkerStats> workerTotals;
    uint64_t totalCandidates = 0, totalComparisons = 0, totalMatches = 0;
    size_t foundWords = 0, notFoundWords = 0, tooLongWords = 0;
    double collectMs = 0, searchMs = 0, aggregateMs = 0, totalMs = 0;
    double loadBoardMs = 0, indexMs = 0, loadWordsMs = 0;
    std::string error;
};

// ----------------------------- SIMD compare -------------------------------
using EqualFn = bool(*)(const char*, const char*, size_t, uint64_t&);

#if WS_HAVE_SSE2
static bool sse2Equal(const char* a, const char* b, size_t n, uint64_t& cmp) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        unsigned mask = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb));
        cmp += 16;
        if (mask != 0xFFFFu) return false;
    }
    for (; i < n; ++i) { ++cmp; if (a[i] != b[i]) return false; }
    return true;
}
#endif
#if WS_HAVE_AVX2
WS_AVX2_ATTR static bool avx2Equal(const char* a, const char* b, size_t n, uint64_t& cmp) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        unsigned mask = (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        cmp += 32;
        if (mask != 0xFFFFFFFFu) return false;
    }
    for (; i < n; ++i) { ++cmp; if (a[i] != b[i]) return false; }
    return true;
}
#endif
static EqualFn pickEqual(SimdPath p) {
#if WS_HAVE_AVX2
    if (p == SimdPath::AVX2) return &avx2Equal;
#endif
#if WS_HAVE_SSE2
    if (p == SimdPath::SSE2) return &sse2Equal;
#endif
    (void)p;
    return nullptr;
}

// ----------------------------- Thread pool --------------------------------
// [SPEC 9.4] TIDAK DIUBAH: generation-based dispatch, predicate wait,
// exception per worker, persistent workers.
class ThreadPool {
public:
    explicit ThreadPool(size_t n) {
        n = std::max<size_t>(1, n);
        errors.resize(n);
        for (size_t i = 0; i < n; ++i)
            workers.emplace_back([this, i] { workerLoop(i); });
    }
    ~ThreadPool() {
        { std::lock_guard<std::mutex> lk(mtx); stop = true; }
        cvWork.notify_all();
        for (auto& t : workers) t.join();
    }
    size_t size() const { return workers.size(); }

    bool run(size_t n, const std::function<void(size_t)>& fn) {
        n = std::min(n, workers.size());
        if (n == 0) return true;
        if (n == 1) {
            errors[0] = nullptr;
            try { fn(0); } catch (...) { errors[0] = std::current_exception(); return false; }
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            job = &fn; active = n; finished = 0; ++generation;
            for (size_t i = 0; i < n; ++i) errors[i] = nullptr;
        }
        cvWork.notify_all();
        {
            std::unique_lock<std::mutex> lk(mtx);
            cvDone.wait(lk, [&] { return finished == active; });
            job = nullptr;
        }
        for (size_t i = 0; i < n; ++i) if (errors[i]) return false;
        return true;
    }
    std::exception_ptr firstError() const {
        for (auto& e : errors) if (e) return e;
        return nullptr;
    }
private:
    void workerLoop(size_t id) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(size_t)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cvWork.wait(lk, [&] { return stop || generation != seen; });
                if (stop) return;
                seen = generation;
                if (id >= active) continue;
                fn = job;
            }
            try { (*fn)(id); }
            catch (...) {
                std::lock_guard<std::mutex> lk(mtx);
                errors[id] = std::current_exception();
            }
            { std::lock_guard<std::mutex> lk(mtx); ++finished; }
            cvDone.notify_one();
        }
    }
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cvWork, cvDone;
    const std::function<void(size_t)>* job = nullptr;
    uint64_t generation = 0, finished = 0;
    size_t active = 0;
    bool stop = false;
    std::vector<std::exception_ptr> errors;
};

// ----------------------------- Engine --------------------------------------
class Engine {
public:
    Engine() {
        unsigned hw = std::thread::hardware_concurrency();
        cfg.threads = hw > 0 ? (int)hw : 4;
        if (cfg.threads > Config::MAX_THREADS) cfg.threads = Config::MAX_THREADS;
        pool = std::make_unique<ThreadPool>((size_t)cfg.threads);
    }

    void repl() {
        refreshLobby();
        std::string line;
        for (;;) {
            std::cout << "\nws> " << std::flush;
            if (!std::getline(std::cin, line)) { std::cout << "\n"; break; }
            auto t = tokenize(line);
            // [U1] ENTER tanpa perintah -> refresh lobby (tidak ada sisa "ws>")
            if (t.empty()) { refreshLobby(); continue; }
            std::string cmd = lowerStr(t[0]);
            try {
                if      (cmd == "/help")       help();
                else if (cmd == "/load")       cmdLoad(t);
                else if (cmd == "/words")      cmdWords(t);
                else if (cmd == "/solve")      cmdSolve();
                else if (cmd == "/render")     cmdRender(t);
                else if (cmd == "/bench")      cmdBench(t);
                else if (cmd == "/chunkbench") cmdChunkBench(t);
                else if (cmd == "/gen")        cmdGen(t);
                else if (cmd == "/threads")    cmdThreads(t);
                else if (cmd == "/mode")       cmdMode(t);
                else if (cmd == "/simd")       cmdSimd(t);
                else if (cmd == "/chunk")      cmdChunk(t);
                else if (cmd == "/fill")       cmdFill(t);
                else if (cmd == "/dim")        cmdDim(t);
                else if (cmd == "/strict")     cmdStrict(t);
                else if (cmd == "/info")       cmdInfo();
                else if (cmd == "/board")      cmdShowBoard(t);
                else if (cmd == "/result")     cmdShowResult(t);
                else if (cmd == "/save")       cmdSave(t);
                else if (cmd == "/clear" || cmd == "/lobby") refreshLobby();
                else if (cmd == "/quit" || cmd == "/exit") { std::cout << "Bye.\n"; break; }
                else if (!cmd.empty() && cmd[0] == '/') {
                    std::cout << "[ERROR] Perintah tidak dikenal: " << cmd << " (/help)\n";
                    waitEnter();
                } else {
                    std::cout << "Perintah diawali '/'. Ketik /help.\n";
                    waitEnter();
                }
            } catch (const std::exception& e) {
                std::cout << "[ERROR] " << e.what() << "\n";
                waitEnter();
            }
        }
    }

private:
    Config cfg;
    std::unique_ptr<ThreadPool> pool;

    bool boardLoaded = false;
    int W = 0, H = 0;
    std::vector<char> board;
    std::array<std::vector<uint32_t>, 26> index;
    std::array<uint64_t, 26> letterCount{};
    double loadBoardMs = 0, indexMs = 0;

    bool wordsLoaded = false;
    std::vector<WordEntry> words;
    double loadWordsMs = 0;

    SolveReport last;

    // [I1][I5] Konteks gambar: hanya terisi bila board aktif berasal dari gambar
#if WS_IMAGE_ENABLED
    bool imageActive = false;
    wsimg::ExtractionResult imgRes;
    std::string imgSourcePath;
    std::string imgSolvedPath;
    // [S1] hasil locator cerdas: offset potongan bila papan ditemukan di tile
    int imgCropX = 0, imgCropY = 0;
    std::string imgLocateNote;
#endif

    // [U1] Lobby segar: layar dibersihkan lalu banner dicetak ulang.
    void refreshLobby() { clearScreen(); banner(); }

    // [U1] Semua call site lama waitEnter() tetap valid (kini member).
    void waitEnter(const char* msg = "Tekan ENTER untuk kembali ke lobby...") {
        std::cout << msg << std::flush;
        std::string dummy;
        if (!std::getline(std::cin, dummy)) { std::cout << "\n"; return; }
        refreshLobby();
    }

    // ======================= COMMIT BOARD (bersama) ========================
    // Dipakai jalur teks MAUPUN gambar: bangun indeks lalu commit transaksional.
    bool buildAndCommitBoard(std::vector<char> newBoard, int w, int h,
                             const std::string& label, const std::string& fillLabel,
                             double boardMs) {
        const uint64_t n = newBoard.size();
        auto tIdx = Clock::now();
        std::array<uint64_t, 26> newCounts{};
        for (char ch : newBoard) {
            if (!isUpperAlpha(ch)) {
                std::cout << "[ERROR] Huruf tidak valid pada data papan (harus A-Z).\n";
                return false;
            }
            ++newCounts[(size_t)(ch - 'A')];
        }
        std::array<std::vector<uint32_t>, 26> newIndex;
        for (int a = 0; a < 26; ++a) newIndex[a].reserve((size_t)newCounts[a]);
        const uint32_t cells = (uint32_t)n;
        for (uint32_t p = 0; p < cells; ++p)
            newIndex[(size_t)(newBoard[p] - 'A')].push_back(p);
        double idxMs = msSince(tIdx);

        // ---- COMMIT (satu-satunya titik perubahan data aktif) ----
        board       = std::move(newBoard);
        index       = std::move(newIndex);
        letterCount = newCounts;
        W = w; H = h;
        loadBoardMs = boardMs; indexMs = idxMs;
        boardLoaded = true;
        last = SolveReport{};

        std::cout << "[OK] Board " << W << " x " << H << " (" << n << " huruf) dari " << label
                  << " | fill=" << fillLabel
                  << " | load " << std::fixed << std::setprecision(3) << loadBoardMs
                  << " ms | index " << indexMs << " ms\n";
        if (wordsLoaded) warnTooLong();
        return true;
    }

    // ======================= INPUT: BOARD TEKS [SPEC 3.1] ==================
    bool loadBoardFile(const std::string& path, int argW, int argH) {
        bool ok = tryLoadBoard(path, argW, argH);
        if (ok) {
#if WS_IMAGE_ENABLED
            imageActive = false;            // board teks: tidak ada gambar jawaban
            imgRes = wsimg::ExtractionResult{};
            imgSourcePath.clear();
            imgSolvedPath.clear();
            imgCropX = imgCropY = 0;
            imgLocateNote.clear();
#endif
        } else {
            if (boardLoaded)
                std::cout << "[INFO] Load gagal -> board LAMA tetap aktif ("
                          << W << " x " << H << ", " << board.size()
                          << " sel). Tidak ada data yang diubah.\n";
            else
                std::cout << "[INFO] Load gagal -> tidak ada board aktif.\n";
            waitEnter();
        }
        return ok;
    }

    bool tryLoadBoard(const std::string& path, int argW, int argH) {
        auto t0 = Clock::now();
        std::string content, err;
        if (!readWholeFile(path, content, err, Config::MAX_BOARD_FILE_BYTES)) {
            std::cout << "[ERROR] " << err << "\n"; return false;
        }
        std::vector<char> raw;
        raw.reserve((size_t)std::min<uint64_t>(content.size(), Config::MAX_CELLS + 1));
        uint64_t invalid = 0;
        std::string firstInvalid;
        size_t i0 = hasUTF8BOM(content) ? 3 : 0;
        for (size_t i = i0; i < content.size(); ++i) {
            char ch = content[i];
            if (ch >= 'A' && ch <= 'Z')      raw.push_back(ch);
            else if (ch >= 'a' && ch <= 'z') raw.push_back(char(ch - 'a' + 'A'));
            else if (isSpaceASCII(ch))       continue;
            else {
                ++invalid;
                if (firstInvalid.empty()) {
                    std::ostringstream os;
                    os << "offset " << i << " byte 0x" << std::hex << std::setw(2)
                       << std::setfill('0') << (unsigned)(unsigned char)ch;
                    firstInvalid = os.str();
                }
                continue;
            }
            if (raw.size() > Config::MAX_CELLS) {
                std::cout << "[ERROR] Jumlah huruf melebihi MAX_CELLS=" << Config::MAX_CELLS
                          << " saat ekstraksi; pembacaan dihentikan lebih awal.\n";
                return false;
            }
        }
        if (invalid > 0) {
            if (cfg.strict) {
                std::cout << "[ERROR] " << invalid << " karakter nonhuruf ditemukan (contoh: "
                          << firstInvalid << "). Load dibatalkan.\n"
                          << "        Gunakan /strict off untuk mengabaikan dengan laporan.\n";
                return false;
            }
            std::cout << "[WARN] " << invalid << " karakter nonhuruf diabaikan (strict=off, contoh: "
                      << firstInvalid << ").\n";
        }
        std::string().swap(content);

        const uint64_t n = raw.size();
        if (n == 0) { std::cout << "[ERROR] File kosong / tidak mengandung huruf: " << path << "\n"; return false; }
        if (n > Config::MAX_CELLS) {
            std::cout << "[ERROR] " << n << " huruf melebihi batas konfigurasi MAX_CELLS="
                      << Config::MAX_CELLS << ".\n";
            return false;
        }

        int w = 0, h = 0;
        if (argW > 0 && argH > 0)                  { w = argW; h = argH; }
        else if (cfg.width > 0 && cfg.height > 0)  { w = cfg.width; h = cfg.height; }
        else {
            uint64_t s = (uint64_t)std::llround(std::sqrt((double)n));
            while (s > 0 && s * s > n) --s;
            while ((s + 1) * (s + 1) <= n) ++s;
            if (s * s != n) {
                std::cout << "[ERROR] " << n << " huruf bukan kuadrat sempurna -> tidak bisa auto-square.\n"
                          << "        Tentukan dimensi: /load " << path << " W H  atau /dim W H.\n";
                return false;
            }
            w = h = (int)s;
        }
        if (w < 1 || h < 1 || (uint64_t)w * (uint64_t)h != n) {
            std::cout << "[ERROR] Jumlah huruf (" << n << ") != WIDTH x HEIGHT ("
                      << w << " x " << h << " = " << (uint64_t)w * (uint64_t)h << ").\n";
            return false;
        }

        std::vector<char> newBoard;
        if (cfg.colMajor) {
            newBoard.assign((size_t)n, '\0');
            uint64_t k = 0;
            for (int c = 0; c < w; ++c)
                for (int r = 0; r < h; ++r)
                    newBoard[(size_t)r * w + c] = raw[(size_t)k++];
        } else {
            newBoard.swap(raw);
        }
        double boardMs = msSince(t0);
        return buildAndCommitBoard(std::move(newBoard), w, h, path,
                                   cfg.colMajor ? "column-major" : "row-major", boardMs);
    }

#if WS_IMAGE_ENABLED
    // [S1] Satu percobaan ekstraksi + animasi titik berjalan.
    bool extractAnimated(const std::string& file, const wsimg::ExtractionConfig& ec,
                         wsimg::ExtractionResult& out, std::string& why) {
        std::atomic<bool> done{false};
        std::exception_ptr werr;
        std::thread th([&]() {
            try { out = wsimg::extractWordSearchImage(file, ec); }
            catch (...) { werr = std::current_exception(); }
            done.store(true, std::memory_order_release);
        });
        while (!done.load(std::memory_order_acquire)) {
            std::cout << "." << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
        }
        th.join();
        if (werr) {
            std::string what = "exception tidak diketahui";
            try { std::rethrow_exception(werr); }
            catch (const std::exception& e) { what = e.what(); }
            catch (...) {}
            why = "mesin ekstraksi gagal berjalan: " + what;
            return false;
        }
        if (!out.success) {
            why = out.failedStage.empty() ? std::string("gagal") : out.failedStage;
            if (out.uncertainCount > 0)
                why += " (sel ragu " + std::to_string(out.uncertainCount) + "/" +
                       std::to_string(out.cellCount) + ")";
            return false;
        }
        why.clear();
        return true;
    }
    // [S3] KISI HURUF: papan dicari dari susunan huruf, bukan kontur terbesar.
    struct LetterLattice {
        int rows = 0, cols = 0, filled = 0;
        double cellW = 0, cellH = 0, sc = 1.0;
        double x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // koordinat citra ANALISIS
    };

    static void rectOfContour(const std::vector<cv::Point>& c, cv::Rect& out) {
        int x0 = c[0].x, x1 = c[0].x, y0 = c[0].y, y1 = c[0].y;
        for (const auto& p : c) {
            x0 = std::min(x0, p.x); x1 = std::max(x1, p.x);
            y0 = std::min(y0, p.y); y1 = std::max(y1, p.y);
        }
        out = cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    }
    static std::vector<double> clusterVals(std::vector<double> v, double tol) {
        std::sort(v.begin(), v.end());
        std::vector<double> means, cur;
        for (double x : v) {
            if (cur.empty() || x - cur.back() <= tol) cur.push_back(x);
            else { means.push_back(std::accumulate(cur.begin(), cur.end(), 0.0) / cur.size());
                   cur.clear(); cur.push_back(x); }
        }
        if (!cur.empty()) means.push_back(std::accumulate(cur.begin(), cur.end(), 0.0) / cur.size());
        return means;
    }
    // [S5] Rantai teratur terpanjang: SETIAP jarak antar-cluster dicoba sebagai
    // kandidat pitch (bukan hanya median). Ini wajib bila cluster baris/kolom
    // bercampur dua pitch berbeda (papan vs daftar kata) — median jatuh di
    // antara keduanya dan rantai papan tak pernah ketemu.
    static bool trimRegular(std::vector<double>& p, double tolRatio) {
        if (p.size() < 4) return false;
        std::vector<double> d;
        for (size_t i = 1; i < p.size(); ++i) d.push_back(p[i] - p[i - 1]);
        size_t bestStart = 0, bestCount = 0;
        for (size_t k = 0; k < d.size(); ++k) {
            const double sp = d[k];
            if (sp <= 0) continue;
            const double lo = sp * (1 - tolRatio), hi = sp * (1 + tolRatio);
            size_t start = 0, run = 0;
            for (size_t i = 0; i < d.size(); ++i) {
                if (d[i] >= lo && d[i] <= hi) {
                    ++run;
                    if (run > bestCount) { bestCount = run; bestStart = start; }
                } else { run = 0; start = i + 1; }
            }
        }
        if (bestCount + 1 < 4) return false;
        std::vector<double> q(p.begin() + bestStart, p.begin() + bestStart + bestCount + 1);
        p.swap(q);
        return true;
    }

    bool findLetterLattice(const cv::Mat& bgr, int variant, LetterLattice& out) {
        const int maxSide = 1400;
        const int ms = std::max(bgr.cols, bgr.rows);
        const double sc = ms > maxSide ? (double)maxSide / ms : 1.0;
        cv::Mat a;
        if (sc < 1.0) cv::resize(bgr, a, cv::Size(), sc, sc, cv::INTER_AREA); else a = bgr;
        cv::Mat gray, bin;
        cv::cvtColor(a, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0);
        // [S4] Garis grid abu-abu muda TIDAK boleh jadi ink; kalau ikut, semua
        // huruf menyatu jadi satu blob raksasa dan kisi tak pernah ketemu.
        if (variant == 0)
            cv::threshold(gray, bin, 110, 255, cv::THRESH_BINARY_INV);   // huruf pekat saja
        else if (variant == 1)
            cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        else if (variant == 2)
            cv::adaptiveThreshold(gray, bin, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv::THRESH_BINARY_INV, 31, 12);
        else
            cv::threshold(gray, bin, 110, 255, cv::THRESH_BINARY_INV);
        // [S4] Buang garis panjang (grid, banner, panel) SEBELUM cari huruf.
        // Batang huruf <= ~1/4 dimensi, jadi tidak pernah ikut terbuang.
        if (variant != 3) {
            cv::Mat hor, ver, lines, notLines, clean;
            const int hk = std::max(15, a.cols / 3), vk = std::max(15, a.rows / 3);
            cv::morphologyEx(bin, hor, cv::MORPH_OPEN,
                             cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
            cv::morphologyEx(bin, ver, cv::MORPH_OPEN,
                             cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
            cv::bitwise_or(hor, ver, lines);
            cv::bitwise_not(lines, notLines);
            cv::bitwise_and(bin, notLines, clean);
            bin = clean;
        }

        std::vector<std::vector<cv::Point>> cs;
        cv::findContours(bin, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        struct C { cv::Rect r; double cx, cy; };
        std::vector<C> cand; std::vector<int> hs;
        const double imgA = (double)a.cols * a.rows;
        for (const auto& c : cs) {
            if (c.size() < 4) continue;
            cv::Rect r; rectOfContour(c, r);
            if (r.height < 6 || r.height > a.rows * 0.14) continue;
            if (r.width  < 3 || r.width  > a.cols * 0.14) continue;
            const double asp = r.width / (double)r.height;
            if (asp < 0.15 || asp > 1.8) continue;          // kata lebar tersingkir
            const double area = (double)r.width * r.height;
            if (area < imgA * 2e-6 || area > imgA * 0.02) continue;
            const double ink = (double)cv::countNonZero(bin(r)) / area;
            if (ink < 0.12 || ink > 0.92) continue;
            cand.push_back({r, r.x + r.width * 0.5, r.y + r.height * 0.5});
            hs.push_back(r.height);
        }
        if (cand.size() < 16) { std::cout << "cand=" << cand.size() << " " << std::flush; return false; }
        (void)hs;

        // [S5] Bukan satu modus tinggi: kandidat diurutkan по tinggi lalu
        // dipecah jadi beberapa BUCKET (rasio <=1.18). Tiap bucket diuji dengan
        // beberapa toleransi clustering; kisi dengan sel terisi terbanyak &
        // terluas dipilih. Teks daftar kata / judul / footer masuk bucket lain
        // dan kalah skor, jadi tidak lagi menggagalkan papan.
        std::sort(cand.begin(), cand.end(),
                  [](const C& a, const C& b){ return a.r.height < b.r.height; });

        struct Bucket { size_t lo, hi; };
        std::vector<Bucket> buckets;
        {
            size_t i = 0;
            while (i < cand.size()) {
                size_t j = i;
                while (j < cand.size() && cand[j].r.height <= cand[i].r.height * 1.18) ++j;
                if (j - i >= 16) buckets.push_back({i, j});
                i += (j > i + 1) ? (j - i) / 2 : 1;
            }
        }
        if (buckets.empty()) { std::cout << "bucket=0 " << std::flush; return false; }
        std::sort(buckets.begin(), buckets.end(), [&](const Bucket& a, const Bucket& b){
            return (a.hi - a.lo) > (b.hi - b.lo);
        });
        if (buckets.size() > 8) buckets.resize(8);

        bool got = false;
        int bestFilled = 0; double bestArea = 0;
        for (const auto& bk : buckets) {
            std::vector<C> grp(cand.begin() + bk.lo, cand.begin() + bk.hi);
            const double mh = 0.5 * (grp.front().r.height + grp.back().r.height);
            for (double tolF : {0.45, 0.60, 0.32}) {
                std::vector<double> ys, xs;
                for (const auto& c : grp) { ys.push_back(c.cy); xs.push_back(c.cx); }
                std::vector<double> rowC = clusterVals(ys, mh * tolF);
                std::vector<double> colC = clusterVals(xs, mh * tolF);
                if (!trimRegular(rowC, 0.22) || !trimRegular(colC, 0.22)) continue;
                if (rowC.size() < 4 || colC.size() < 4) continue;
                if (rowC.size() > 60 || colC.size() > 60) continue;
                const double rowSp = (rowC.back() - rowC.front()) / (rowC.size() - 1);
                const double colSp = (colC.back() - colC.front()) / (colC.size() - 1);
                if (rowSp <= 1 || colSp <= 1) continue;
                const double tolR = rowSp * 0.42, tolC = colSp * 0.42;
                std::vector<int> occ(rowC.size() * colC.size(), 0);
                for (const auto& c : grp) {
                    int br = -1, bq = -1; double bd = 1e18;
                    for (size_t r = 0; r < rowC.size(); ++r)
                        for (size_t q = 0; q < colC.size(); ++q) {
                            double dx = c.cx - colC[q], dy = c.cy - rowC[r];
                            if (std::abs(dx) <= tolC && std::abs(dy) <= tolR) {
                                double d = dx * dx + dy * dy;
                                if (d < bd) { bd = d; br = (int)r; bq = (int)q; }
                            }
                        }
                    if (br >= 0) occ[br * colC.size() + bq]++;
                }
                int filled = 0; for (int v : occ) if (v >= 1) ++filled;
                const double grid = (double)rowC.size() * colC.size();
                if (filled < 0.80 * grid) continue;
                const double area = rowSp * colSp * grid;
                if (!got || filled > bestFilled || (filled == bestFilled && area > bestArea)) {
                    got = true; bestFilled = filled; bestArea = area;
                    out.rows = (int)rowC.size(); out.cols = (int)colC.size();
                    out.filled = filled; out.cellW = colSp; out.cellH = rowSp; out.sc = sc;
                    out.x0 = colC.front() - colSp * 0.5; out.x1 = colC.back() + colSp * 0.5;
                    out.y0 = rowC.front() - rowSp * 0.5; out.y1 = rowC.back() + rowSp * 0.5;
                }
            }
        }
        if (!got) {
            std::cout << "kisi tak lolos (bucket=" << buckets.size() << ") " << std::flush;
            return false;
        }
        return true;
    }

    // [S3] Potong TEPAT kotak kisi dari foto asli + paksa dimensi = kisi.
    bool tryLatticeLocate(const std::string& path, const std::string& outDir,
                          wsimg::ExtractionResult& res, std::string& failWhy) {
        cv::Mat full = cv::imread(path, cv::IMREAD_COLOR);
        if (full.empty()) return false;
        const std::string stem = fs::path(path).stem().string();
        const std::string fullCopy = (fs::path(outDir) / (stem + "_original.png")).string();
        cv::imwrite(fullCopy, full);

        for (int variant = 0; variant < 4; ++variant) {
            LetterLattice lat;
            std::cout << "\n       [kisi v" << variant << "] " << std::flush;
            if (!findLetterLattice(full, variant, lat)) { std::cout << "gagal" << std::flush; continue; }
            std::cout << lat.rows << "x" << lat.cols << " (" << lat.filled << " sel)" << std::flush;

            for (double padF : {0.10, 0.25, 0.0}) {
                const double px = lat.cellW * padF, py = lat.cellH * padF;
                int ox  = (int)std::lround(std::max(0.0, (lat.x0 - px) / lat.sc));
                int oy  = (int)std::lround(std::max(0.0, (lat.y0 - py) / lat.sc));
                int ox1 = (int)std::lround(std::min((double)full.cols, (lat.x1 + px) / lat.sc));
                int oy1 = (int)std::lround(std::min((double)full.rows, (lat.y1 + py) / lat.sc));
                int ow = ox1 - ox, oh = oy1 - oy;
                if (ow < 32 || oh < 32) continue;

                const std::string tStem = stem + "_lattice";
                const std::string tmp = (fs::path(outDir) / (tStem + ".png")).string();
                if (!cv::imwrite(tmp, full(cv::Rect(ox, oy, ow, oh)))) continue;

                wsimg::ExtractionConfig ec;
                ec.outputDirectory   = outDir;
                ec.saveDebugImages   = false;
                ec.rowsOverride      = lat.rows;
                ec.colsOverride      = lat.cols;
                ec.gridDetectionMode = wsimg::GridDetectionMode::Manual;
                ec.minBoardAreaRatio = 0.0005;
                ec.preDetectMaxSide  = 2200;
                ec.targetCellPixels  = 180;
                std::cout << "\n       [kisi + pad " << padF << "] " << std::flush;
                wsimg::ExtractionResult r; std::string why;
                bool ok = extractAnimated(tmp, ec, r, why);

                std::error_code rc; fs::remove(tmp, rc);
                if (!ok) {
                    for (const char* suf : {"_original.png", "_rectified.png",
                                            "_enlarged.png", "_extraction.txt"}) {
                        std::error_code e2;
                        fs::remove(fs::path(outDir) / (tStem + suf), e2);
                    }
                    failWhy = why;
                    continue;
                }
                for (auto& c : r.cells)
                    for (auto& p : c.cornersOriginal) { p.x += (float)ox; p.y += (float)oy; }
                for (auto& p : r.boardCornersOriginal) { p.x += (float)ox; p.y += (float)oy; }
                r.originalImagePath = fullCopy;
                imgCropX = ox; imgCropY = oy;
                imgLocateNote = "kisi huruf " + std::to_string(lat.rows) + "x" +
                                std::to_string(lat.cols) + " (" + std::to_string(lat.filled) +
                                " sel terisi); potongan tepat papan offset(" +
                                std::to_string(ox) + "," + std::to_string(oy) + ")";
                res = std::move(r);
                return true;
            }
        }
        return false;
    }
    
    // [S1] Locator papan CERDAS: tidak peduli objek lain di foto, papan boleh
    // kecil / di ujung / di sudut. Yang dicari hanya kotak berisi huruf acak.
    // Tahap A: seluruh gambar, ambang luas makin longgar + resolusi analisis
    //          makin besar (papan kecil tidak hilang saat downscale).
    // Tahap B: potongan bertumpuk 2x2 lalu 3x3 -> papan di sudut jadi dominan
    //          di potongannya. Koordinat sel di-remap ke foto ASLI.
    bool smartLocateImage(const std::string& path, const std::string& outDir,
                          wsimg::ExtractionResult& res, std::string& failWhy) {
        imgCropX = imgCropY = 0;
        imgLocateNote.clear();
        failWhy.clear();

        // [S3] Prioritas utama: kunci kotak papan dari KISI HURUF, lalu potong
        // tepat wilayah itu. Banner judul / panel daftar kata / footer / nomor
        // otomatis tersingkir karena bukan huruf tunggal berjarak teratur.
        if (tryLatticeLocate(path, outDir, res, failWhy)) return true;

        struct Try { double minArea; int side; wsimg::GridDetectionMode mode; const char* label; };
        const Try tries[] = {
            {0.02,   1600, wsimg::GridDetectionMode::Auto,   "seluruh gambar"},
            {0.002,  2400, wsimg::GridDetectionMode::Auto,   "seluruh gambar, ambang longgar"},
            {0.0005, 3200, wsimg::GridDetectionMode::Lines,  "seluruh gambar, paksa garis kotak"},
            {0.0005, 3200, wsimg::GridDetectionMode::Layout, "seluruh gambar, paksa susunan huruf"},
        };
        bool boardLocatedSomewhere = false;
        for (const auto& t : tries) {
            wsimg::ExtractionConfig ec;
            ec.outputDirectory   = outDir;
            ec.saveDebugImages   = true;
            ec.minBoardAreaRatio = t.minArea;
            ec.preDetectMaxSide  = t.side;
            ec.gridDetectionMode = t.mode;
            std::cout << "\n       [" << t.label << "] " << std::flush;
            wsimg::ExtractionResult r;
            std::string why;
            if (extractAnimated(path, ec, r, why)) {
                res = std::move(r);
                imgLocateNote = std::string("papan ditemukan pada ") + t.label;
                return true;
            }
            failWhy = why;
            if (why.rfind("OCR_VALIDATION", 0) == 0) boardLocatedSomewhere = true;
        }

        cv::Mat full = cv::imread(path, cv::IMREAD_COLOR);
        if (full.empty()) { failWhy = "gambar tidak bisa dibaca untuk pemotongan"; return false; }
        const std::string stem = fs::path(path).stem().string();
        const std::string fullCopy = (fs::path(outDir) / (stem + "_original.png")).string();
        cv::imwrite(fullCopy, full);

        for (int g : {2, 3}) {
            // papan sudah pernah ketemu tapi huruf ragu -> masalah kualitas,
            // bukan masalah lokasi; jangan buang waktu memotong lebih halus.
            if (boardLocatedSomewhere && g == 3) break;
            const double frac = (g == 2) ? 0.62 : 0.46;
            const int tw = std::max(64, (int)(full.cols * frac));
            const int th = std::max(64, (int)(full.rows * frac));
            for (int iy = 0; iy < g; ++iy) {
                for (int ix = 0; ix < g; ++ix) {
                    int x0 = (std::max(0, full.cols - tw) * ix) / (g - 1);
                    int y0 = (std::max(0, full.rows - th) * iy) / (g - 1);
                    int ww = std::min(tw, full.cols - x0);
                    int hh = std::min(th, full.rows - y0);
                    if (ww < 64 || hh < 64) continue;
                    const std::string tileStem = stem + "_tile" + std::to_string(g) + "_" +
                                                 std::to_string(iy) + std::to_string(ix);
                    const std::string tmp = (fs::path(outDir) / (tileStem + ".png")).string();
                    if (!cv::imwrite(tmp, full(cv::Rect(x0, y0, ww, hh)))) continue;

                    wsimg::ExtractionConfig ec;
                    ec.outputDirectory   = outDir;
                    ec.saveDebugImages   = false;
                    ec.minBoardAreaRatio = 0.01;
                    ec.preDetectMaxSide  = 1800;
                    std::cout << "\n       [potongan " << g << "x" << g
                              << " @(" << ix << "," << iy << ")] " << std::flush;
                    wsimg::ExtractionResult r;
                    std::string why;
                    bool ok = extractAnimated(tmp, ec, r, why);

                    std::error_code rmec;
                    fs::remove(tmp, rmec);
                    if (!ok) {
                        for (const char* suf : {"_original.png", "_rectified.png",
                                                "_enlarged.png", "_extraction.txt"}) {
                            std::error_code e2;
                            fs::remove(fs::path(outDir) / (tileStem + suf), e2);
                        }
                        failWhy = why;
                        if (why.rfind("OCR_VALIDATION", 0) == 0) boardLocatedSomewhere = true;
                        continue;
                    }
                    // remap ke koordinat FOTO ASLI agar jawaban digambar di foto penuh
                    for (auto& c : r.cells)
                        for (auto& p : c.cornersOriginal) { p.x += (float)x0; p.y += (float)y0; }
                    for (auto& p : r.boardCornersOriginal) { p.x += (float)x0; p.y += (float)y0; }
                    r.originalImagePath = fullCopy;
                    imgCropX = x0; imgCropY = y0;
                    imgLocateNote = "papan ditemukan pada potongan " + std::to_string(g) + "x" +
                                    std::to_string(g) + " offset(" + std::to_string(x0) + "," +
                                    std::to_string(y0) + ") — objek di luar papan diabaikan";
                    res = std::move(r);
                    return true;
                }
            }
        }
        if (failWhy.empty()) failWhy = "tidak ada kotak berisi huruf acak yang dikenali";
        return false;
    }
#endif

    // ======================= INPUT: GAMBAR [I1..I4] ========================
    bool loadImageBoard(const std::string& path) {
#if WS_IMAGE_ENABLED
        auto t0 = Clock::now();
        std::error_code ec;
        if (!fs::exists(path, ec)) {
            std::cout << "[ERROR] File gambar tidak ditemukan: " << path << "\n";
            waitEnter();
            return false;
        }

        // Output extractor diletakkan di folder gambar sumber
        fs::path src(path);
        std::string outDir = src.parent_path().empty() ? std::string(".")
                                                       : src.parent_path().string();
        std::cout << "[LOAD] Mengekstrak gambar menjadi huruf (kiri-atas -> kanan -> bawah)\n"
                  << "       " << path << "\n"
                  << "       mencari kotak papan (objek di luar papan diabaikan)" << std::flush;

        // [S1] Locator cerdas: multi-konfigurasi + potongan bertumpuk.
        wsimg::ExtractionResult res;
        std::string locateWhy;
        bool located = smartLocateImage(path, outDir, res, locateWhy);
        double extractMs = msSince(t0);
        std::cout << "\n       selesai (" << std::fixed << std::setprecision(3) << extractMs << " ms)\n";
        if (!located) {
            std::cout << "[ERROR] Kotak papan huruf tidak ditemukan: " << locateWhy << "\n";
            imageFailNotice();
            return false;
        }

        // [I3] VALIDASI KETAT — data harus bersih & simetris sesuai gambar
        std::string why;
        if (!res.success) {
            why = "ekstraksi gagal pada tahap " +
                  (res.failedStage.empty() ? std::string("(tidak diketahui)") : res.failedStage);
            if (!res.errorMessage.empty()) why += " — " + res.errorMessage;
            if (res.uncertainCount > 0)
                why += " | sel ragu/tidak terbaca: " + std::to_string(res.uncertainCount) +
                       " dari " + std::to_string(res.cellCount);
        } else if (res.dataOrder != "ROW_MAJOR") {
            why = "urutan data bukan ROW_MAJOR";
        } else if (res.rows <= 0 || res.columns <= 0) {
            why = "dimensi papan tidak valid";
        } else if ((uint64_t)res.rows * (uint64_t)res.columns > Config::MAX_CELLS) {
            why = "jumlah sel melebihi MAX_CELLS engine";
        } else if (res.cellCount != res.rows * res.columns) {
            why = "jumlah sel tidak sama dengan rows x cols";
        } else if ((int)res.rawLetters.size() != res.cellCount) {
            why = "jumlah huruf (" + std::to_string(res.rawLetters.size()) +
                  ") tidak sama dengan jumlah kotak (" + std::to_string(res.cellCount) + ")";
        } else if (res.uncertainCount != 0 || res.recognizedCount != res.cellCount) {
            why = "ada kotak yang tidak terbaca bersih (recognized=" +
                  std::to_string(res.recognizedCount) + ", uncertain=" +
                  std::to_string(res.uncertainCount) + ")";
        } else if ((int)res.cells.size() != res.cellCount || (int)res.ocr.size() != res.cellCount) {
            why = "metadata sel tidak lengkap";
        } else {
            for (int i = 0; i < res.cellCount; ++i) {
                char ch = res.rawLetters[(size_t)i];
                if (!isUpperAlpha(ch)) { why = "huruf di luar A-Z pada indeks " + std::to_string(i); break; }
                const auto& g = res.cells[(size_t)i];
                const auto& o = res.ocr[(size_t)i];
                int expect = g.row * res.columns + g.col;
                if (g.index != expect || o.index != expect ||
                    g.row != o.row || g.col != o.col) {
                    why = "urutan sel bukan row-major konsisten pada indeks " + std::to_string(i);
                    break;
                }
                if (!o.isValid || o.isUncertain || o.character != ch) {
                    why = "status OCR sel tidak konsisten pada indeks " + std::to_string(i);
                    break;
                }
            }
        }
        if (why.empty()) {
            std::string verr;
            if (!wsimg::validateExtractionResult(res, verr))
                why = "validasi modul ekstraksi menolak hasil: " + verr;
        }
        if (!why.empty()) {
            std::cout << "[ERROR] Data ekstraksi TIDAK dipakai: " << why << "\n";
            imageFailNotice();
            return false;
        }

        // [I4] Bangun board persis dari huruf hasil ekstraksi (row-major)
        std::vector<char> newBoard(res.rawLetters.begin(), res.rawLetters.end());
        int w = res.columns, h = res.rows;
        if (cfg.width > 0 && cfg.height > 0 && (cfg.width != w || cfg.height != h))
            std::cout << "[INFO] Dimensi gambar (" << w << "x" << h
                      << ") dipakai; /dim " << cfg.width << "x" << cfg.height << " diabaikan.\n";
        if (cfg.colMajor)
            std::cout << "[INFO] Gambar selalu row-major; /fill col diabaikan untuk gambar.\n";

        if (!buildAndCommitBoard(std::move(newBoard), w, h, path, "row-major (gambar)", extractMs)) {
            imageFailNotice();
            return false;
        }

        imageActive   = true;
        imgRes        = std::move(res);
        imgSourcePath = path;
        imgSolvedPath = (fs::path(outDir) / (src.stem().string() + "_solved.png")).string();
        std::cout << "[LOCATE] " << imgLocateNote << "\n";

        std::cout << "[IMAGE] Ekstraksi bersih: " << imgRes.rows << " baris x " << imgRes.columns
                  << " kolom = " << imgRes.cellCount << " huruf, semua terbaca ("
                  << imgRes.recognizedCount << "/" << imgRes.cellCount << ")\n"
                  << "        sumber gambar : " << imgRes.originalImagePath << "\n"
                  << "        papan rectified: " << imgRes.rectifiedImagePath << "\n"
                  << "        papan enlarged : " << imgRes.enlargedImagePath << "\n"
                  << "        laporan        : " << imgRes.extractionTextPath << "\n";

        // Papan hasil ekstraksi ditampilkan di terminal seperti biasa
        std::cout << "\n--- PAPAN HASIL EKSTRAKSI (terminal) ---\n";
        renderBoard(nullptr, autoRows());
        std::cout << "Lanjut: /words <file> lalu /solve."
                  << " Setelah solve, kamu akan ditanya apakah ingin gambar jawaban.\n";
        return true;
#else
        (void)path;
        std::cout << "[ERROR] Dukungan gambar TIDAK aktif pada build ini.\n"
                  << "        Kompilasi ulang dengan extractor + OpenCV + Tesseract:\n"
                  << "        g++ -O3 -std=c++17 -pthread -DWS_WITH_IMAGE \\\n"
                  << "            engine.cpp WordSearchImageExtractor.cpp \\\n"
                  << "            $(pkg-config --cflags --libs opencv5 tesseract lept) -o engine\n";
        waitEnter();
        return false;
#endif
    }

    void imageFailNotice() {
        std::cout << "\n==================== PERHATIAN ====================\n"
                  << " Ekstraksi gambar dihentikan. DATA SAMPAH TIDAK DIPAKAI.\n";
        if (boardLoaded)
            std::cout << " Papan aktif sebelumnya TETAP dipertahankan ("
                      << W << " x " << H << ", " << board.size() << " sel).\n";
        else
            std::cout << " Tidak ada board aktif.\n";
        std::cout << " Perbaiki gambar lalu coba lagi:\n"
                  << "  - pastikan seluruh papan terlihat, tidak terpotong\n"
                  << "  - gambar tidak buram / rusak / terlalu gelap\n"
                  << "  - huruf jelas, cukup besar, dan kontras dengan latar\n"
                  << "  - hindari kemiringan/perspektif ekstrem & pantulan cahaya\n"
                  << "  - bila perlu foto ulang lebih lurus dan lebih terang\n"
                  << "===================================================\n";
        waitEnter();
    }

    // ======================= GAMBAR JAWABAN [I5][I6] =======================
    void offerRenderImage() {
#if WS_IMAGE_ENABLED
        if (!imageActive) return;
        if (!last.valid || !last.complete) return;
        if (last.foundWords == 0) {
            std::cout << "[INFO] Tidak ada kata ditemukan -> gambar jawaban tidak dibuat.\n";
            return;
        }
        std::cout << "\nJadikan gambar jawaban (garis warna pada gambar asli)? y/n: " << std::flush;
        std::string ans;
        if (!std::getline(std::cin, ans)) return;
        auto tk = tokenize(ans);
        if (tk.empty()) { std::cout << "[INFO] Dilewati (tidak ada jawaban).\n"; return; }
        std::string a = lowerStr(tk[0]);
        if (a == "y" || a == "yes" || a == "ya") {
            renderAnswerImage(imgSolvedPath);
        } else {
            std::cout << "[INFO] Dilewati. Hasil solve tetap tampil di terminal."
                         " Gunakan /render bila berubah pikiran.\n";
        }
#endif
    }

#if WS_IMAGE_ENABLED
    // Bangun WordMatch persis dari hasil solve engine, lalu panggil API extractor.
    bool buildWordMatches(std::vector<wsimg::WordMatch>& out, std::string& err) {
        out.clear();
        if (!imageActive) { err = "board aktif bukan berasal dari gambar"; return false; }
        if (!last.valid || !last.complete) { err = "belum ada hasil solve yang lengkap"; return false; }
        if ((int)imgRes.rawLetters.size() != (int)board.size()) {
            err = "ukuran data gambar tidak cocok dengan papan aktif"; return false;
        }
        for (size_t wi = 0; wi < words.size(); ++wi) {
            const std::string& text = words[wi].text;
            const size_t L = text.size();
            for (const Match& m : last.perWord[wi]) {
                if (m.wordId != (uint32_t)wi) continue;
                wsimg::WordMatch wm;
                wm.word      = text;
                wm.startRow  = (int)(m.start / (uint32_t)W);
                wm.startCol  = (int)(m.start % (uint32_t)W);
                wm.endRow    = (int)(m.end / (uint32_t)W);
                wm.endCol    = (int)(m.end % (uint32_t)W);
                wm.direction = DIRS[m.dir].name;
                const int dr = DIRS[m.dir].dr, dc = DIRS[m.dir].dc;
                wm.cellIndices.reserve(L);
                bool ok = true;
                for (size_t k = 0; k < L; ++k) {
                    int rr = wm.startRow + dr * (int)k;
                    int cc = wm.startCol + dc * (int)k;
                    if (rr < 0 || rr >= H || cc < 0 || cc >= W) { ok = false; break; }
                    int idx = rr * W + cc;
                    if (idx < 0 || idx >= (int)board.size()) { ok = false; break; }
                    if (board[(size_t)idx] != text[k]) { ok = false; break; }
                    wm.cellIndices.push_back(idx);
                }
                if (!ok || wm.cellIndices.size() != L) continue;   // jangan kirim data cacat
                out.push_back(std::move(wm));
            }
        }
        if (out.empty()) { err = "tidak ada kemunculan yang bisa digambar"; return false; }
        return true;
    }

    // [S2] Gambar jawaban: SATU garis panjang (kapsul) per kata yang melewati
    // SEMUA huruf kata itu dan memerangkapnya menjadi satu kesatuan.
    // Bukan kotak per huruf. Isi tipis + outline agar huruf asli tetap terbaca.
    bool drawAnswerCapsules(const std::vector<wsimg::WordMatch>& matches,
                            const std::string& outPath) {
        cv::Mat base = cv::imread(imgSourcePath, cv::IMREAD_COLOR);
        if (base.empty()) return false;

        // [FIX] Bounding box dihitung MANUAL dari 4 sudut sel.
        // Tidak memanggil cv::boundingRect (simbolnya tidak tersedia di
        // namespace cv pada build OpenCV ini), sehingga engine tidak
        // bergantung pada API itu sama sekali. Hasilnya identik.
        double sumMin = 0.0; int cnt = 0;
        for (const auto& g : imgRes.cells) {
            float minX = g.cornersOriginal[0].x, maxX = minX;
            float minY = g.cornersOriginal[0].y, maxY = minY;
            for (const auto& p : g.cornersOriginal) {
                minX = std::min(minX, p.x); maxX = std::max(maxX, p.x);
                minY = std::min(minY, p.y); maxY = std::max(maxY, p.y);
            }
            const double bw = (double)(maxX - minX);
            const double bh = (double)(maxY - minY);
            sumMin += std::max(1.0, std::min(bw, bh));
            ++cnt;
        }
        const double cell  = cnt ? sumMin / cnt : 24.0;
        const int radius   = std::max(3, (int)std::lround(cell * 0.44));
        const int outline  = std::max(1, (int)std::lround(cell * 0.07));

        const std::vector<cv::Scalar> palette = {
            {0,0,255},{255,0,0},{0,165,255},{0,200,0},{200,0,200},
            {0,220,220},{255,0,255},{128,0,255},{0,128,255},{255,128,0}
        };
        auto centerOf = [&](int idx) -> cv::Point {
            const auto& c = imgRes.cells[(size_t)idx].cornersOriginal;
            cv::Point2f s(0, 0);
            for (const auto& p : c) s += p;
            s *= 0.25f;
            return cv::Point((int)std::lround(s.x), (int)std::lround(s.y));
        };

        cv::Mat fill = base.clone();
        std::vector<std::vector<cv::Point>> outlines;
        std::vector<cv::Scalar> outlineCols;

        for (size_t w = 0; w < matches.size(); ++w) {
            const auto& m = matches[w];
            if (m.cellIndices.empty()) continue;
            int a0 = m.cellIndices.front(), b0 = m.cellIndices.back();
            if (a0 < 0 || a0 >= (int)imgRes.cells.size()) continue;
            if (b0 < 0 || b0 >= (int)imgRes.cells.size()) continue;
            cv::Point a = centerOf(a0), b = centerOf(b0);
            cv::Scalar col = palette[w % palette.size()];

            // kapsul = garis tebal ujung bulat dari huruf pertama ke terakhir
            cv::Mat mask = cv::Mat::zeros(base.size(), CV_8UC1);
            cv::line(mask, a, b, cv::Scalar(255), radius * 2, cv::LINE_AA);
            cv::circle(mask, a, radius, cv::Scalar(255), -1, cv::LINE_AA);
            cv::circle(mask, b, radius, cv::Scalar(255), -1, cv::LINE_AA);

            cv::Mat solid(base.size(), base.type(), col);
            solid.copyTo(fill, mask);

            std::vector<std::vector<cv::Point>> cs;
            cv::findContours(mask, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            for (auto& c : cs) { outlines.push_back(std::move(c)); outlineCols.push_back(col); }
        }
        cv::addWeighted(fill, 0.30, base, 0.70, 0.0, base);
        for (size_t i = 0; i < outlines.size(); ++i) {
            std::vector<std::vector<cv::Point>> one{outlines[i]};
            cv::drawContours(base, one, -1, outlineCols[i], outline, cv::LINE_AA);
        }
        for (size_t w = 0; w < matches.size(); ++w) {
            const auto& m = matches[w];
            if (m.cellIndices.empty()) continue;
            int a0 = m.cellIndices.front();
            if (a0 < 0 || a0 >= (int)imgRes.cells.size()) continue;
            cv::Point a = centerOf(a0);
            cv::Scalar col = palette[w % palette.size()];
            double fsc = std::max(0.35, std::min(1.2, cell / 60.0));
            cv::putText(base, m.word, cv::Point(a.x - radius, std::max(12, a.y - radius - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, fsc, col, std::max(1, outline), cv::LINE_AA);
        }
        return cv::imwrite(outPath, base);
    }

    void renderAnswerImage(const std::string& outPath) {
        std::vector<wsimg::WordMatch> matches;
        std::string err;
        if (!buildWordMatches(matches, err)) {
            std::cout << "[ERROR] Gambar jawaban tidak dibuat: " << err << "\n";
            return;
        }
        std::cout << "[RENDER] Menggambar " << matches.size() << " kemunculan kata pada gambar asli"
                  << std::flush;
        std::atomic<bool> done{false};
        bool ok = false;
        std::exception_ptr workerErr;
        std::thread worker([&]() {
            try { ok = drawAnswerCapsules(matches, outPath); }
            catch (...) { workerErr = std::current_exception(); }
            done.store(true, std::memory_order_release);
        });
        while (!done.load(std::memory_order_acquire)) {
            std::cout << "." << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
        }
        worker.join();
        std::cout << "\n";
        if (workerErr) {
            std::string what = "exception tidak diketahui";
            try { std::rethrow_exception(workerErr); }
            catch (const std::exception& e) { what = e.what(); }
            catch (...) {}
            std::cout << "[ERROR] Render gambar jawaban gagal: " << what << "\n";
            return;
        }
        if (!ok) {
            std::cout << "[ERROR] Render gambar jawaban ditolak modul ekstraksi"
                         " (data kata/koordinat tidak lolos validasi).\n";
            return;
        }
        imgSolvedPath = outPath;
        std::cout << "[OK] Gambar jawaban disimpan: " << outPath << "\n"
                  << "     Setiap kata ditandai SATU garis panjang (kapsul) berwarna yang melewati\n"
                  << "     seluruh hurufnya dan memerangkapnya jadi satu kata; huruf asli tetap terlihat.\n";
    }
#endif

    void cmdRender(const std::vector<std::string>& t) {
#if WS_IMAGE_ENABLED
        if (!imageActive) {
            std::cout << "[ERROR] Board aktif bukan dari gambar. /load <gambar.jpg/png> dulu.\n";
            return;
        }
        if (!last.valid || !last.complete) {
            std::cout << "[ERROR] Belum ada hasil solve lengkap. Jalankan /solve dulu.\n";
            return;
        }
        std::string out = imgSolvedPath;
        if (t.size() > 1) out = t[1];
        renderAnswerImage(out);
#else
        (void)t;
        std::cout << "[ERROR] Dukungan gambar tidak aktif pada build ini (-DWS_WITH_IMAGE).\n";
#endif
    }

    // ======================= INPUT: WORDS [SPEC 3.2] =======================
    bool loadWordsFile(const std::string& path) {
        bool ok = tryLoadWords(path);
        if (!ok) {
            if (wordsLoaded)
                std::cout << "[INFO] Load gagal -> daftar kata LAMA tetap aktif ("
                          << words.size() << " kata). Tidak ada data yang diubah.\n";
            else
                std::cout << "[INFO] Load gagal -> tidak ada daftar kata aktif.\n";
        }
        return ok;
    }

    bool tryLoadWords(const std::string& path) {
        auto t0 = Clock::now();
        std::string content, err;
        if (!readWholeFile(path, content, err, Config::MAX_WORD_FILE_BYTES)) {
            std::cout << "[ERROR] " << err << "\n"; return false;
        }
        if (hasUTF8BOM(content)) content.erase(0, 3);

        std::vector<WordEntry> newWords;
        std::unordered_set<std::string> seen;
        size_t blanks = 0, dups = 0, rejected = 0, lenRejected = 0, maxLen = 0, ln = 0;
        std::vector<size_t> badLines;
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            ++ln;
            size_t b = line.find_first_not_of(" \t\r");
            if (b == std::string::npos) { ++blanks; continue; }
            size_t e = line.find_last_not_of(" \t\r");
            std::string w = line.substr(b, e - b + 1);
            for (char& ch : w) ch = toUpperASCII(ch);
            if (w.size() > Config::MAX_WORD_LEN) {
                ++lenRejected;
                if (badLines.size() < 5) badLines.push_back(ln);
                continue;
            }
            bool ok = true;
            for (char ch : w) if (!isUpperAlpha(ch)) { ok = false; break; }
            if (!ok) {
                ++rejected;
                if (badLines.size() < 5) badLines.push_back(ln);
                continue;
            }
            if (seen.count(w)) { ++dups; continue; }
            if (newWords.size() >= Config::MAX_WORDS) {
                std::cout << "[ERROR] Jumlah kata unik melebihi MAX_WORDS=" << Config::MAX_WORDS
                          << ". Load dibatalkan (batas keamanan input).\n";
                return false;
            }
            seen.insert(w);
            maxLen = std::max(maxLen, w.size());
            newWords.push_back({std::move(w)});
        }
        if (cfg.strict && (rejected > 0 || lenRejected > 0)) {
            std::cout << "[ERROR] " << rejected << " baris karakter tak didukung, "
                      << lenRejected << " baris melebihi MAX_WORD_LEN=" << Config::MAX_WORD_LEN
                      << " (baris: ";
            for (size_t x : badLines) std::cout << x << " ";
            std::cout << "). Load dibatalkan. /strict off untuk melewati dengan laporan.\n";
            return false;
        }
        if (newWords.empty()) { std::cout << "[ERROR] Tidak ada kata valid di " << path << "\n"; return false; }

        words = std::move(newWords);
        wordsLoaded = true;
        loadWordsMs = msSince(t0);
        last = SolveReport{};

        std::cout << "[OK] " << words.size() << " kata unik dari " << path
                  << " | duplikat=" << dups << " ditolak=" << rejected
                  << " panjang-ditolak=" << lenRejected
                  << " baris-kosong=" << blanks << " maxlen=" << maxLen
                  << " | " << std::fixed << std::setprecision(3) << loadWordsMs << " ms\n";
        if (boardLoaded) warnTooLong();
        return true;
    }

    void warnTooLong() {
        const int maxDim = std::max(W, H);
        size_t tl = 0;
        for (auto& w : words) if ((int)w.text.size() > maxDim) ++tl;
        if (tl) std::cout << "[WARN] " << tl << " kata lebih panjang dari max(W,H)="
                          << maxDim << " -> akan dilaporkan NOT FOUND (TOO LONG).\n";
    }

    // ======================= CORE SEARCH [SPEC 5-8] ========================
    // TIDAK DIUBAH. eq==nullptr -> loop strided generic (scalar).
    void processRange(const std::vector<uint32_t>& cands, uint64_t b, uint64_t e,
                      const char* w, size_t L, uint32_t wordId, uint32_t wid,
                      WorkerResult& wr, bool direct, EqualFn eq, const char* rev) {
        const char* B = board.data();
        const int Wl = W, Hl = H;
        const int last = (int)L - 1;
        wr.candidates += (e - b);

        if (L == 1) {
            for (uint64_t k = b; k < e; ++k) {
                uint32_t pos = cands[k];
                if (direct) { ++wr.comparisons; if (B[pos] != w[0]) continue; }
                wr.matches.push_back(Match{wordId, pos, pos, 0, wid});
            }
            return;
        }
        for (uint64_t k = b; k < e; ++k) {
            const uint32_t pos = cands[k];
            if (direct) { ++wr.comparisons; if (B[pos] != w[0]) continue; }
            const int r = (int)(pos / (uint32_t)Wl);
            const int c = (int)(pos % (uint32_t)Wl);

            for (int d = 0; d < 8; ++d) {
                const int dr = DIRS[d].dr, dc = DIRS[d].dc;
                const int er = r + dr * last, ec = c + dc * last;
                if ((unsigned)er >= (unsigned)Hl || (unsigned)ec >= (unsigned)Wl) continue;

                bool ok;
                if (eq && (d == 0 || d == 1)) {
                    if (d == 0) ok = eq(B + pos + 1, w + 1, L - 1, wr.comparisons);
                    else        ok = eq(B + (pos - (uint32_t)last), rev, L - 1, wr.comparisons);
                } else {
                    const int step = dr * Wl + dc;
                    uint32_t p = pos;
                    ok = true;
                    for (size_t i = 1; i < L; ++i) {
                        p = (uint32_t)((int)p + step);
                        ++wr.comparisons;
                        if (B[p] != w[i]) { ok = false; break; }
                    }
                }
                if (ok)
                    wr.matches.push_back(Match{wordId, pos, (uint32_t)(er * Wl + ec), (uint8_t)d, wid});
            }
        }
    }

    SolveReport runSearch(SearchMode mode, int threads, SimdMode simdMode,
                          uint64_t chunkOverride = 0) {
        SolveReport rep;
        rep.valid = true; rep.complete = true;
        rep.mode = mode;
        rep.simdPath = resolveSimd(simdMode);
        rep.chunkOverride = chunkOverride;
        if (mode == SearchMode::DirectSerial || mode == SearchMode::IndexedSerial) threads = 1;
        threads = std::max(1, std::min(threads, (int)pool->size()));
        threads = std::min(threads, Config::MAX_THREADS);
        rep.workersRequested = threads;

        const uint32_t cells = (uint32_t)board.size();
        const int maxDim = std::max(W, H);
        rep.perWord.resize(words.size());
        rep.workerTotals.assign((size_t)threads, WorkerStats{});
        auto tTotal = Clock::now();

        std::vector<WorkerResult> local((size_t)threads);
        std::vector<uint32_t> directCells;
        if (mode == SearchMode::DirectSerial) {
            directCells.resize(cells);
            std::iota(directCells.begin(), directCells.end(), 0u);
        }

        std::vector<uint32_t> order(words.size());
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return words[a].text.size() < words[b].text.size();
        });

        std::string revBuf;

        for (uint32_t wi : order) {
            const std::string& w = words[wi].text;
            const size_t L = w.size();
            if ((int)L > maxDim) { ++rep.tooLongWords; continue; }

            auto tC = Clock::now();
            const std::vector<uint32_t>* cands =
                (mode == SearchMode::DirectSerial) ? &directCells
                                                   : &index[(size_t)(w[0] - 'A')];
            const uint64_t C = cands->size();
            rep.collectMs += msSince(tC);
            rep.totalCandidates += C;
            if (C == 0) continue;

            int n = 1;
            if (mode == SearchMode::IndexedStatic || mode == SearchMode::IndexedDynamic) {
                const uint64_t ops = C * 8ull * (uint64_t)L;
                if (ops >= Config::PAR_MIN_OPS) {
                    uint64_t byCand = (C + Config::PAR_MIN_CAND_PER_WORKER - 1)
                                      / Config::PAR_MIN_CAND_PER_WORKER;
                    n = (int)std::min<uint64_t>((uint64_t)threads, std::max<uint64_t>(1, byCand));
                }
            }
            rep.workersMaxUsed = std::max(rep.workersMaxUsed, n);
            for (int k = 0; k < n; ++k) local[k].reset();

            const bool dynamic = (mode == SearchMode::IndexedDynamic);
            const bool direct  = (mode == SearchMode::DirectSerial);
            const bool useSimd = (rep.simdPath != SimdPath::Scalar) && L >= 17;
            EqualFn eq = useSimd ? pickEqual(rep.simdPath) : nullptr;
            if (eq) revBuf.assign(w.rbegin(), w.rend());
            const char* revPtr = eq ? revBuf.data() : nullptr;
            const char* wp = w.data();

            std::atomic<uint64_t> nextChunk{0};
            uint64_t chunk;
            if (chunkOverride) chunk = chunkOverride;
            else {
                chunk = std::max<uint64_t>(1, C / ((uint64_t)n * 8ull));
                chunk = std::min<uint64_t>(chunk, 4096ull);
            }

            auto fn = [&](size_t wid) {
                WorkerResult& wr = local[wid];
                for (;;) {
                    uint64_t b, e;
                    if (dynamic) {
                        uint64_t ci = nextChunk.fetch_add(1, std::memory_order_relaxed);
                        b = ci * chunk;
                        if (b >= C) break;
                        e = std::min<uint64_t>(b + chunk, C);
                    } else {
                        b = C * (uint64_t)wid / (uint64_t)n;
                        e = C * ((uint64_t)wid + 1) / (uint64_t)n;
                    }
                    if (b < e)
                        processRange(*cands, b, e, wp, L, wi, (uint32_t)wid, wr, direct, eq, revPtr);
                    if (!dynamic) break;
                }
            };

            auto tS = Clock::now();
            bool ok = pool->run((size_t)n, fn);
            rep.searchMs += msSince(tS);

            if (!ok) {
                rep.complete = false;
                rep.error = "worker exception";
                if (auto ep = pool->firstError()) {
                    try { std::rethrow_exception(ep); }
                    catch (const std::exception& ex) { rep.error = ex.what(); }
                    catch (...) {}
                }
                rep.totalMs = msSince(tTotal);
                return rep;
            }

            auto tA = Clock::now();
            for (int k = 0; k < n; ++k) {
                const WorkerResult& wr = local[k];
                rep.workerTotals[k].candidates  += wr.candidates;
                rep.workerTotals[k].comparisons += wr.comparisons;
                rep.workerTotals[k].matches     += wr.matches.size();
                rep.totalComparisons += wr.comparisons;
                rep.perWord[wi].insert(rep.perWord[wi].end(), wr.matches.begin(), wr.matches.end());
            }
            rep.aggregateMs += msSince(tA);
        }

        auto tM = Clock::now();
        rep.mask.assign(cells, 0);
        for (size_t wi = 0; wi < words.size(); ++wi) {
            const size_t L = words[wi].text.size();
            for (const Match& m : rep.perWord[wi]) {
                const int step = DIRS[m.dir].dr * W + DIRS[m.dir].dc;
                uint32_t p = m.start;
                for (size_t i = 0; i < L; ++i) { rep.mask[p] = 1; p = (uint32_t)((int)p + step); }
            }
        }
        rep.aggregateMs += msSince(tM);

        for (size_t wi = 0; wi < words.size(); ++wi) {
            if (rep.perWord[wi].empty()) ++rep.notFoundWords;
            else { ++rep.foundWords; rep.totalMatches += rep.perWord[wi].size(); }
        }
        rep.totalMs = msSince(tTotal);
        rep.loadBoardMs = loadBoardMs; rep.indexMs = indexMs; rep.loadWordsMs = loadWordsMs;
        return rep;
    }

    // ======================= OUTPUT [SPEC 4.4, 11] =========================
    int autoRows() const { return (uint64_t)W * H <= 10000 ? H : std::min(H, 24); }

    void renderBoard(const std::vector<uint8_t>* mask, int maxRows) {
        std::string line;
        line.reserve((size_t)W * 2);
        for (int r = 0; r < maxRows && r < H; ++r) {
            line.clear();
            for (int c = 0; c < W; ++c) {
                size_t idx = (size_t)r * W + c;
                char ch = (mask && !(*mask)[idx]) ? '.' : board[idx];
                line += ch; line += ' ';
            }
            std::cout << line << '\n';
        }
        if (maxRows < H)
            std::cout << "... (" << (H - maxRows) << " baris disembunyikan; /board full"
                      << " atau /result full, atau /save <file>)\n";
    }

    void printReport(const SolveReport& r) {
        const int maxDim = std::max(W, H);
        std::cout << "\n===================== SEARCH REPORT =====================\n";
        std::cout << "Mode                  : " << modeName(r.mode) << "\n";
        std::cout << "SIMD path             : " << simdPathName(r.simdPath)
                  << (r.simdPath == SimdPath::Scalar ? " (8 arah scalar)"
                                                     : " (horizontal, kata >= 17)") << "\n";
        std::cout << "Dynamic chunk         : ";
        if (r.chunkOverride) std::cout << r.chunkOverride << " (override)\n";
        else                 std::cout << "auto (C/(n*8), cap 4096)\n";
        std::cout << "Board                 : " << W << " x " << H << " (" << board.size() << " sel)";
#if WS_IMAGE_ENABLED
        if (imageActive) std::cout << " [sumber: GAMBAR " << imgSourcePath << "]";
#endif
        std::cout << "\n";
        std::cout << "Total kata            : " << words.size() << "\n";
        if (!r.complete) {
            std::cout << "[ERROR] Pencarian TIDAK lengkap: " << r.error << "\n"
                      << "        Hasil parsial TIDAK ditampilkan sebagai laporan lengkap.\n";
            return;
        }
        std::cout << "Kata ditemukan        : " << r.foundWords << "\n";
        std::cout << "Kata tidak ditemukan  : " << r.notFoundWords
                  << " (termasuk " << r.tooLongWords << " TOO LONG)\n";
        std::cout << "Total kemunculan      : " << r.totalMatches << "\n";
        std::cout << "Kandidat posisi       : " << r.totalCandidates << "\n";
        std::cout << "Pemeriksaan karakter  : " << r.totalComparisons << "\n";
        std::cout << "Worker diminta        : " << r.workersRequested
                  << " | maks dipakai/kata: " << r.workersMaxUsed << " (adaptive)\n";
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Board extraction      : " << r.loadBoardMs  << " ms\n";
        std::cout << "Index construction    : " << r.indexMs      << " ms\n";
        std::cout << "Word list loading     : " << r.loadWordsMs  << " ms\n";
        std::cout << "Candidate collection  : " << r.collectMs    << " ms\n";
        std::cout << "Parallel search       : " << r.searchMs     << " ms\n";
        std::cout << "Result aggregation    : " << r.aggregateMs  << " ms\n";
        std::cout << "Total solve           : " << r.totalMs      << " ms\n";
        uint64_t pk = 0, cu = 0; procRSS(pk, cu);
        std::cout << "Process Peak RSS      : ";
        if (pk) std::cout << pk << " KB (VmHWM: maksimum sepanjang proses)\n";
        else    std::cout << "n/a (Linux: VmHWM)\n";
        std::cout << "Current RSS           : ";
        if (cu) std::cout << cu << " KB (VmRSS saat laporan)\n";
        else    std::cout << "n/a (Linux: VmRSS)\n";

        std::cout << "\n--- DETAIL KATA (koordinat 0-based: row, col) ---\n";
        for (size_t wi = 0; wi < words.size(); ++wi) {
            const auto& occ = r.perWord[wi];
            std::cout << "[" << std::setw(4) << wi << "] " << words[wi].text << " : ";
            if (occ.empty()) {
                std::cout << "NOT FOUND";
                if ((int)words[wi].text.size() > maxDim) std::cout << " (TOO LONG)";
                std::cout << "\n";
            } else {
                std::cout << "FOUND (" << occ.size() << " kemunculan)\n";
                size_t no = 0;
                for (const Match& m : occ) {
                    int sr = (int)(m.start / (uint32_t)W), sc = (int)(m.start % (uint32_t)W);
                    int er = (int)(m.end   / (uint32_t)W), ec = (int)(m.end   % (uint32_t)W);
                    std::cout << "    #" << ++no
                              << " START(" << sr << "," << sc << ")"
                              << " END(" << er << "," << ec << ")"
                              << " DIR " << DIRS[m.dir].name
                              << " LEN " << words[wi].text.size()
                              << " WORKER " << m.worker << "\n";
                }
            }
        }

        std::cout << "\n--- WORKER UTILIZATION ---\n";
        std::cout << "WID   CANDIDATES   COMPARISONS   MATCHES   SHARE%\n";
        for (int k = 0; k < r.workersRequested; ++k) {
            const auto& s = r.workerTotals[k];
            double share = r.totalCandidates ? 100.0 * (double)s.candidates / (double)r.totalCandidates : 0.0;
            std::cout << std::setw(3) << k
                      << std::setw(13) << s.candidates
                      << std::setw(14) << s.comparisons
                      << std::setw(10) << s.matches
                      << std::setw(9) << std::setprecision(1) << share << "\n";
        }
        std::cout << std::setprecision(3);

        std::cout << "\n--- RESULT BOARD ---\n";
        renderBoard(&r.mask, autoRows());
        std::cout << "==========================================================\n";
    }

    // ======================= BENCHMARK [SPEC 13] ===========================
    static std::vector<uint64_t> signature(const SolveReport& r) {
        std::vector<uint64_t> sig;
        for (const auto& v : r.perWord)
            for (const Match& m : v)
                sig.push_back(((uint64_t)m.wordId << 32) | ((uint64_t)m.start << 3) | m.dir);
        std::sort(sig.begin(), sig.end());
        return sig;
    }

    struct MeasureResult {
        bool complete = false, consistent = true;
        double tMin = 0, tAvg = 0, tMed = 0;
        uint64_t candidates = 0, comparisons = 0, matches = 0;
        int workers = 0;
    };

    MeasureResult measure(SearchMode mode, int threads, SimdMode sm, uint64_t chunk,
                          int runs, std::vector<uint64_t>& refSig, bool& haveRef) {
        MeasureResult mr;
        std::vector<uint64_t> baseSig;
        {
            SolveReport warm = runSearch(mode, threads, sm, chunk);
            if (!warm.complete) return mr;
            baseSig = signature(warm);
            if (!haveRef) { refSig = baseSig; haveRef = true; }
            else if (baseSig != refSig) mr.consistent = false;
        }
        std::vector<double> times;
        times.reserve((size_t)runs);
        for (int it = 0; it < runs; ++it) {
            SolveReport rep = runSearch(mode, threads, sm, chunk);
            if (!rep.complete) { mr.consistent = false; return mr; }
            times.push_back(rep.totalMs);
            auto sig = signature(rep);
            if (sig != baseSig || sig != refSig) mr.consistent = false;
            mr.candidates  = rep.totalCandidates;
            mr.comparisons = rep.totalComparisons;
            mr.matches     = rep.totalMatches;
            mr.workers     = rep.workersMaxUsed;
        }
        mr.complete = true;
        std::sort(times.begin(), times.end());
        mr.tMin = times.front();
        size_t m = times.size();
        mr.tMed = (m % 2) ? times[m / 2] : (times[m / 2 - 1] + times[m / 2]) * 0.5;
        mr.tAvg = std::accumulate(times.begin(), times.end(), 0.0) / (double)m;
        return mr;
    }

    static int parseRuns(const std::vector<std::string>& t, const char* usage) {
        long long runs = 3;
        if (t.size() > 1 && (!parseInt(t[1], runs) || runs < 1 || runs > 20)) {
            std::cout << usage; return -1;
        }
        return (int)runs;
    }

    void cmdBench(const std::vector<std::string>& t) {
        if (!ready()) return;
        int runs = parseRuns(t, "[ERROR] Usage: /bench [runs 1..20]\n");
        if (runs < 0) return;

        struct Row { const char* name; SearchMode mode; int workers; SimdMode simd; };
        std::vector<Row> rows = {
            {"DIRECT SERIAL",       SearchMode::DirectSerial,   1,           SimdMode::Off},
            {"INDEXED SERIAL",      SearchMode::IndexedSerial,  1,           SimdMode::Off},
            {"INDEXED PAR STATIC",  SearchMode::IndexedStatic,  cfg.threads, SimdMode::Off},
            {"INDEXED PAR DYNAMIC", SearchMode::IndexedDynamic, cfg.threads, SimdMode::Off},
        };
        if (SSE2_COMPILED) {
            rows.push_back({"INDEXED SERIAL +SSE2",  SearchMode::IndexedSerial,  1,           SimdMode::SSE2});
            rows.push_back({"INDEXED PAR DYN +SSE2", SearchMode::IndexedDynamic, cfg.threads, SimdMode::SSE2});
        }
        if (AVX2_USABLE) {
            rows.push_back({"INDEXED SERIAL +AVX2",  SearchMode::IndexedSerial,  1,           SimdMode::AVX2});
            rows.push_back({"INDEXED PAR DYN +AVX2", SearchMode::IndexedDynamic, cfg.threads, SimdMode::AVX2});
        }

        std::cout << "\n=== BENCHMARK (input identik, 1 warm-up + " << runs
                  << " run terukur; board " << W << "x" << H << ", " << words.size() << " kata) ===\n";
        std::cout << std::left << std::setw(22) << "MODE" << std::right
                  << std::setw(4)  << "WRK"
                  << std::setw(10) << "MIN(ms)"
                  << std::setw(10) << "AVG(ms)"
                  << std::setw(10) << "MED(ms)"
                  << std::setw(12) << "CANDIDATES"
                  << std::setw(14) << "COMPARISONS"
                  << std::setw(8)  << "MATCHES"
                  << std::setw(9)  << "SPEEDUP"
                  << std::setw(6)  << "CHECK" << "\n";

        std::vector<uint64_t> refSig;
        bool haveRef = false;
        double baseMed = 0;
        for (const Row& row : rows) {
            std::cout << "[run] " << row.name << " (warm-up + " << runs << "x) ..." << std::flush;
            bool wasRef = haveRef;
            MeasureResult mr = measure(row.mode, row.workers, row.simd, 0, runs, refSig, haveRef);
            std::cout << "\r";
            if (!mr.complete) {
                std::cout << std::left << std::setw(22) << row.name << std::right
                          << std::setw(4) << row.workers << "  ERROR (worker gagal)\n";
                continue;
            }
            const char* check = !mr.consistent ? "FAIL" : (!wasRef ? "REF" : "OK");
            if (baseMed == 0) baseMed = mr.tMed;
            std::cout << std::left << std::setw(22) << row.name << std::right
                      << std::setw(4)  << mr.workers
                      << std::setw(10) << std::fixed << std::setprecision(3) << mr.tMin
                      << std::setw(10) << mr.tAvg
                      << std::setw(10) << mr.tMed
                      << std::setw(12) << mr.candidates
                      << std::setw(14) << mr.comparisons
                      << std::setw(8)  << mr.matches
                      << std::setw(9);
            if (baseMed > 0 && mr.tMed > 0)
                std::cout << std::setprecision(2) << (baseMed / mr.tMed) << "x";
            else std::cout << "-";
            std::cout << std::setw(6) << check << "\n" << std::flush;
        }
        std::cout << std::setprecision(3);
        std::cout << "Catatan: SPEEDUP berbasis MEDIAN vs DIRECT SERIAL. CHECK memverifikasi\n"
                  << "         seluruh kemunculan (word,start,dir) pada warm-up & setiap run.\n"
                  << "         SIMD hanya horizontal & kata >= 17; SIMD menghitung per-lane.\n"
                  << "         Dengan -march=native, loop scalar ikut di-auto-vectorize compiler;\n"
                  << "         untuk baseline scalar murni, build tambahan: -fno-tree-vectorize.\n";
        if (!SSE2_COMPILED && !AVX2_COMPILED)
            std::cout << "         SIMD x86 tidak terkompilasi (platform non-x86 -> scalar).\n";
        else if (AVX2_COMPILED && !CPU_HAS_AVX2)
            std::cout << "         AVX2 terkompilasi tetapi CPU/OS tidak mendukung -> baris AVX2\n"
                      << "         dilewati (runtime dispatch aktif; portable).\n";
        else if (!AVX2_COMPILED)
            std::cout << "         AVX2 tidak terkompilasi di build ini; baris AVX2 dilewati.\n";
    }

    void cmdChunkBench(const std::vector<std::string>& t) {
        if (!ready()) return;
        int runs = parseRuns(t, "[ERROR] Usage: /chunkbench [runs 1..20]\n");
        if (runs < 0) return;

        std::cout << "\n=== CHUNK BENCHMARK (dynamic, threads=" << cfg.threads
                  << ", SIMD=" << simdPathName(resolveSimd(cfg.simdMode))
                  << ", 1 warm-up + " << runs << " run) ===\n";
        std::cout << std::left << std::setw(8) << "CHUNK" << std::right
                  << std::setw(10) << "MIN(ms)"
                  << std::setw(10) << "AVG(ms)"
                  << std::setw(10) << "MED(ms)"
                  << std::setw(14) << "COMPARISONS"
                  << std::setw(8)  << "MATCHES"
                  << std::setw(6)  << "CHECK" << "\n";

        const uint64_t sizes[] = {0, 16, 32, 64, 128, 256, 512};
        std::vector<uint64_t> refSig;
        bool haveRef = false;
        for (uint64_t sz : sizes) {
            std::string label = sz ? std::to_string(sz) : "auto";
            std::cout << "[run] chunk=" << label << " ..." << std::flush;
            bool wasRef = haveRef;
            MeasureResult mr = measure(SearchMode::IndexedDynamic, cfg.threads,
                                       cfg.simdMode, sz, runs, refSig, haveRef);
            std::cout << "\r";
            if (!mr.complete) {
                std::cout << std::left << std::setw(8) << label << "  ERROR\n";
                continue;
            }
            const char* check = !mr.consistent ? "FAIL" : (!wasRef ? "REF" : "OK");
            std::cout << std::left << std::setw(8) << label << std::right
                      << std::setw(10) << std::fixed << std::setprecision(3) << mr.tMin
                      << std::setw(10) << mr.tAvg
                      << std::setw(10) << mr.tMed
                      << std::setw(14) << mr.comparisons
                      << std::setw(8)  << mr.matches
                      << std::setw(6)  << check << "\n" << std::flush;
        }
        std::cout << "auto = formula default C/(n*8) cap 4096 (tidak diubah).\n"
                  << "Pilih ukuran dengan MEDIAN terkecil & CHECK OK, lalu set: /chunk <n>\n";
    }

    // ======================= GENERATOR UJI [SPEC 13] =======================
    static bool tryPlant(std::vector<char>& b, int Wg, int Hg,
                         const std::string& w, std::mt19937_64& rng) {
        const int L = (int)w.size();
        for (int att = 0; att < 300; ++att) {
            int d = (int)(rng() % 8);
            int dr = DIRS[d].dr, dc = DIRS[d].dc;
            int rlo, rhi, clo, chi;
            if      (dr == 0) { rlo = 0;   rhi = Hg - 1; }
            else if (dr > 0)  { rlo = 0;   rhi = Hg - L; }
            else              { rlo = L-1; rhi = Hg - 1; }
            if      (dc == 0) { clo = 0;   chi = Wg - 1; }
            else if (dc > 0)  { clo = 0;   chi = Wg - L; }
            else              { clo = L-1; chi = Wg - 1; }
            if (rlo > rhi || clo > chi) continue;
            int r = rlo + (int)(rng() % (uint64_t)(rhi - rlo + 1));
            int c = clo + (int)(rng() % (uint64_t)(chi - clo + 1));
            for (int i = 0; i < L; ++i)
                b[(size_t)(r + dr * i) * Wg + (c + dc * i)] = w[i];
            return true;
        }
        return false;
    }

    static uint64_t wordSpaceCapacity(int lo, int hi) {
        uint64_t cap = 0, p = 1;
        for (int L = 1; L <= hi && L <= 13; ++L) {
            p *= 26;
            if (L >= lo) cap += p;
        }
        return cap;
    }
    static uint64_t pow26(int L) {
        uint64_t p = 1;
        for (int i = 0; i < L; ++i) p *= 26;
        return p;
    }
    static bool systematicUnusedWord(int lo, int hi,
                                     const std::unordered_set<std::string>& used,
                                     std::string& out, uint64_t maxScan,
                                     uint64_t& scanned) {
        scanned = 0;
        for (int L = lo; L <= hi; ++L) {
            const uint64_t total = pow26(L);
            std::string w((size_t)L, 'A');
            for (uint64_t k = 0; k < total; ++k) {
                if (scanned >= maxScan) return false;
                ++scanned;
                if (!used.count(w)) { out = w; return true; }
                if (k + 1 < total) {
                    int p = L - 1;
                    while (p >= 0 && w[(size_t)p] == 'Z') { w[(size_t)p] = 'A'; --p; }
                    if (p >= 0) ++w[(size_t)p];
                }
            }
        }
        return false;
    }

    void cmdGen(const std::vector<std::string>& t) {
        if (t.size() < 4) {
            std::cout << "Usage: /gen <W> <H> <jumlah_kata> [seed]\n"; return;
        }
        long long ww, hh, cnt, seed = 42;
        if (!parseInt(t[1], ww) || !parseInt(t[2], hh) || !parseInt(t[3], cnt) ||
            ww < 1 || hh < 1 || cnt < 1 || cnt > 100000 ||
            (uint64_t)ww * (uint64_t)hh > Config::MAX_CELLS ||
            (t.size() > 4 && !parseInt(t[4], seed))) {
            std::cout << "[ERROR] Argumen /gen tidak valid.\n"; return;
        }
        const int Wg = (int)ww, Hg = (int)hh, maxDim = std::max(Wg, Hg);
        static constexpr int GEN_MAX_ATTEMPTS = 4096;

        static const char* BANK[] = {
            "MAKAN","MINUM","BUKU","RUMAH","KELAS","KOMPUTER","SEKOLAH","BACA","TULIS","MEJA",
            "KURSI","PINTU","JENDELA","LANTAI","DINDING","ATAP","HALAMAN","KEBUN","BUNGA","POHON",
            "DAUN","AKAR","BATANG","AIR","API","TANAH","ANGIN","HUJAN","AWAN","MATAHARI",
            "BULAN","BINTANG","LANGIT","LAUT","PANTAI","GUNUNG","SUNGAI","DANAU","HUTAN","JALAN",
            "JEMBATAN","KOTA","DESA","PASAR","TOKO","UANG","KERJA","BELAJAR","GURU","MURID",
            "DOSEN","KAMPUS","BAHASA","KATA","HURUF","ANGKA","WARNA","MERAH","BIRU","HIJAU",
            "KUNING","PUTIH","HITAM","CEPAT","LAMBAT","BESAR","KECIL","PANJANG","PENDEK","TINGGI",
            "RENDAH","PANAS","DINGIN","TERANG","GELAP","SIANG","MALAM","PAGI","SORE","WAKTU",
            "JAM","MENIT","DETIK","HARI","MINGGU","TAHUN","MUSIM","LIBUR","MUSIK","LAGU",
            "SUARA","GAMBAR","FOTO","FILM","CERITA","DONGENG","SEJARAH","ILMU","HITUNG","UKUR"
        };
        std::vector<std::string> bank;
        for (const char* s : BANK) { std::string w = s; if ((int)w.size() <= maxDim) bank.push_back(w); }

        const int hi = std::min(8, maxDim), lo = std::min(3, hi);
        uint64_t usedBankCapacity = 0;
        for (const auto& w : bank)
            if ((int)w.size() >= lo && (int)w.size() <= hi) ++usedBankCapacity;
        const uint64_t cap = wordSpaceCapacity(lo, hi);
        const uint64_t remainingCap = cap >= usedBankCapacity ? cap - usedBankCapacity : 0;
        const uint64_t need = (uint64_t)cnt > bank.size() ? (uint64_t)cnt - bank.size() : 0;
        if (need > remainingCap) {
            std::cout << "[ERROR] /gen: kapasitas kombinasi unik tersisa " << remainingCap
                      << " (ruang " << cap << " - bank dalam rentang " << usedBankCapacity
                      << "), tetapi diperlukan " << need << " kata acak tambahan"
                      << " (panjang " << lo << ".." << hi << ", bank=" << bank.size() << ").\n"
                      << "        Kurangi jumlah kata atau perbesar papan. Contoh: /gen 1 1 100 tidak mungkin.\n";
            return;
        }

        std::mt19937_64 rng((uint64_t)seed);
        std::vector<char> b((size_t)ww * hh);
        for (char& ch : b) ch = (char)('A' + rng() % 26);
        std::shuffle(bank.begin(), bank.end(), rng);

        auto randWord = [&](int l, int h) {
            int L = l + (int)(rng() % (uint64_t)(h - l + 1));
            std::string w((size_t)L, 'A');
            for (char& ch : w) ch = (char)('A' + rng() % 26);
            return w;
        };
        std::unordered_set<std::string> used;
        auto makeUniqueWord = [&](int l, int h, std::string& w) -> int {
            for (int att = 0; att < GEN_MAX_ATTEMPTS; ++att) {
                w = randWord(l, h);
                if (!used.count(w)) return 0;
            }
            const uint64_t c = wordSpaceCapacity(l, h);
            const uint64_t maxScan = std::min<uint64_t>(c, 2000000ull);
            uint64_t scanned = 0;
            if (systematicUnusedWord(l, h, used, w, maxScan, scanned)) return 0;
            return (scanned >= c) ? 1 : 2;
        };

        std::vector<std::string> chosen;
        for (long long i = 0; i < cnt; ++i) {
            std::string w;
            if ((size_t)i < bank.size()) w = bank[(size_t)i];
            else {
                int rc = makeUniqueWord(lo, hi, w);
                if (rc != 0) {
                    if (rc == 1)
                        std::cout << "[ERROR] /gen: kapasitas kombinasi benar-benar habis pada kata ke-"
                                  << i << " (panjang " << lo << ".." << hi
                                  << "). Generator dihentikan tanpa menulis file.\n";
                    else
                        std::cout << "[ERROR] /gen: sampling acak gagal & fallback sistematis mencapai"
                                  << " batas scan pada kata ke-" << i
                                  << ". Generator dihentikan tanpa menulis file.\n";
                    return;
                }
            }
            if (used.insert(w).second) chosen.push_back(w);
        }
        size_t planted = 0;
        for (const auto& w : chosen) if (tryPlant(b, Wg, Hg, w, rng)) ++planted;

        std::vector<std::string> decoys;
        const int dhi = std::min(11, maxDim), dlo = std::min(8, dhi);
        if (dhi >= 4 && dlo <= dhi) {
            uint64_t usedInRange = 0;
            for (const auto& w : used)
                if ((int)w.size() >= dlo && (int)w.size() <= dhi) ++usedInRange;
            const uint64_t dcap = wordSpaceCapacity(dlo, dhi);
            const uint64_t dremain = dcap >= usedInRange ? dcap - usedInRange : 0;
            uint64_t nd = std::max<size_t>(1, chosen.size() / 10);
            nd = std::min<uint64_t>(nd, std::min<uint64_t>(dremain, 100000ull));
            for (uint64_t i = 0; i < nd; ++i) {
                std::string w;
                int rc = makeUniqueWord(dlo, dhi, w);
                if (rc != 0) {
                    std::cout << "[WARN] /gen: decoy dihentikan ("
                              << (rc == 1 ? "kapasitas habis" : "batas scan fallback")
                              << "); decoy=" << decoys.size() << ".\n";
                    break;
                }
                used.insert(w);
                decoys.push_back(w);
            }
        } else {
            std::cout << "[INFO] /gen: decoy dilewati (papan terlalu kecil untuk kata yang mungkin absen).\n";
        }

        std::ofstream bf("board_gen.txt", std::ios::binary);
        std::ofstream wf("words_gen.txt", std::ios::binary);
        if (!bf || !wf) { std::cout << "[ERROR] Gagal menulis file generated.\n"; return; }
        for (int r = 0; r < Hg; ++r) {
            bf.write(b.data() + (size_t)r * Wg, Wg);
            bf.put('\n');
        }
        for (const auto& w : chosen) wf << w << "\n";
        for (const auto& w : decoys) wf << w << "\n";
        bf.close(); wf.close();

        bool oldCol = cfg.colMajor;
        cfg.colMajor = false;
        loadBoardFile("board_gen.txt", Wg, Hg);
        loadWordsFile("words_gen.txt");
        cfg.colMajor = oldCol;

        std::cout << "[GEN] seed=" << seed << " | kata=" << chosen.size()
                  << " ditanam=" << planted << " decoy=" << decoys.size()
                  << " | file: board_gen.txt, words_gen.txt (auto-loaded)\n"
                  << "      Kata bisa tertimpa parsial; decoy TIDAK ditanam tetapi TIDAK dijamin\n"
                  << "      NOT FOUND — status akhir selalu diverifikasi oleh solver.\n";
    }

    // ======================= COMMAND HANDLERS ==============================
    bool ready() {
        if (!boardLoaded) { std::cout << "[ERROR] Board belum dimuat. /load <file|gambar.jpg/png> [W H]\n"; return false; }
        if (!wordsLoaded) { std::cout << "[ERROR] Daftar kata belum dimuat. /words <file>\n"; return false; }
        return true;
    }

    void cmdLoad(const std::vector<std::string>& t) {
        if (t.size() == 2) {
            // [I1] gambar -> extractor; teks -> jalur lama
            if (isImagePath(t[1])) { loadImageBoard(t[1]); return; }
            loadBoardFile(t[1], 0, 0);
            return;
        }
        if (t.size() == 4) {
            if (isImagePath(t[1])) {
                std::cout << "[INFO] Dimensi gambar ditentukan oleh ekstraksi; argumen W H diabaikan.\n";
                loadImageBoard(t[1]);
                return;
            }
            long long w, h;
            if (parseInt(t[2], w) && parseInt(t[3], h) && w >= 1 && h >= 1 &&
                (uint64_t)w * (uint64_t)h <= Config::MAX_CELLS) {
                loadBoardFile(t[1], (int)w, (int)h);
                return;
            }
            std::cout << "[ERROR] Dimensi tidak valid.\n";
        }
        std::cout << "Usage: /load <file.txt> [W H]  |  /load <gambar.jpg/jpeg/png>\n";
    }

    void cmdWords(const std::vector<std::string>& t) {
        if (t.size() != 2) { std::cout << "Usage: /words <file>\n"; return; }
        loadWordsFile(t[1]);
    }

    void cmdSolve() {
        if (!ready()) return;
        last = runSearch(cfg.mode, cfg.threads, cfg.simdMode, cfg.chunkOverride);
        printReport(last);
        // [I5] tawarkan gambar jawaban bila papan berasal dari gambar
        offerRenderImage();
    }

    void cmdThreads(const std::vector<std::string>& t) {
        long long n;
        if (t.size() != 2 || !parseInt(t[1], n) || n < 1 || n > Config::MAX_THREADS) {
            std::cout << "Usage: /threads <1.." << Config::MAX_THREADS << ">\n"; return;
        }
        cfg.threads = (int)n;
        if ((size_t)n > pool->size())
            pool = std::make_unique<ThreadPool>((size_t)n);
        std::cout << "[OK] Worker aktif = " << cfg.threads
                  << " (pool=" << pool->size() << ", hw=" << std::thread::hardware_concurrency() << ")\n";
    }

    void cmdMode(const std::vector<std::string>& t) {
        if (t.size() != 2) { std::cout << "Usage: /mode direct|serial|static|dynamic\n"; return; }
        std::string m = lowerStr(t[1]);
        if      (m == "direct")  cfg.mode = SearchMode::DirectSerial;
        else if (m == "serial")  cfg.mode = SearchMode::IndexedSerial;
        else if (m == "static")  cfg.mode = SearchMode::IndexedStatic;
        else if (m == "dynamic") cfg.mode = SearchMode::IndexedDynamic;
        else { std::cout << "[ERROR] Mode tidak dikenal.\n"; return; }
        std::cout << "[OK] Mode = " << modeName(cfg.mode) << "\n";
    }

    void cmdSimd(const std::vector<std::string>& t) {
        if (t.size() != 2) { std::cout << "Usage: /simd off|auto|sse2|avx2\n"; return; }
        std::string v = lowerStr(t[1]);
        if      (v == "off")  cfg.simdMode = SimdMode::Off;
        else if (v == "auto") cfg.simdMode = SimdMode::Auto;
        else if (v == "sse2") {
            if (!SSE2_COMPILED) {
                std::cout << "[WARN] SSE2 tidak terkompilasi (platform non-x86?). Setting tidak diubah.\n";
                return;
            }
            cfg.simdMode = SimdMode::SSE2;
        }
        else if (v == "avx2") {
            if (!AVX2_COMPILED) {
                std::cout << "[WARN] AVX2 tidak terkompilasi pada build ini (non-x86)."
                          << " Setting tidak diubah.\n";
                return;
            }
            if (!CPU_HAS_AVX2) {
                std::cout << "[WARN] AVX2 terkompilasi, tetapi CPU/OS ini TIDAK mendukung AVX2"
                          << " (deteksi runtime). Setting tidak diubah; gunakan /simd sse2 atau off.\n";
                return;
            }
            cfg.simdMode = SimdMode::AVX2;
        }
        else { std::cout << "Usage: /simd off|auto|sse2|avx2\n"; return; }
        std::cout << "[OK] SIMD mode = " << simdModeName(cfg.simdMode)
                  << " -> path " << simdPathName(resolveSimd(cfg.simdMode)) << "\n";
    }

    void cmdChunk(const std::vector<std::string>& t) {
        if (t.size() != 2) { std::cout << "Usage: /chunk <n>|auto\n"; return; }
        if (lowerStr(t[1]) == "auto") {
            cfg.chunkOverride = 0;
            std::cout << "[OK] Dynamic chunk = auto (formula default, tidak diubah)\n";
            return;
        }
        long long n;
        if (!parseInt(t[1], n) || n < 1 || (uint64_t)n > Config::MAX_CHUNK) {
            std::cout << "[ERROR] Chunk harus 1.." << Config::MAX_CHUNK << " atau auto.\n"; return;
        }
        cfg.chunkOverride = (uint64_t)n;
        std::cout << "[OK] Dynamic chunk = " << n << " (override; kembalikan dengan /chunk auto)\n";
    }

    void cmdFill(const std::vector<std::string>& t) {
        if (t.size() != 2 || (t[1] != "row" && t[1] != "col")) {
            std::cout << "Usage: /fill row|col\n"; return;
        }
        cfg.colMajor = (t[1] == "col");
        std::cout << "[OK] Fill order = " << (cfg.colMajor ? "column-major" : "row-major")
                  << " (permanen; berlaku untuk /load teks berikutnya; gambar selalu row-major)\n";
    }

    void cmdDim(const std::vector<std::string>& t) {
        if (t.size() == 2 && lowerStr(t[1]) == "auto") {
            cfg.width = cfg.height = 0;
            std::cout << "[OK] Dimensi = auto-square\n"; return;
        }
        long long w, h;
        if (t.size() == 3 && parseInt(t[1], w) && parseInt(t[2], h) && w >= 1 && h >= 1 &&
            (uint64_t)w * (uint64_t)h <= Config::MAX_CELLS) {
            cfg.width = (int)w; cfg.height = (int)h;
            std::cout << "[OK] Dimensi eksplisit PERMANEN = " << w << " x " << h
                      << " (untuk /load teks; gambar memakai dimensi hasil ekstraksi)\n";
            return;
        }
        std::cout << "Usage: /dim <W> <H> | /dim auto\n";
    }

    void cmdStrict(const std::vector<std::string>& t) {
        if (t.size() != 2 || (t[1] != "on" && t[1] != "off")) {
            std::cout << "Usage: /strict on|off\n"; return;
        }
        cfg.strict = (t[1] == "on");
        std::cout << "[OK] Strict input = " << (cfg.strict ? "on (tolak)" : "off (abaikan+dilaporkan)") << "\n";
    }

    void cmdInfo() {
        std::cout << "\n--- ENGINE INFO ---\n";
        std::cout << "Board   : " << (boardLoaded ? "loaded" : "belum");
        if (boardLoaded) std::cout << " " << W << " x " << H << " (" << board.size() << " sel)";
        std::cout << "\nWords   : " << (wordsLoaded ? std::to_string(words.size()) + " kata" : "belum") << "\n";
        std::cout << "Mode    : " << modeName(cfg.mode)
                  << " | threads=" << cfg.threads << " pool=" << pool->size()
                  << " hw=" << std::thread::hardware_concurrency() << "\n";
        std::cout << "SIMD    : build=" << (AVX2_COMPILED ? "AVX2" : "-")
                  << "+" << (SSE2_COMPILED ? "SSE2" : "-")
                  << " | cpu=" << (CPU_HAS_AVX2 ? "AVX2" : CPU_HAS_SSE2 ? "SSE2" : "scalar")
                  << " | mode=" << simdModeName(cfg.simdMode)
                  << " | path=" << simdPathName(resolveSimd(cfg.simdMode)) << "\n";
        std::cout << "Chunk   : " << (cfg.chunkOverride ? std::to_string(cfg.chunkOverride) : "auto")
                  << " (dynamic)\n";
        std::cout << "Dim     : " << (cfg.width ? std::to_string(cfg.width) + "x" +
                                                std::to_string(cfg.height) + " (permanen)"
                                              : "auto-square")
                  << " | fill=" << (cfg.colMajor ? "column-major" : "row-major")
                  << " | strict=" << (cfg.strict ? "on" : "off") << "\n";
        std::cout << "Limit   : MAX_CELLS=" << Config::MAX_CELLS
                  << ", boardFile<=" << Config::MAX_BOARD_FILE_BYTES
                  << "B, wordFile<=" << Config::MAX_WORD_FILE_BYTES
                  << "B, words<=" << Config::MAX_WORDS
                  << ", wordLen<=" << Config::MAX_WORD_LEN << "\n";
        std::cout << "Adaptive: ops>=" << Config::PAR_MIN_OPS
                  << ", cand/worker>=" << Config::PAR_MIN_CAND_PER_WORKER << "\n";
        std::cout << "Gambar  : build=" << (WS_IMAGE_ENABLED ? "AKTIF" : "nonaktif (-DWS_WITH_IMAGE)");
#if WS_IMAGE_ENABLED
        if (imageActive) {
            std::cout << " | sumber=" << imgSourcePath
                      << " | " << imgRes.rows << "x" << imgRes.columns
                      << " | recognized=" << imgRes.recognizedCount << "/" << imgRes.cellCount
                      << "\n          jawaban=" << (imgSolvedPath.empty() ? std::string("(belum)") : imgSolvedPath)
                      << "\n          locate=" << (imgLocateNote.empty() ? std::string("-") : imgLocateNote)
                      << " | offset=(" << imgCropX << "," << imgCropY << ")";
        } else {
            std::cout << " | board aktif bukan dari gambar";
        }
#endif
        std::cout << "\n";
        if (boardLoaded) {
            std::cout << "Indeks huruf:\n";
            for (int a = 0; a < 26; ++a) {
                std::cout << " " << char('A' + a) << "=" << letterCount[a];
                if (a % 6 == 5) std::cout << "\n";
            }
            uint64_t idxBytes = 0;
            for (int a = 0; a < 26; ++a) idxBytes += (uint64_t)index[a].capacity() * 4;
            uint64_t matchBytes = 0;
            if (last.valid)
                for (const auto& v : last.perWord) matchBytes += (uint64_t)v.capacity() * sizeof(Match);
            std::cout << "\nMemori  : board=" << board.size()
                      << " B, index=" << idxBytes
                      << " B, mask=" << (last.valid ? last.mask.capacity() : 0)
                      << " B, matches~" << matchBytes << " B\n";
            uint64_t pk = 0, cu = 0; procRSS(pk, cu);
            std::cout << "RSS     : current=" << (cu ? std::to_string(cu) + " KB" : "n/a")
                      << ", process-peak=" << (pk ? std::to_string(pk) + " KB" : "n/a")
                      << " (Linux /proc/self/status)\n";
        }
        if (last.valid && last.complete)
            std::cout << "Solve terakhir: found=" << last.foundWords << "/" << words.size()
                      << " waktu=" << std::fixed << std::setprecision(3) << last.totalMs << " ms\n";
    }

    void cmdShowBoard(const std::vector<std::string>& t) {
        if (!boardLoaded) { std::cout << "[ERROR] Board belum dimuat.\n"; return; }
        bool full = t.size() > 1 && t[1] == "full";
        renderBoard(nullptr, full ? H : autoRows());
    }

    void cmdShowResult(const std::vector<std::string>& t) {
        if (!last.valid)    { std::cout << "[ERROR] Belum ada hasil. Jalankan /solve.\n"; return; }
        if (!last.complete) { std::cout << "[ERROR] Solve terakhir tidak lengkap: " << last.error << "\n"; return; }
        bool full = t.size() > 1 && t[1] == "full";
        renderBoard(&last.mask, full ? H : autoRows());
    }

    void cmdSave(const std::vector<std::string>& t) {
        if (t.size() != 2) { std::cout << "Usage: /save <file>\n"; return; }
        if (!last.valid || !last.complete) { std::cout << "[ERROR] Hasil lengkap belum tersedia.\n"; return; }
        std::ofstream f(t[1], std::ios::binary);
        if (!f) { std::cout << "[ERROR] Tidak bisa menulis " << t[1] << "\n"; return; }
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                size_t idx = (size_t)r * W + c;
                f.put(last.mask[idx] ? board[idx] : '.');
                f.put(' ');
            }
            f.put('\n');
        }
        std::cout << "[OK] Result board disimpan ke " << t[1] << "\n";
    }

    void banner() {
        std::cout <<
            "============================================================\n"
            " WORD SEARCH ENGINE v1.4 — ChameLex\n"
            " Indexed Parallel Eight-Direction Search\n"
            " SIMD build : " << (AVX2_COMPILED ? "AVX2" : "-") << "+" << (SSE2_COMPILED ? "SSE2" : "-") <<
            " | cpu : " << (CPU_HAS_AVX2 ? "AVX2" : CPU_HAS_SSE2 ? "SSE2" : "scalar") <<
            " | mode=" << simdModeName(cfg.simdMode) << "\n"
            " Workers    : " << cfg.threads << " (hardware_concurrency="
                              << std::thread::hardware_concurrency() << ")\n"
            " Mode       : " << modeName(cfg.mode) << " | chunk=auto\n"
            " Load gambar: " << (WS_IMAGE_ENABLED ? "AKTIF (.jpg/.jpeg/.png)" : "nonaktif (build tanpa -DWS_WITH_IMAGE)") << "\n"
            " Ketik /help untuk daftar perintah.\n"
            "============================================================\n";
    }

    void help() {
        std::cout <<
            "\nPERINTAH:\n"
            " /load <file.txt> [W H] Muat papan teks (transaksional; gagal = data lama tetap aktif)\n"
            " /load <gambar.jpg/png> Ekstrak gambar jadi huruf row-major (kiri-atas -> kanan -> bawah);\n"
            "                        ada animasi titik selama ekstraksi; hasil harus bersih & lengkap,\n"
            "                        bila ragu/gagal data DIBUANG + saran perbaiki gambar (ENTER)\n"
            " /words <file>          Muat daftar kata (BOM UTF-8, dedup, batas MAX_WORDS/MAX_WORD_LEN)\n"
            " /solve                 Pencarian + laporan + result board; bila board dari gambar,\n"
            "                        ditanya 'jadikan gambar jawaban? y/n'\n"
            " /render [file.png]     Ulang gambar jawaban dari solve terakhir (board harus dari gambar)\n"
            " /bench [runs]          Benchmark semua mode + path SIMD; warm-up + MIN/AVG/MEDIAN\n"
            " /chunkbench [runs]     Sapuan chunk dynamic: auto,16,32,64,128,256,512\n"
            " /gen W H N [seed]      Generate papan teks + auto-load\n"
            " /threads <n>           Jumlah worker (1..256)\n"
            " /mode direct|serial|static|dynamic\n"
            " /simd off|auto|sse2|avx2   Path SIMD horizontal (kode terkompilasi + CPU runtime)\n"
            " /chunk <n>|auto        Override chunk dynamic (default auto)\n"
            " /fill row|col          Urutan pengisian papan TEKS (gambar selalu row-major)\n"
            " /dim W H | /dim auto   Dimensi eksplisit papan TEKS (gambar pakai dimensi ekstraksi)\n"
            " /strict on|off         on: tolak karakter tak didukung; off: abaikan+dilaporkan\n"
            " /info                  Status + indeks + memori + RSS + limit + status gambar\n"
            " /board [full]          Papan asli (terminal)\n"
            " /result [full]         Papan hasil (sel kosong = '.')\n"
            " /save <file>           Simpan result board teks ke file\n"
            " /quit                  Keluar\n"
            "\nATURAN: huruf A-Z (uppercase); jumlah huruf harus == W x H; koordinat 0-based.\n"
            "GAMBAR : ekstraksi TIDAK boleh dipaksakan — bila ada kotak ragu, proses dihentikan.\n"
            "         Locator cerdas: objek di luar papan diabaikan; papan kecil/di ujung/sudut\n"
            "         tetap dicari (multi-konfigurasi, lalu potongan bertumpuk 2x2 dan 3x3).\n"
            "         Gambar jawaban: SATU garis panjang (kapsul) berwarna per kata yang melewati\n"
            "         semua huruf kata itu di gambar ASLI; huruf lain tetap terlihat.\n";
    }
};

// ----------------------------- main ----------------------------------------
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Engine engine;
    engine.repl();
    return 0;
}


