// ============================================================================
//  benchmark_ws.cpp — WORD SEARCH ENGINE BENCHMARK SYSTEM v1.0
//  Mekanisme identik dgn harness Sudoku (fork+pipe, warm-up, runs, median),
//  disesuaikan untuk engine.cpp Word Search (teks & gambar).
//
//  Build:
//    clang++ -O2 -std=c++17 benchmark_ws.cpp -o bench_ws
//    (g++ -O2 -std=c++17 benchmark_ws.cpp -o bench_ws)
//  Jalankan:
//    ./bench_ws
// ============================================================================
#include <iostream>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <regex>
#include <chrono>
#include <iomanip>
#include <array>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <unistd.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <sys/select.h>
#include <signal.h>

// ==========================================
// STRUKTUR DATA & ENUM
// ==========================================
enum WsDirection {
    WS_RIGHT,
    WS_LEFT,
    WS_UP,
    WS_DOWN,
    WS_UP_RIGHT,
    WS_UP_LEFT,
    WS_DOWN_RIGHT,
    WS_DOWN_LEFT,
    WS_DIR_COUNT
};

constexpr const char* WS_DIR_NAMES[WS_DIR_COUNT] = {
    "RIGHT", "LEFT", "UP", "DOWN",
    "UP_RIGHT", "UP_LEFT", "DOWN_RIGHT", "DOWN_LEFT"
};

struct SolveSnapshot {
    // waktu (ms)
    double total_time   = -1.0;
    double search_time  = -1.0;
    double collect_time = 0.0;
    double aggregate_time = 0.0;
    double board_time   = 0.0;
    double index_time   = 0.0;
    double words_time   = 0.0;

    // beban inti
    long long candidates  = 0;
    long long comparisons = 0;
    long long matches     = 0;
    int found      = 0;
    int notfound   = 0;
    int toolong    = 0;
    int words_total = 0;
    int workers_req = 0;
    int workers_max = 0;
    int workers_active = 0;
    double share_max = 0.0;

    // papan & konfigurasi
    int board_w = 0, board_h = 0, cells = 0;
    std::string mode, simd, chunk;

    // memori
    long long peak_rss = 0, cur_rss = 0;

    std::array<uint32_t, WS_DIR_COUNT> dir{};
    bool valid = false;
};

struct BenchmarkResult {
    std::string engine_name;
    std::string board_file;
    std::string words_file;

    std::vector<SolveSnapshot> runs_data;
    int run_success = 0;
    int run_failure = 0;

    double min_time = 0, max_time = 0, mean_time = 0, median_time = 0, stddev_time = 0;
    double min_search = 0, max_search = 0, mean_search = 0, median_search = 0, stddev_search = 0;

    double median_candidates = 0, median_comparisons = 0, median_matches = 0;
    double median_found = 0, median_notfound = 0, median_toolong = 0;
    double median_workers_max = 0, median_workers_active = 0, median_share_max = 0;
    double median_collect = 0, median_search_phase = 0, median_aggregate = 0;
    double median_board = 0, median_index = 0, median_words = 0;
    double median_peak_rss = 0, median_cur_rss = 0;

    std::array<double, WS_DIR_COUNT> dir_medians{};

    std::string mode, simd, chunk;
    int board_w = 0, board_h = 0, cells = 0, words_total = 0;
    bool consistent = true;
    bool load_ok = false;
    bool words_ok = false;
};

struct EngineConfig {
    std::string path;
    std::string board_file;
    std::string words_file;
};

// ==========================================
// PREFLIGHT CHECK SYSTEM (Word Search)
// ==========================================
enum class BoardKind { BOARD_TEXT, BOARD_IMAGE, BOARD_MISSING };

struct PreflightInfo {
    BoardKind kind = BoardKind::BOARD_MISSING;
    bool board_exists = false;
    bool words_exists = false;
    size_t words_lines = 0;
    size_t board_bytes = 0;
    bool image_build_needed = false;
    std::string note;
};

static std::string lower_str(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return s;
}

static bool is_image_path(const std::string& p) {
    auto pos = p.find_last_of('.');
    if (pos == std::string::npos) return false;
    std::string e = lower_str(p.substr(pos + 1));
    return e == "jpg" || e == "jpeg" || e == "png";
}

PreflightInfo inspect_data(const std::string& board, const std::string& words) {
    namespace fs = std::filesystem;
    PreflightInfo info;
    std::error_code ec;

    if (fs::exists(board, ec) && fs::is_regular_file(board, ec)) {
        info.board_exists = true;
        info.board_bytes = (size_t)fs::file_size(board, ec);
        info.kind = is_image_path(board) ? BoardKind::BOARD_IMAGE : BoardKind::BOARD_TEXT;
    }
    if (fs::exists(words, ec) && fs::is_regular_file(words, ec)) {
        info.words_exists = true;
        std::ifstream f(words);
        std::string line;
        while (std::getline(f, line)) {
            size_t b = line.find_first_not_of(" \t\r\n");
            if (b != std::string::npos) ++info.words_lines;
        }
    }
    if (info.kind == BoardKind::BOARD_IMAGE) {
        info.image_build_needed = true;
        info.note = "Board gambar: ekstraksi dijalankan SEKALI saat /load (tidak masuk waktu solve).";
    } else if (info.kind == BoardKind::BOARD_TEXT) {
        info.note = "Board teks: /load langsung membangun indeks.";
    }
    return info;
}

// ==========================================
// HELPER: Pipe I/O & Parsing
// ==========================================
std::string read_until(int fd, const std::vector<std::string>& targets, int timeout_ms = 60000) {
    std::string buffer;
    char c;
    auto start = std::chrono::steady_clock::now();

    while (true) {
        fd_set set;
        FD_ZERO(&set);
        FD_SET(fd, &set);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 50000;

        int rv = select(fd + 1, &set, NULL, NULL, &tv);
        if (rv == -1) break;
        else if (rv == 0) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() > timeout_ms) break;
            continue;
        } else {
            ssize_t bytes = read(fd, &c, 1);
            if (bytes > 0) {
                buffer += c;
                for (const auto& t : targets)
                    if (buffer.find(t) != std::string::npos) return buffer;
            } else break;
        }
    }
    return buffer;
}

void write_cmd(int fd, const std::string& cmd) {
    if (write(fd, cmd.c_str(), cmd.length()) < 0) {}
    if (write(fd, "\n", 1) < 0) {}
}

template <typename T>
double calculate_median(std::vector<T> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    if (n % 2 == 0)
        return (static_cast<double>(values[n/2 - 1]) + static_cast<double>(values[n/2])) / 2.0;
    return static_cast<double>(values[n/2]);
}

static bool grab_double(const std::string& s, const std::regex& r, double& out) {
    std::smatch m;
    if (std::regex_search(s, m, r)) { out = std::stod(m[1].str()); return true; }
    return false;
}
static bool grab_ll(const std::string& s, const std::regex& r, long long& out) {
    std::smatch m;
    if (std::regex_search(s, m, r)) { out = std::stoll(m[1].str()); return true; }
    return false;
}
static bool grab_str(const std::string& s, const std::regex& r, std::string& out) {
    std::smatch m;
    if (std::regex_search(s, m, r)) { out = m[1].str(); return true; }
    return false;
}

static void parse_worker_table(const std::string& out, SolveSnapshot& s) {
    size_t pos = out.find("--- WORKER UTILIZATION ---");
    if (pos == std::string::npos) return;
    size_t end = out.find("\n\n", pos);
    std::string block = (end == std::string::npos) ? out.substr(pos) : out.substr(pos, end - pos);
    std::regex row(R"(^\s*([0-9]+)\s+([0-9]+)\s+([0-9]+)\s+([0-9]+)\s+([0-9]+(?:\.[0-9]+)?)\s*$)");
    auto begin = std::sregex_iterator(block.begin(), block.end(), row);
    auto finish = std::sregex_iterator();
    int active = 0; double mx = 0.0;
    for (auto it = begin; it != finish; ++it) {
        long long cand = std::stoll((*it)[2].str());
        double share = std::stod((*it)[5].str());
        if (cand > 0) ++active;
        if (share > mx) mx = share;
    }
    s.workers_active = active;
    s.share_max = mx;
}

static void parse_directions(const std::string& out, SolveSnapshot& s) {
    for (int i = 0; i < WS_DIR_COUNT; ++i) {
        std::string pat = std::string("DIR\\s+") + WS_DIR_NAMES[i] + "\\s+LEN";
        std::regex r(pat);
        auto begin = std::sregex_iterator(out.begin(), out.end(), r);
        auto finish = std::sregex_iterator();
        s.dir[i] = (uint32_t)std::distance(begin, finish);
    }
}

// ==========================================
// INTI: Menjalankan Engine via Fork & Pipe
// ==========================================
static void stop_engine(int p_in, int p_out, pid_t pid) {
    write_cmd(p_in, "/quit");
    close(p_in);
    close(p_out);
    for (int i = 0; i < 40; ++i) {
        pid_t r = waitpid(pid, NULL, WNOHANG);
        if (r == pid) return;
        usleep(50000);
    }
    kill(pid, SIGKILL);
    waitpid(pid, NULL, 0);
}

BenchmarkResult run_engine(const std::string& engine_path,
                           const std::string& board_file,
                           const std::string& words_file,
                           int warmups, int runs) {
    BenchmarkResult res;
    res.engine_name = engine_path;
    res.board_file  = board_file;
    res.words_file  = words_file;
    res.runs_data.reserve(runs);

    // ==========================================
    // 1. PRE-FLIGHT DATA CHECK
    // ==========================================
    PreflightInfo pre = inspect_data(board_file, words_file);
    std::cout << "\n=== PRE-FLIGHT DATA ===\n";
    if (!pre.board_exists) {
        std::cout << "[ERROR] Board tidak ditemukan: " << board_file << "\n";
        return res;
    }
    std::cout << "[OK] Board  : " << board_file << " (" << pre.board_bytes << " byte, "
              << (pre.kind == BoardKind::BOARD_IMAGE ? "GAMBAR" : "TEKS") << ")\n";
    if (!pre.words_exists) {
        std::cout << "[ERROR] Daftar kata tidak ditemukan: " << words_file << "\n";
        return res;
    }
    std::cout << "[OK] Words  : " << words_file << " (" << pre.words_lines << " baris terisi)\n";
    std::cout << "[INFO] " << pre.note << "\n";
    if (pre.image_build_needed)
        std::cout << "[INFO] Engine harus dibuild dengan -DWS_WITH_IMAGE agar gambar bisa dimuat.\n";
    std::cout << "──────────────────────────\n";

    int stdin_pipe[2], stdout_pipe[2];
    if (pipe(stdin_pipe) == -1 || pipe(stdout_pipe) == -1) {
        std::cerr << "  [ERROR] Gagal membuat pipe.\n";
        return res;
    }
    pid_t pid = fork();
    if (pid == -1) {
        std::cerr << "  [ERROR] Gagal melakukan fork.\n";
        return res;
    }
    if (pid == 0) {
        close(stdin_pipe[1]); close(stdout_pipe[0]);
        dup2(stdin_pipe[0], STDIN_FILENO);
        dup2(stdout_pipe[1], STDOUT_FILENO);
        close(stdin_pipe[0]); close(stdout_pipe[1]);
        execlp(engine_path.c_str(), engine_path.c_str(), NULL);
        _exit(1);
    }
    close(stdin_pipe[0]); close(stdout_pipe[1]);
    int p_in = stdin_pipe[1];
    int p_out = stdout_pipe[0];

    // ==========================================
    // 2. LOAD PHASE (gambar atau teks)
    // ==========================================
    read_until(p_out, {"ws> "}, 30000);
    std::cout << "  [Load board] " << std::flush;
    write_cmd(p_in, "/load " + board_file);
    std::string load_out = read_until(p_out, {"ws> ", "Tekan ENTER"}, 180000);
    if (load_out.find("Tekan ENTER") != std::string::npos) {
        write_cmd(p_in, "");
        read_until(p_out, {"ws> "}, 15000);
        std::cout << " GAGAL.\n";
        std::cerr << "  [ERROR] /load ditolak engine (gambar rusak/ragu, atau build tanpa gambar).\n";
        stop_engine(p_in, p_out, pid);
        return res;
    }
    if (load_out.find("[OK] Board") == std::string::npos) {
        std::cout << " GAGAL.\n";
        std::cerr << "  [ERROR] Board tidak aktif setelah /load.\n";
        stop_engine(p_in, p_out, pid);
        return res;
    }
    res.load_ok = true;
    std::cout << " OK.\n";

    // ==========================================
    // 3. WORDS PHASE
    // ==========================================
    std::cout << "  [Load words] " << std::flush;
    write_cmd(p_in, "/words " + words_file);
    std::string w_out = read_until(p_out, {"ws> ", "Tekan ENTER"}, 60000);
    if (w_out.find("Tekan ENTER") != std::string::npos) {
        write_cmd(p_in, "");
        read_until(p_out, {"ws> "}, 15000);
    }
    if (w_out.find("kata unik dari") == std::string::npos) {
        std::cout << " GAGAL.\n";
        std::cerr << "  [ERROR] Daftar kata tidak termuat.\n";
        stop_engine(p_in, p_out, pid);
        return res;
    }
    res.words_ok = true;
    std::cout << " OK.\n";

    // ==========================================
    // 4. BENCHMARK PHASE
    // ==========================================
    std::regex r_total   (R"(Total solve\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_search  (R"(Parallel search\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_collect (R"(Candidate collection\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_aggr    (R"(Result aggregation\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_board   (R"(Board extraction\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_index   (R"(Index construction\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_words   (R"(Word list loading\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms)");
    std::regex r_cand    (R"(Kandidat posisi\s*:\s*([0-9]+))");
    std::regex r_cmp     (R"(Pemeriksaan karakter\s*:\s*([0-9]+))");
    std::regex r_match   (R"(Total kemunculan\s*:\s*([0-9]+))");
    std::regex r_found   (R"(Kata ditemukan\s*:\s*([0-9]+))");
    std::regex r_nf      (R"(Kata tidak ditemukan\s*:\s*([0-9]+))");
    std::regex r_tl      (R"(termasuk\s*([0-9]+)\s*TOO LONG)");
    std::regex r_wtot    (R"(Total kata\s*:\s*([0-9]+))");
    std::regex r_wrk     (R"(Worker diminta\s*:\s*([0-9]+)\s*\|\s*maks dipakai/kata:\s*([0-9]+))");
    std::regex r_dim     (R"(Board\s*:\s*([0-9]+)\s*x\s*([0-9]+)\s*\(([0-9]+)\s*sel\))");
    std::regex r_mode    (R"(Mode\s*:\s*([A-Z_]+))");
    std::regex r_simd    (R"(SIMD path\s*:\s*([A-Za-z0-9]+))");
    std::regex r_chunk   (R"(Dynamic chunk\s*:\s*([^\n\r]+))");
    std::regex r_peak    (R"(Process Peak RSS\s*:\s*([0-9]+)\s*KB)");
    std::regex r_cur     (R"(Current RSS\s*:\s*([0-9]+)\s*KB)");

    auto do_solve = [&]() -> SolveSnapshot {
        SolveSnapshot s;
        write_cmd(p_in, "/solve");
        // Board gambar -> engine bertanya y/n; board teks -> langsung prompt.
        std::string out = read_until(p_out, {"Jadikan gambar jawaban", "ws> "}, 120000);
        if (out.find("Jadikan gambar jawaban") != std::string::npos) {
            write_cmd(p_in, "n");                    // jangan render: benchmark murni solve
            out += read_until(p_out, {"ws> "}, 30000);
        }

        if (!grab_double(out, r_total, s.total_time)) return s;
        grab_double(out, r_search,  s.search_time);
        grab_double(out, r_collect, s.collect_time);
        grab_double(out, r_aggr,    s.aggregate_time);
        grab_double(out, r_board,   s.board_time);
        grab_double(out, r_index,   s.index_time);
        grab_double(out, r_words,   s.words_time);

        grab_ll(out, r_cand,  s.candidates);
        grab_ll(out, r_cmp,   s.comparisons);
        grab_ll(out, r_match, s.matches);
        long long t = 0;
        if (grab_ll(out, r_found, t)) s.found = (int)t;
        if (grab_ll(out, r_nf,    t)) s.notfound = (int)t;
        if (grab_ll(out, r_tl,    t)) s.toolong = (int)t;
        if (grab_ll(out, r_wtot,  t)) s.words_total = (int)t;
        if (grab_ll(out, r_peak,  t)) s.peak_rss = t;
        if (grab_ll(out, r_cur,   t)) s.cur_rss = t;

        std::smatch m;
        if (std::regex_search(out, m, r_wrk)) {
            s.workers_req = std::stoi(m[1].str());
            s.workers_max = std::stoi(m[2].str());
        }
        if (std::regex_search(out, m, r_dim)) {
            s.board_w = std::stoi(m[1].str());
            s.board_h = std::stoi(m[2].str());
            s.cells   = std::stoi(m[3].str());
        }
        grab_str(out, r_mode,  s.mode);
        grab_str(out, r_simd,  s.simd);
        grab_str(out, r_chunk, s.chunk);

        parse_worker_table(out, s);
        parse_directions(out, s);

        s.valid = true;
        return s;
    };

    std::cout << "  [Warm-up " << warmups << "x] " << std::flush;
    for (int i = 0; i < warmups; ++i) { do_solve(); std::cout << "." << std::flush; }
    std::cout << " Selesai.\n";

    std::cout << "  [Benchmark " << runs << "x] " << std::flush;
    for (int i = 0; i < runs; ++i) {
        SolveSnapshot s = do_solve();
        if (s.valid) { res.runs_data.push_back(std::move(s)); res.run_success++; }
        else res.run_failure++;
        std::cout << "." << std::flush;
    }
    std::cout << " Selesai.\n";

    stop_engine(p_in, p_out, pid);
    return res;
}

// ==========================================
// KALKULASI STATISTIK & MEDIAN
// ==========================================
static void time_stats(const std::vector<double>& v,
                       double& mn, double& mx, double& mean, double& med, double& sd) {
    if (v.empty()) { mn = mx = mean = med = sd = 0; return; }
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    mn = s.front(); mx = s.back();
    med = calculate_median(v);
    mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = std::sqrt(sq / v.size());
}

void calculate_stats(BenchmarkResult& res) {
    if (res.runs_data.empty()) return;
    size_t n = res.runs_data.size();

    std::vector<double> total, search, collect, aggr, board, index, words;
    std::vector<long long> cand, cmp, match, peak, cur;
    std::vector<int> found, nf, tl, wmax, wact;
    std::vector<double> share;

    for (const auto& r : res.runs_data) {
        total.push_back(r.total_time);
        search.push_back(r.search_time >= 0 ? r.search_time : 0.0);
        collect.push_back(r.collect_time);
        aggr.push_back(r.aggregate_time);
        board.push_back(r.board_time);
        index.push_back(r.index_time);
        words.push_back(r.words_time);
        cand.push_back(r.candidates);
        cmp.push_back(r.comparisons);
        match.push_back(r.matches);
        peak.push_back(r.peak_rss);
        cur.push_back(r.cur_rss);
        found.push_back(r.found);
        nf.push_back(r.notfound);
        tl.push_back(r.toolong);
        wmax.push_back(r.workers_max);
        wact.push_back(r.workers_active);
        share.push_back(r.share_max);
    }

    time_stats(total,  res.min_time,   res.max_time,   res.mean_time,   res.median_time,   res.stddev_time);
    time_stats(search, res.min_search, res.max_search, res.mean_search, res.median_search, res.stddev_search);

    res.median_candidates  = calculate_median(cand);
    res.median_comparisons = calculate_median(cmp);
    res.median_matches     = calculate_median(match);
    res.median_found       = calculate_median(found);
    res.median_notfound    = calculate_median(nf);
    res.median_toolong     = calculate_median(tl);
    res.median_workers_max = calculate_median(wmax);
    res.median_workers_active = calculate_median(wact);
    res.median_share_max   = calculate_median(share);
    res.median_collect     = calculate_median(collect);
    res.median_search_phase= calculate_median(search);
    res.median_aggregate   = calculate_median(aggr);
    res.median_board       = calculate_median(board);
    res.median_index       = calculate_median(index);
    res.median_words       = calculate_median(words);
    res.median_peak_rss    = calculate_median(peak);
    res.median_cur_rss     = calculate_median(cur);

    for (int i = 0; i < WS_DIR_COUNT; ++i) {
        std::vector<uint32_t> v;
        v.reserve(n);
        for (const auto& r : res.runs_data) v.push_back(r.dir[i]);
        res.dir_medians[i] = calculate_median(v);
    }

    const auto& f = res.runs_data.front();
    res.mode = f.mode; res.simd = f.simd; res.chunk = f.chunk;
    res.board_w = f.board_w; res.board_h = f.board_h;
    res.cells = f.cells; res.words_total = f.words_total;

    res.consistent = true;
    for (const auto& r : res.runs_data) {
        if (r.candidates != f.candidates || r.comparisons != f.comparisons ||
            r.matches != f.matches || r.found != f.found) { res.consistent = false; break; }
    }
}

// ==========================================
// MAIN UI
// ==========================================
int main() {
    std::vector<EngineConfig> engines;
    int warmups = 3, runs = 30;

    std::cout << "========================================\n";
    std::cout << " WORD SEARCH ENGINE BENCHMARK SYSTEM v1.0\n";
    std::cout << "========================================\n\n";

    int engine_num = 1;
    while (true) {
        std::cout << "Masukkan file executable engine (contoh ./engine ./engine_v2) #" << engine_num << ": ";
        std::string path; std::cin >> path;
        engines.push_back({path, "", ""});
        std::cout << "Tambahkan engine lain? (y/n): ";
        char choice; std::cin >> choice;
        if (choice != 'y' && choice != 'Y') break;
        engine_num++;
    }

    std::cout << "\n";
    for (size_t i = 0; i < engines.size(); ++i) {
        std::cout << "Board untuk Engine #" << (i + 1) << " (" << engines[i].path
                  << ") [gambar .jpg/.png atau file teks]: ";
        std::cin >> engines[i].board_file;
        std::cout << "Daftar kata untuk Engine #" << (i + 1) << ": ";
        std::cin >> engines[i].words_file;
    }

    std::cout << "\nJumlah warm-up: "; std::cin >> warmups;
    std::cout << "Jumlah benchmark runs: "; std::cin >> runs;
    if (warmups < 0) warmups = 0;
    if (runs < 1) runs = 1;
    std::cout << "\nMulai benchmark? (ketik 'continue'): ";
    std::string start_cmd; std::cin >> start_cmd;
    if (start_cmd != "continue") return 0;

    std::vector<BenchmarkResult> results;
    for (size_t i = 0; i < engines.size(); ++i) {
        std::cout << "\n--- Memulai Engine: " << engines[i].path << " ---\n";
        BenchmarkResult res = run_engine(engines[i].path, engines[i].board_file,
                                         engines[i].words_file, warmups, runs);
        calculate_stats(res);
        results.push_back(res);
    }

    std::cout << "\n\n========================================\n";
    std::cout << "         HASIL ANALISIS AKHIR           \n";
    std::cout << "========================================\n";

    for (const auto& res : results) {
        std::cout << "\nENGINE: " << res.engine_name << "\n";
        std::cout << "BOARD : " << res.board_file << "\n";
        std::cout << "WORDS : " << res.words_file << "\n";
        std::cout << "──────────────────────────\n";
        std::cout << "Runs       : " << runs << "\n";
        std::cout << "Success    : " << res.run_success << "\n";
        std::cout << "Failed     : " << res.run_failure << "\n";

        if (res.runs_data.empty()) {
            std::cout << "\n[GAGAL] Tidak ada waktu solve yang valid terekam.\n";
            continue;
        }

        std::cout << "Board      : " << res.board_w << " x " << res.board_h
                  << " (" << res.cells << " sel)\n";
        std::cout << "Kata       : " << res.words_total << "\n";
        std::cout << "Mode       : " << res.mode << " | SIMD: " << res.simd << "\n";
        std::cout << "Chunk      : " << res.chunk << "\n";
        std::cout << "Konsistensi: " << (res.consistent ? "OK (semua run identik)" : "BERBEDA ANTAR RUN") << "\n";

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n=== PERFORMANCE (Total solve) ===\n";
        std::cout << "Minimum    : " << res.min_time << " ms\n";
        std::cout << "Median     : " << res.median_time << " ms  <-- (Indikator Utama)\n";
        std::cout << "Mean       : " << res.mean_time << " ms\n";
        std::cout << "Maximum    : " << res.max_time << " ms\n";
        std::cout << "Std Dev    : " << res.stddev_time << " ms\n";

        std::cout << "\n=== PERFORMANCE (Parallel search saja) ===\n";
        std::cout << "Minimum    : " << res.min_search << " ms\n";
        std::cout << "Median     : " << res.median_search << " ms\n";
        std::cout << "Mean       : " << res.mean_search << " ms\n";
        std::cout << "Maximum    : " << res.max_search << " ms\n";
        std::cout << "Std Dev    : " << res.stddev_search << " ms\n";

        std::cout << std::setprecision(0);
        std::cout << "\n=== CORE SEARCH WORKLOAD (MEDIAN) ===\n";
        std::cout << "Kandidat posisi      : " << res.median_candidates << "\n";
        std::cout << "Pemeriksaan karakter : " << res.median_comparisons << "\n";
        std::cout << "Total kemunculan     : " << res.median_matches << "\n";
        std::cout << "Kata ditemukan       : " << res.median_found << "\n";
        std::cout << "Kata tidak ditemukan : " << res.median_notfound
                  << "  (TOO LONG: " << res.median_toolong << ")\n";
        std::cout << "Worker maks/kata     : " << res.median_workers_max << "\n";
        std::cout << "Worker aktif         : " << res.median_workers_active << "\n";
        std::cout << std::setprecision(1);
        std::cout << "Share beban terbesar : " << res.median_share_max << " %\n";

        std::cout << std::setprecision(3);
        std::cout << "\n=== PHASE TIMING (MEDIAN PER SOLVE) ===\n";
        std::cout << "Candidate collection : " << res.median_collect << " ms\n";
        std::cout << "Parallel search      : " << res.median_search_phase << " ms\n";
        std::cout << "Result aggregation   : " << res.median_aggregate << " ms\n";
        std::cout << "Board extraction     : " << res.median_board << " ms  (sekali di /load)\n";
        std::cout << "Index construction   : " << res.median_index << " ms  (sekali di /load)\n";
        std::cout << "Word list loading    : " << res.median_words << " ms  (sekali di /words)\n";

        std::cout << std::setprecision(0);
        std::cout << "\n=== DIRECTION IMPACT (MEDIAN PER SOLVE) ===\n";
        for (int i = 0; i < WS_DIR_COUNT; ++i)
            std::cout << "  " << std::left << std::setw(11) << WS_DIR_NAMES[i]
                      << std::right << ": " << res.dir_medians[i] << " kemunculan\n";

        std::cout << "\n=== MEMORY (MEDIAN) ===\n";
        std::cout << "Process Peak RSS     : " << res.median_peak_rss << " KB\n";
        std::cout << "Current RSS          : " << res.median_cur_rss << " KB\n";
    }

    // Ringkasan perbandingan antar engine
    if (results.size() > 1) {
        std::cout << "\n========================================\n";
        std::cout << "     PERBANDINGAN MEDIAN ANTAR ENGINE   \n";
        std::cout << "========================================\n";
        double base = 0.0;
        for (const auto& r : results)
            if (!r.runs_data.empty() && base == 0.0) base = r.median_time;
        std::cout << std::left << std::setw(28) << "ENGINE" << std::right
                  << std::setw(14) << "MEDIAN(ms)"
                  << std::setw(12) << "SEARCH(ms)"
                  << std::setw(10) << "SPEEDUP"
                  << std::setw(10) << "OK/RUN" << "\n";
        for (const auto& r : results) {
            std::cout << std::left << std::setw(28) << r.engine_name << std::right;
            if (r.runs_data.empty()) { std::cout << std::setw(14) << "-" << "\n"; continue; }
            std::cout << std::fixed << std::setprecision(3)
                      << std::setw(14) << r.median_time
                      << std::setw(12) << r.median_search_phase;
            if (base > 0 && r.median_time > 0)
                std::cout << std::setprecision(2) << std::setw(9) << (base / r.median_time) << "x";
            else std::cout << std::setw(10) << "-";
            std::cout << std::setw(6) << r.run_success << "/" << runs << "\n";
        }
    }
    std::cout << "\n========================================\n";
    return 0;
}
