// ============================================================================
//  WordSearchImageExtractor.cpp
//  WordSearchImageExtractor v1.0 — Implementation (NO main(), NO solver logic)
//  Revisi OpenCV 5 + temuan A-H + checklist 01-09 + fix grid papan kecil:
//   [01] config finite/ocrLanguage/enum + allowedScale langsung (tanpa loop)
//   [02] okupansi sel + komponen ganda + stray (toleransi 1 sel kosong)
//   [03] cek ulang keteraturan + rasio ukuran sel setelah snap batas garis
//   [04] MAX_CELLS di validateExtractionResult + penghitung OCR per sel
//   [05] huruf WordMatch == rawLetters; direction wajib >1 huruf; wajib A-Z
//   [06] laporan ditulis setelah status final + cek nilai balik
//   [07] dokumentasi maxInputPixels = batas pasca-decode
//   [08] tolak lineless berp perspektif kuat (deviasi baris/kolom)
//   [G1] kernel strip garis = setengah dimensi (batang huruf tak terhapus)
//   [G2] garis sejati wajib merentang >=60% dimensi (huruf bukan garis)
//   [G3] batas area komponen longgar utk papan sedikit sel
// ============================================================================
#include "WordSearchImageExtractor.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp> // WAJIB DI OPENCV 5 untuk getPerspectiveTransform
#include <tesseract/baseapi.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>

namespace wsimg {
namespace {
namespace fs = std::filesystem;

inline int iround(double v) { return static_cast<int>(std::lround(v)); }

// [F] Pisahkan interpolasi pembesaran vs pengecilan.
int resizeInterpolation(double scale, Interpolation preferred) {
    if (scale < 1.0) return cv::INTER_AREA;
    if (preferred == Interpolation::Lanczos4) return cv::INTER_LANCZOS4;
    return cv::INTER_CUBIC;
}
std::string stemOf(const std::string& path) { return fs::path(path).stem().string(); }
std::string outPath(const ExtractionConfig& cfg, const std::string& stem, const std::string& suffix) {
    return (fs::path(cfg.outputDirectory) / (stem + suffix)).string();
}
bool ensureDir(const std::string& dir) {
    std::error_code ec;
    if (dir.empty() || dir == ".") return true;
    fs::create_directories(dir, ec);
    return !ec;
}
ExtractionResult fail(const std::string& stage, const std::string& msg) {
    ExtractionResult r; r.success = false; r.failedStage = stage;
    r.errorMessage = "[" + stage + "] " + msg; return r;
}

// ------------------------- Quadrilateral ordering -------------------------
double quadSignedArea(const std::array<cv::Point2f,4>& q) {
    double a = 0.0;
    for (int i = 0; i < 4; ++i) {
        const auto& p = q[i]; const auto& n = q[(i + 1) % 4];
        a += (double)p.x * n.y - (double)n.x * p.y;
    }
    return a * 0.5;
}
bool quadValid(const std::array<cv::Point2f,4>& q) {
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            double dx = q[i].x - q[j].x, dy = q[i].y - q[j].y;
            if (dx * dx + dy * dy < 1e-4) return false;
        }
    if (std::abs(quadSignedArea(q)) < 1.0) return false;
    std::vector<cv::Point> pts;
    for (auto& p : q) pts.emplace_back(iround(p.x), iround(p.y));
    if (!cv::isContourConvex(pts)) return false;
    return true;
}
bool orderQuad(const std::vector<cv::Point2f>& in, std::array<cv::Point2f,4>& out) {
    if (in.size() != 4) return false;
    cv::Point2f c(0, 0);
    for (auto& p : in) c += p;
    c *= 0.25f;
    std::vector<std::pair<double, cv::Point2f>> ang;
    for (auto& p : in)
        ang.emplace_back(std::atan2((double)(p.y - c.y), (double)(p.x - c.x)), p);
    std::sort(ang.begin(), ang.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
    const double PI = 3.14159265358979323846, target = -3.0 * PI / 4.0;
    int anchor = 0; double best = 1e9;
    for (int i = 0; i < 4; ++i) {
        double dd = std::abs(ang[i].first - target);
        dd = std::min(dd, 2 * PI - dd);
        if (dd < best) { best = dd; anchor = i; }
    }
    for (int i = 0; i < 4; ++i) out[i] = ang[(anchor + i) % 4].second;
    if (quadSignedArea(out) < 0) std::swap(out[1], out[3]);
    return quadValid(out);
}

// ------------------------- Clustering & regularity ------------------------
std::vector<double> clusterPositions(std::vector<double> v, double tol) {
    std::sort(v.begin(), v.end());
    std::vector<double> groups, cur;
    for (double x : v) {
        if (cur.empty() || x - cur.back() <= tol) cur.push_back(x);
        else { groups.push_back(std::accumulate(cur.begin(), cur.end(), 0.0) / cur.size()); cur.clear(); cur.push_back(x); }
    }
    if (!cur.empty()) groups.push_back(std::accumulate(cur.begin(), cur.end(), 0.0) / cur.size());
    return groups;
}
bool spacingRegular(const std::vector<double>& pos, double maxRatio = 0.35) {
    if (pos.size() < 3) return true;
    std::vector<double> dd;
    for (size_t i = 1; i < pos.size(); ++i) dd.push_back(pos[i] - pos[i - 1]);
    double mean = std::accumulate(dd.begin(), dd.end(), 0.0) / dd.size();
    if (mean <= 0) return false;
    double maxdev = 0;
    for (double x : dd) maxdev = std::max(maxdev, std::abs(x - mean));
    return (maxdev / mean) < maxRatio;
}
// [03][G3] rasio ukuran sel terhadap median; grid 1 sel tidak bisa dinilai
bool cellSizesSane(const std::vector<double>& edges) {
    if (edges.size() < 2) return false;
    std::vector<double> d;
    for (size_t i = 1; i < edges.size(); ++i) {
        double w = edges[i] - edges[i - 1];
        if (w <= 0) return false;
        d.push_back(w);
    }
    if (d.size() < 2) return true;
    std::vector<double> s = d;
    std::sort(s.begin(), s.end());
    double med = s[s.size() / 2];
    if (med <= 0) return false;
    for (double x : d) if (x < 0.4 * med || x > 1.6 * med) return false;
    return true;
}

// ------------------------- Analisis pola grid karakter [A][B][E][02][08] ---
struct LetterGridInfo {
    int rows = 0, cols = 0;
    std::vector<double> rowC, colC;
    std::vector<cv::Point2f> centers;
    cv::Rect bounds;
    double rowDev = 0, colDev = 0;   // [08] deviasi pusat thd baris/kolom (skew)
};
// minOccupancy: ketat (>=0.90) utk penentuan dimensi layout; longgar (0.60)
// utk gate area papan / estimasi skala.
bool analyzeLetterGrid(const cv::Mat& gray, LetterGridInfo& info, double minOccupancy = 0.90) {
    cv::Mat bin;
    cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    // [G1] strip garis grid: kernel SETENGAH dimensi. Garis grid merentang
    // penuh citra sehingga tetap terhapus; batang huruf (<= 1/4 dimensi)
    // TIDAK pernah terhapus, termasuk pada papan hanya 2-3 baris/kolom.
    cv::Mat hor, ver, lines, notLines, clean;
    int hk = std::max(15, gray.cols / 2), vk = std::max(15, gray.rows / 2);
    cv::morphologyEx(bin, hor, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
    cv::morphologyEx(bin, ver, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
    cv::bitwise_or(hor, ver, lines);
    cv::bitwise_not(lines, notLines);
    cv::bitwise_and(bin, notLines, clean);
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(clean, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE); // [B]
    const double imgArea = (double)gray.cols * gray.rows;
    std::vector<cv::Rect> rects;
    std::vector<double> heights;
    for (auto& c : cs) {
        double a = cv::contourArea(c);
        // [G3] batas atas longgar: pada papan sedikit sel, satu huruf mencakup
        // porsi citra yang besar. Filter tinggi & rasio tetap menyaring blob.
        if (a < imgArea * 2e-5 || a > imgArea * 0.10) continue;
        cv::Rect r = cv::boundingRect(c);
        if (r.height < gray.rows * 0.01 || r.height > gray.rows * 0.25) continue;
        double aspect = r.width / (double)std::max(1, r.height);
        if (aspect < 0.1 || aspect > 2.5) continue;                 // [B] rasio
        rects.push_back(r); heights.push_back(r.height);
    }
    if (rects.size() < 4) return false;
    std::sort(heights.begin(), heights.end());
    double medH = heights[heights.size() / 2];
    // [B] merge komponen yang jelas berasal dari satu karakter
    std::vector<cv::Rect> merged;
    int pad = std::max(2, iround(medH * 0.2));
    for (auto& r : rects) {
        bool into = false;
        for (auto& m : merged) {
            cv::Rect exp(m.x - pad, m.y - pad, m.width + 2 * pad, m.height + 2 * pad);
            if ((exp & r).area() > 0) { m = m | r; into = true; break; }
        }
        if (!into) merged.push_back(r);
    }
    if (merged.size() < 4) return false;
    std::vector<double> hs, ws, ys, xs;
    cv::Rect uni; bool has = false;
    for (auto& r : merged) {
        info.centers.emplace_back(r.x + r.width * 0.5f, r.y + r.height * 0.5f);
        hs.push_back(r.height); ws.push_back(r.width);
        ys.push_back(r.y + r.height * 0.5); xs.push_back(r.x + r.width * 0.5);
        uni = has ? (uni | r) : r; has = true;
    }
    std::sort(hs.begin(), hs.end()); std::sort(ws.begin(), ws.end());
    double mH = hs[hs.size() / 2], mW = ws[ws.size() / 2];
    info.rowC = clusterPositions(ys, mH * 0.6);
    info.colC = clusterPositions(xs, mW * 0.6);
    info.rows = (int)info.rowC.size(); info.cols = (int)info.colC.size();
    if (info.rows < 2 || info.cols < 2) return false;
    if (info.rows > MAX_ROWS || info.cols > MAX_COLS) return false;
    if (!spacingRegular(info.rowC, 0.20) || !spacingRegular(info.colC, 0.20)) return false; // [B] ketat
    double n = (double)info.centers.size();
    double grid = (double)info.rows * info.cols;
    if (n < 0.6 * grid || n > 1.4 * grid) return false;             // [B] fill-ratio
    // [02] okupansi tiap posisi sel + deteksi komponen ganda + stray + skew
    double rowSp = (info.rows >= 2) ? (info.rowC.back() - info.rowC.front()) / (info.rows - 1) : mH;
    double colSp = (info.cols >= 2) ? (info.colC.back() - info.colC.front()) / (info.cols - 1) : mW;
    double tolR = std::max(1.0, rowSp * 0.40), tolC = std::max(1.0, colSp * 0.40);
    std::vector<int> occ(info.rows * info.cols, 0);
    int unassigned = 0;
    for (auto& p : info.centers) {
        int br = -1, bc = -1; double bd = 1e18;
        for (int r = 0; r < info.rows; ++r)
            for (int c = 0; c < info.cols; ++c) {
                double dx = p.x - info.colC[c], dy = p.y - info.rowC[r];
                if (std::abs(dx) <= tolC && std::abs(dy) <= tolR) {
                    double d = dx * dx + dy * dy;
                    if (d < bd) { bd = d; br = r; bc = c; }
                }
            }
        if (br < 0) { unassigned++; continue; }
        occ[br * info.cols + bc]++;
        info.rowDev = std::max(info.rowDev, std::abs(p.y - info.rowC[br]));
        info.colDev = std::max(info.colDev, std::abs(p.x - info.colC[bc]));
    }
    int occupied = 0, doubles = 0;
    for (int v : occ) { if (v >= 1) occupied++; if (v >= 2) doubles++; }
    // [02] toleransi maksimal 1 sel kosong: karakter tak terbaca adalah urusan
    // OCR (OCR_VALIDATION), bukan alasan menolak dimensi grid.
    double required = minOccupancy * grid;
    if (minOccupancy >= 0.90) required = std::min(required, grid - 1.0);
    if (occupied < required) return false;
    if (minOccupancy >= 0.90) { if (doubles > 0 || unassigned > 0) return false; }
    info.bounds = uni;
    return true;
}

// [A-fix] Gate pola-grid di ruang RECTIFIED kandidat (longgar: hanya pola).
bool quadHasGridPattern(const cv::Mat& gray, const std::array<cv::Point2f,4>& q) {
    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        double dx = (double)a.x - b.x, dy = (double)a.y - b.y; return std::sqrt(dx * dx + dy * dy);
    };
    int w = (int)std::lround(std::max(dist(q[0], q[1]), dist(q[3], q[2])));
    int h = (int)std::lround(std::max(dist(q[0], q[3]), dist(q[1], q[2])));
    if (w < 8 || h < 8 || w > 4000 || h > 4000) return false;
    std::vector<cv::Point2f> src(q.begin(), q.end());
    std::vector<cv::Point2f> dst = { {0,0},{(float)w,0},{(float)w,(float)h},{0,(float)h} };
    cv::Mat H = cv::getPerspectiveTransform(src, dst);
    cv::Mat rect;
    cv::warpPerspective(gray, rect, H, cv::Size(w, h), cv::INTER_CUBIC);
    LetterGridInfo gi;
    return analyzeLetterGrid(rect, gi, 0.60);
}

// ------------------------- Board detection: tanpa garis [A][08] -----------
bool detectBoardByContent(const cv::Mat& analysis, const ExtractionConfig& cfg,
                          std::array<cv::Point2f,4>& quad) {
    cv::Mat gray;
    cv::cvtColor(analysis, gray, cv::COLOR_BGR2GRAY);
    LetterGridInfo gi;
    if (!analyzeLetterGrid(gray, gi, 0.60)) return false;  // wajib pola grid
    // [08] tolak lineless berp perspektif kuat: baris/kolom tidak lurus
    double rowSp = (gi.rows >= 2) ? (gi.rowC.back() - gi.rowC.front()) / (gi.rows - 1) : 1.0;
    double colSp = (gi.cols >= 2) ? (gi.colC.back() - gi.colC.front()) / (gi.cols - 1) : 1.0;
    if (gi.rowDev > 0.5 * rowSp || gi.colDev > 0.5 * colSp) return false;
    const double imgArea = (double)analysis.cols * analysis.rows;
    int mx = std::max(2, gi.bounds.width / 20), my = std::max(2, gi.bounds.height / 20);
    cv::Rect box(std::max(0, gi.bounds.x - mx), std::max(0, gi.bounds.y - my),
                 gi.bounds.width + 2 * mx, gi.bounds.height + 2 * my);
    box &= cv::Rect(0, 0, analysis.cols, analysis.rows);
    if ((double)box.width * box.height < cfg.minBoardAreaRatio * imgArea) return false;
    quad = { cv::Point2f((float)box.x, (float)box.y),
             cv::Point2f((float)(box.x + box.width), (float)box.y),
             cv::Point2f((float)(box.x + box.width), (float)(box.y + box.height)),
             cv::Point2f((float)box.x, (float)(box.y + box.height)) };
    return quadValid(quad);
}

// ------------------------- Board detection [A] ----------------------------
bool detectBoardQuad(const cv::Mat& analysis, const ExtractionConfig& cfg,
                     std::array<cv::Point2f,4>& quad) {
    cv::Mat gray, blur, bin, closed;
    cv::cvtColor(analysis, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);
    cv::adaptiveThreshold(blur, bin, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 15, 2);
    cv::Mat kClose = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::morphologyEx(bin, closed, cv::MORPH_CLOSE, kClose);
    cv::Mat kDil = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
    cv::morphologyEx(closed, closed, cv::MORPH_DILATE, kDil);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double imgArea = (double)analysis.cols * analysis.rows;
    const double minArea = cfg.minBoardAreaRatio * imgArea;
    double bestScore = -1.0; bool found = false;
    std::vector<cv::Point> bestContour;
    for (const auto& ct : contours) {
        double area = cv::contourArea(ct);
        if (area < minArea) continue;
        double peri = cv::arcLength(ct, true);
        std::vector<cv::Point> approx;
        cv::approxPolyDP(ct, approx, 0.02 * peri, true);
        if (approx.size() == 4) {
            std::vector<cv::Point2f> pts;
            for (auto& p : approx) pts.emplace_back((float)p.x, (float)p.y);
            std::array<cv::Point2f,4> q;
            if (orderQuad(pts, q) && area > bestScore && quadHasGridPattern(gray, q)) {
                bestScore = area; quad = q; found = true;
            }
        }
        if (area > bestScore) { bestScore = area; bestContour = ct; }
    }
    if (found) return true;                                     // 1) bingkai/grid berpola
    if (detectBoardByContent(analysis, cfg, quad)) return true; // 2) tanpa garis (pola grid)
    // 3) minAreaRect HANYA bila rasio masuk akal DAN region berpola grid [A]
    if (!bestContour.empty() && cv::contourArea(bestContour) >= minArea) {
        cv::RotatedRect rr = cv::minAreaRect(bestContour);
        double mn = std::min(rr.size.width, rr.size.height);
        double mx = std::max(rr.size.width, rr.size.height);
        if (mn > 0 && mx / mn <= 4.0) {
            cv::Point2f pts[4]; rr.points(pts);
            std::vector<cv::Point2f> v(pts, pts + 4);
            std::array<cv::Point2f,4> q;
            if (orderQuad(v, q) && quadHasGridPattern(gray, q)) { quad = q; return true; }
        }
    }
    return false;
}

// ------------------------- Grid: garis kotak [03][G2] ---------------------
bool detectGridLines(const cv::Mat& gray, std::vector<double>& rowEdges, std::vector<double>& colEdges) {
    cv::Mat bin;
    cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    int hk = std::max(15, gray.cols / 12), vk = std::max(15, gray.rows / 12);
    cv::Mat kh = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1));
    cv::Mat kv = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk));
    cv::Mat hor, ver;
    cv::morphologyEx(bin, hor, cv::MORPH_OPEN, kh);
    cv::morphologyEx(bin, ver, cv::MORPH_OPEN, kv);
    std::vector<std::vector<cv::Point>> hc, vc;
    cv::findContours(hor, hc, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::findContours(ver, vc, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<double> ys, xs;
    // [G2] garis sejati harus MERENTANG sebagian besar dimensi citra;
    // batang/bilah huruf jauh lebih pendek -> tidak dihitung sebagai garis.
    const double minSpanX = 0.60 * gray.cols;
    const double minSpanY = 0.60 * gray.rows;
    for (auto& c : hc) { auto r = cv::boundingRect(c); if (r.width >= minSpanX) ys.push_back(r.y + r.height * 0.5); }
    for (auto& c : vc) { auto r = cv::boundingRect(c); if (r.height >= minSpanY) xs.push_back(r.x + r.width * 0.5); }
    rowEdges = clusterPositions(ys, std::max(4.0, gray.rows * 0.012));
    colEdges = clusterPositions(xs, std::max(4.0, gray.cols * 0.012));
    if (rowEdges.size() < 2 || colEdges.size() < 2) return false;
    if (rowEdges.size() > (size_t)MAX_ROWS + 1 || colEdges.size() > (size_t)MAX_COLS + 1) return false;
    if (!spacingRegular(rowEdges) || !spacingRegular(colEdges)) return false;
    rowEdges.front() = 0.0; rowEdges.back() = gray.rows;
    colEdges.front() = 0.0; colEdges.back() = gray.cols;
    // [03] cek ULANG setelah snap batas terluar: keteraturan + rasio ukuran sel
    if (!spacingRegular(rowEdges, 0.35) || !spacingRegular(colEdges, 0.35)) return false;
    if (!cellSizesSane(rowEdges) || !cellSizesSane(colEdges)) return false;
    return true;
}

// ------------------------- Grid: tanpa garis (layout) [B][02] -------------
bool detectGridLayout(const cv::Mat& gray, std::vector<double>& rowEdges, std::vector<double>& colEdges) {
    LetterGridInfo gi;
    if (!analyzeLetterGrid(gray, gi)) return false;   // okupansi ketat; ambigu -> gagal
    auto edgesFromCenters = [](const std::vector<double>& c, double extent, double spacing) {
        std::vector<double> e;
        if (c.empty()) return e;
        e.push_back(std::max(0.0, c.front() - spacing * 0.5));
        for (size_t i = 1; i < c.size(); ++i) e.push_back((c[i - 1] + c[i]) * 0.5);
        e.push_back(std::min(extent, c.back() + spacing * 0.5));
        return e;
    };
    double rowSpacing = (gi.rowC.size() >= 2) ? (gi.rowC.back() - gi.rowC.front()) / (gi.rowC.size() - 1) : gray.rows * 0.2;
    double colSpacing = (gi.colC.size() >= 2) ? (gi.colC.back() - gi.colC.front()) / (gi.colC.size() - 1) : gray.cols * 0.2;
    rowEdges = edgesFromCenters(gi.rowC, gray.rows, rowSpacing);
    colEdges = edgesFromCenters(gi.colC, gray.cols, colSpacing);
    return rowEdges.size() >= 2 && colEdges.size() >= 2;
}
std::vector<double> uniformEdges(int n, double extent) {
    std::vector<double> e(n + 1);
    for (int i = 0; i <= n; ++i) e[i] = extent * i / n;
    return e;
}

// ------------------------- Normalisasi sel --------------------------------
cv::Mat normalizeCell(const cv::Mat& roi, int variant) {
    cv::Mat gray;
    if (roi.channels() == 3) cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
    else gray = roi.clone();
    cv::Mat blur;
    cv::GaussianBlur(gray, blur, cv::Size(3, 3), 0);
    cv::Mat bin;
    if (variant == 1)
        cv::adaptiveThreshold(blur, bin, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 21, 8);
    else
        cv::threshold(blur, bin, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    if (cv::countNonZero(bin) > (bin.total() / 2)) cv::bitwise_not(bin, bin);
    cv::Mat k2 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
    cv::morphologyEx(bin, bin, cv::MORPH_OPEN, k2);
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(bin, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double roiArea = (double)bin.cols * bin.rows;
    cv::Rect bbox; bool has = false;
    for (auto& c : cs) {
        if (cv::contourArea(c) < roiArea * 0.004) continue;
        cv::Rect r = cv::boundingRect(c);
        bbox = has ? (bbox | r) : r; has = true;
    }
    if (!has) return cv::Mat();
    bbox &= cv::Rect(0, 0, bin.cols, bin.rows);
    if (bbox.width < 2 || bbox.height < 2) return cv::Mat();
    cv::Mat text = bin(bbox);
    cv::Mat canvas(bbox.size(), CV_8UC1, cv::Scalar(255));
    canvas.setTo(cv::Scalar(0), text);
    int pad = std::max(8, (int)(bbox.height * (variant == 2 ? 0.45 : 0.25)));
    cv::Mat padded;
    cv::copyMakeBorder(canvas, padded, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(255));
    int targetH = 96;
    int newW = std::max(8, (int)std::lround(targetH * (padded.cols / (double)padded.rows)));
    cv::Mat out;
    cv::resize(padded, out, cv::Size(newW, targetH), 0, 0, cv::INTER_CUBIC);
    return out;
}

// ------------------------- OCR satu karakter ------------------------------
struct OcrChar { char ch = '\0'; double conf = 0.0; };
OcrChar ocrSingleChar(tesseract::TessBaseAPI& api, const cv::Mat& m) {
    OcrChar r;
    if (m.empty()) return r;
    cv::Mat cont = m.isContinuous() ? m : m.clone();
    api.SetImage(cont.data, cont.cols, cont.rows, 1, cont.cols);
    if (api.Recognize(nullptr) != 0) return r;
    char* text = api.GetUTF8Text();
    float conf = api.MeanTextConf();
    if (text) {
        for (const char* p = text; *p; ++p) {
            char c = *p;
            if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
            if (c >= 'A' && c <= 'Z') { r.ch = c; break; }
        }
        delete[] text;
    }
    r.conf = (double)conf;
    return r;
}

// ------------------------- Validasi WordMatch [H][05] ---------------------
std::string dirName(int dr, int dc) {
    if (dr == 0 && dc == 1) return "RIGHT";
    if (dr == 0 && dc == -1) return "LEFT";
    if (dr == -1 && dc == 0) return "UP";
    if (dr == 1 && dc == 0) return "DOWN";
    if (dr == -1 && dc == 1) return "UP_RIGHT";
    if (dr == -1 && dc == -1) return "UP_LEFT";
    if (dr == 1 && dc == 1) return "DOWN_RIGHT";
    if (dr == 1 && dc == -1) return "DOWN_LEFT";
    return "";
}
bool validateWordMatch(const ExtractionResult& ex, const WordMatch& m, std::string& err) {
    if (m.word.empty()) { err = "word kosong"; return false; }
    if (m.cellIndices.empty()) { err = "cellIndices kosong"; return false; }
    if (m.cellIndices.size() != m.word.size()) { err = "jumlah indeks != panjang kata"; return false; }
    std::vector<bool> seen(ex.cells.size(), false);
    int pr = 0, pc = 0, edr = 0, edc = 0;
    for (size_t k = 0; k < m.cellIndices.size(); ++k) {
        int idx = m.cellIndices[k];
        if (idx < 0 || idx >= (int)ex.cells.size()) { err = "indeks sel di luar batas"; return false; }
        if (seen[idx]) { err = "indeks sel berulang dalam satu kata"; return false; }
        seen[idx] = true;
        // [05] huruf kata harus sama dengan isi papan & ternormalisasi A-Z
        char wc = m.word[k];
        if (wc < 'A' || wc > 'Z') { err = "huruf WordMatch harus A-Z (kapital)"; return false; }
        if (idx >= (int)ex.rawLetters.size() || wc != ex.rawLetters[idx]) {
            err = "huruf WordMatch tidak cocok dengan rawLetters"; return false;
        }
        const auto& g = ex.cells[idx];
        if (k == 0 && (g.row != m.startRow || g.col != m.startCol)) { err = "koordinat awal tidak cocok"; return false; }
        if (k + 1 == m.cellIndices.size() && (g.row != m.endRow || g.col != m.endCol)) { err = "koordinat akhir tidak cocok"; return false; }
        if (k > 0) {
            int dr = g.row - pr, dc = g.col - pc;
            if (std::abs(dr) > 1 || std::abs(dc) > 1 || (dr == 0 && dc == 0)) { err = "langkah indeks bukan garis lurus"; return false; }
            if (k == 1) { edr = dr; edc = dc; }
            else if (dr != edr || dc != edc) { err = "arah tidak konsisten sepanjang kata"; return false; }
        }
        pr = g.row; pc = g.col;
    }
    if (m.cellIndices.size() >= 2) {
        int dr = ex.cells[m.cellIndices[1]].row - ex.cells[m.cellIndices[0]].row;
        int dc = ex.cells[m.cellIndices[1]].col - ex.cells[m.cellIndices[0]].col;
        std::string expect = dirName(dr, dc);
        // [05] direction WAJIB cocok untuk kata >1 huruf
        if (m.direction != expect) { err = "direction tidak cocok dengan urutan indeks"; return false; }
    }
    return true;
}
} // anonymous namespace

// ============================ VALIDASI CONFIG [C][01] ======================
bool validateExtractionConfig(const ExtractionConfig& cfg, std::string& error) {
    // [01] semua parameter numerik harus finite (tolak NaN / infinity)
    if (!std::isfinite(cfg.maxScale) || !std::isfinite(cfg.minOcrConfidence) ||
        !std::isfinite(cfg.cellMarginRatio) || !std::isfinite(cfg.minBoardAreaRatio)) {
        error = "parameter numerik harus finite"; return false;
    }
    if (cfg.ocrLanguage.empty()) { error = "ocrLanguage tidak boleh kosong"; return false; }
    int gm = (int)cfg.gridDetectionMode;
    if (gm < 0 || gm > 3) { error = "gridDetectionMode tidak valid"; return false; }
    int ip = (int)cfg.interpolation;
    if (ip < 0 || ip > 2) { error = "interpolation tidak valid"; return false; }
    if (cfg.maxInputPixels == 0) { error = "maxInputPixels harus > 0"; return false; }
    if (cfg.targetCellPixels <= 0) { error = "targetCellPixels harus > 0"; return false; }
    if (cfg.maxScale < 1.0) { error = "maxScale harus >= 1"; return false; }
    if (cfg.maxOutputSide <= 0) { error = "maxOutputSide harus > 0"; return false; }
    if (cfg.maxOutputPixels == 0) { error = "maxOutputPixels harus > 0"; return false; }
    if (cfg.preDetectMaxSide <= 0) { error = "preDetectMaxSide harus > 0"; return false; }
    if (cfg.preDetectMinSide <= 0) { error = "preDetectMinSide harus > 0"; return false; }
    if (cfg.preDetectMinSide > cfg.preDetectMaxSide) { error = "preDetectMinSide > preDetectMaxSide"; return false; }
    if (cfg.minOcrConfidence < 0.0 || cfg.minOcrConfidence > 100.0) { error = "minOcrConfidence harus 0..100"; return false; }
    if (cfg.cellMarginRatio < 0.0 || cfg.cellMarginRatio >= 0.5) { error = "cellMarginRatio harus [0, 0.5)"; return false; }
    if (cfg.minBoardAreaRatio <= 0.0 || cfg.minBoardAreaRatio >= 1.0) { error = "minBoardAreaRatio harus (0, 1)"; return false; }
    if (cfg.rowsOverride < 0 || cfg.colsOverride < 0) { error = "override tidak boleh negatif"; return false; }
    if ((cfg.rowsOverride > 0) != (cfg.colsOverride > 0)) { error = "rowsOverride & colsOverride harus berpasangan"; return false; }
    if (cfg.rowsOverride > MAX_ROWS || cfg.colsOverride > MAX_COLS) { error = "override melebihi MAX_ROWS/MAX_COLS"; return false; }
    std::uint64_t total = (std::uint64_t)cfg.rowsOverride * (std::uint64_t)cfg.colsOverride;
    if (total > (std::uint64_t)MAX_CELLS) { error = "override melebihi MAX_CELLS"; return false; }
    error.clear();
    return true;
}

// ============================ VALIDASI HASIL [G][04] =======================
bool validateExtractionResult(const ExtractionResult& r, std::string& error) {
    if (r.rows <= 0 || r.columns <= 0) { error = "dimensi tidak valid"; return false; }
    if (r.rows > MAX_ROWS || r.columns > MAX_COLS) { error = "dimensi melebihi batas"; return false; }
    // [04] MAX_CELLS juga enforced di sini (hasil buatan luar tetap ditolak)
    std::uint64_t totalCells = (std::uint64_t)r.rows * (std::uint64_t)r.columns;
    if (totalCells > (std::uint64_t)MAX_CELLS) { error = "jumlah sel melebihi MAX_CELLS"; return false; }
    if (r.cellCount != r.rows * r.columns) { error = "cellCount != rows*cols"; return false; }
    if ((int)r.cells.size() != r.cellCount) { error = "jumlah geometry != cellCount"; return false; }
    if ((int)r.ocr.size() != r.cellCount) { error = "jumlah ocr != cellCount"; return false; }
    if (r.recognizedCount + r.uncertainCount != r.cellCount) { error = "recognized+uncertain != cellCount"; return false; }
    int actualValid = 0, actualUncertain = 0;
    for (int i = 0; i < r.cellCount; ++i) {
        const auto& g = r.cells[i]; const auto& o = r.ocr[i];
        if (g.row < 0 || g.row >= r.rows || g.col < 0 || g.col >= r.columns) { error = "koordinat sel di luar batas"; return false; }
        if (o.row < 0 || o.row >= r.rows || o.col < 0 || o.col >= r.columns) { error = "koordinat ocr di luar batas"; return false; }
        if (g.index < 0 || g.index >= r.cellCount || o.index < 0 || o.index >= r.cellCount) { error = "index di luar batas"; return false; }
        int expect = g.row * r.columns + g.col;
        if (g.index != expect || o.index != expect) { error = "index bukan row-major"; return false; }
        if (o.row != g.row || o.col != g.col) { error = "ocr/geometry row-col tidak cocok"; return false; }
        if (o.isValid == o.isUncertain) { error = "status OCR tidak konsisten (isValid != !isUncertain)"; return false; }
        if (o.isValid) actualValid++; else actualUncertain++;
        if (r.success && (!o.isValid || o.isUncertain || o.character < 'A' || o.character > 'Z')) {
            error = "sel tidak valid pada hasil sukses"; return false;
        }
    }
    // [04] penghitung harus cocok dengan status per sel, bukan sekadar jumlah
    if (actualValid != r.recognizedCount || actualUncertain != r.uncertainCount) {
        error = "penghitung OCR tidak cocok dengan status per sel"; return false;
    }
    if (r.uncertainCount > 0 && r.success) { error = "success tidak boleh true bila ada sel uncertain"; return false; }
    if (r.success) {
        if (!validateRawLetters(r.rawLetters, r.rows, r.columns)) { error = "rawLetters tidak memenuhi rows*cols A-Z"; return false; }
        if (r.uncertainCount != 0) { error = "success dengan uncertain"; return false; }
    }
    error.clear();
    return true;
}

bool writeExtractionReport(const ExtractionResult& r, const std::string& path) {
    std::ofstream f(path);
    if (!f) return false;
    f << "success=" << (r.success ? 1 : 0) << "\nfailedStage=" << r.failedStage
      << "\nerror=" << r.errorMessage << "\nrows=" << r.rows << " cols=" << r.columns
      << " cellCount=" << r.cellCount << "\nrecognized=" << r.recognizedCount
      << " uncertain=" << r.uncertainCount << "\norder=" << r.dataOrder
      << "\ndimensionsEstimated=" << (r.dimensionsEstimated ? 1 : 0)
      << "\ngridFromLines=" << (r.gridFromLines ? 1 : 0)
      << "\nenlargementScale=" << r.enlargementScale << "\nrawLetters=" << r.rawLetters << "\ncells:\n";
    for (const auto& o : r.ocr)
        f << "  idx=" << o.index << " r=" << o.row << " c=" << o.col
          << " ch=" << (o.isValid ? o.character : '?') << " conf=" << o.confidence
          << " valid=" << (o.isValid ? 1 : 0) << " uncertain=" << (o.isUncertain ? 1 : 0) << "\n";
    return f.good();
}

// ============================ EKSTRAKSI ====================================
ExtractionResult extractWordSearchImage(const std::string& imagePath, const ExtractionConfig& cfg) {
    // [C] validasi konfigurasi SEBELUM imread & proses lain
    std::string cfgErr;
    if (!validateExtractionConfig(cfg, cfgErr)) return fail("CONFIG", cfgErr);

    if (!fs::exists(imagePath)) return fail("INPUT", "file tidak ditemukan: " + imagePath);
    if (!isSupportedImageExt(imagePath)) return fail("INPUT", "format tidak didukung (wajib jpg/jpeg/png): " + imagePath);
    if (!ensureDir(cfg.outputDirectory)) return fail("OUTPUT", "tidak dapat membuat output directory: " + cfg.outputDirectory);

    cv::Mat original = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (original.empty() || original.cols <= 0 || original.rows <= 0)
        return fail("INPUT", "gambar rusak / kosong / gagal dibaca: " + imagePath);
    if (original.channels() != 3) return fail("INPUT", "jumlah channel tidak sesuai IMREAD_COLOR");
    // [07] batas pasca-decode: citra sudah dialokasikan oleh imread di atas.
    if ((std::uint64_t)original.cols * original.rows > cfg.maxInputPixels)
        return fail("INPUT", "ukuran gambar melampaui maxInputPixels");

    const std::string stem = stemOf(imagePath);
    ExtractionResult res;
    res.originalImagePath = outPath(cfg, stem, "_original.png");
    if (!cv::imwrite(res.originalImagePath, original)) return fail("OUTPUT", "gagal menulis gambar original");

    double maxSide = std::max(original.cols, original.rows);
    double analysisScale = 1.0;
    if (maxSide > cfg.preDetectMaxSide) analysisScale = cfg.preDetectMaxSide / maxSide;
    else if (maxSide < cfg.preDetectMinSide) analysisScale = cfg.preDetectMinSide / maxSide;
    cv::Mat analysis;
    if (std::abs(analysisScale - 1.0) < 1e-6) analysis = original;
    else cv::resize(original, analysis, cv::Size(), analysisScale, analysisScale,
                    resizeInterpolation(analysisScale, cfg.interpolation)); // [F]

    std::array<cv::Point2f,4> quadAnalysis;
    if (!detectBoardQuad(analysis, cfg, quadAnalysis)) return fail("BOARD_DETECTION", "area papan tidak ditemukan");
    std::array<cv::Point2f,4> quadOriginal;
    for (int i = 0; i < 4; ++i)
        quadOriginal[i] = cv::Point2f(quadAnalysis[i].x / (float)analysisScale, quadAnalysis[i].y / (float)analysisScale);
    if (!quadValid(quadOriginal)) return fail("CORNERS", "empat sudut papan tidak valid");
    res.boardCornersOriginal = quadOriginal;

    auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        double dx = (double)a.x - b.x, dy = (double)a.y - b.y; return std::sqrt(dx * dx + dy * dy);
    };
    double wTop = dist(quadOriginal[0], quadOriginal[1]);
    double wBot = dist(quadOriginal[3], quadOriginal[2]);
    double hLeft = dist(quadOriginal[0], quadOriginal[3]);
    double hRight = dist(quadOriginal[1], quadOriginal[2]);
    int rw = std::max(2, (int)std::lround(std::max(wTop, wBot)));
    int rh = std::max(2, (int)std::lround(std::max(hLeft, hRight)));
    std::vector<cv::Point2f> srcQuad(quadOriginal.begin(), quadOriginal.end());
    std::vector<cv::Point2f> dstQuad = {
        cv::Point2f(0, 0), cv::Point2f((float)rw, 0),
        cv::Point2f((float)rw, (float)rh), cv::Point2f(0, (float)rh) };
    cv::Mat persp = cv::getPerspectiveTransform(srcQuad, dstQuad);
    cv::Mat rectified;
    cv::warpPerspective(original, rectified, persp, cv::Size(rw, rh), resizeInterpolation(1.0, cfg.interpolation));
    if (rectified.empty()) return fail("PERSPECTIVE", "koreksi perspektif gagal");
    res.perspectiveTransform = persp;
    res.inversePerspectiveTransform = persp.inv();
    res.rectifiedSize = rectified.size();
    res.rectifiedImagePath = outPath(cfg, stem, "_rectified.png");
    if (!cv::imwrite(res.rectifiedImagePath, rectified)) return fail("OUTPUT", "gagal menulis gambar rectified");

    // [E] estimasi ukuran sel awal: override -> garis -> komponen karakter -> konservatif
    cv::Mat rectGray;
    cv::cvtColor(rectified, rectGray, cv::COLOR_BGR2GRAY);
    double scale = 1.0;
    if (cfg.rowsOverride > 0 && cfg.colsOverride > 0) {
        double cellW = rw / (double)cfg.colsOverride, cellH = rh / (double)cfg.rowsOverride;
        scale = computeEnlargementScale(cellW, cellH, cfg.targetCellPixels, cfg.maxScale);
    } else {
        std::vector<double> re, ce;
        if (detectGridLines(rectGray, re, ce)) {
            double cellW = rw / (double)(ce.size() - 1), cellH = rh / (double)(re.size() - 1);
            scale = computeEnlargementScale(cellW, cellH, cfg.targetCellPixels, cfg.maxScale);
        } else {
            LetterGridInfo gi;
            if (analyzeLetterGrid(rectGray, gi, 0.60)) {
                double cellW = rw / (double)gi.cols, cellH = rh / (double)gi.rows;
                scale = computeEnlargementScale(cellW, cellH, cfg.targetCellPixels, cfg.maxScale);
            } else {
                scale = std::max(1.0, std::min(2.0, cfg.maxScale)); // konservatif
            }
        }
    }
    // [01] batas output dihitung LANGSUNG (tanpa loop pengurangan berulang)
    double scaleBySide = cfg.maxOutputSide / (double)std::max(rw, rh);
    double scaleByPixels = std::sqrt((double)cfg.maxOutputPixels / ((double)rw * rh));
    double allowedScale = std::min({cfg.maxScale, scaleBySide, scaleByPixels});
    if (allowedScale < 1.0)
        return fail("ENLARGEMENT", "gambar melampaui batas output bahkan pada skala 1x");
    scale = std::min(scale, allowedScale);
    cv::Mat enlarged;
    if (std::abs(scale - 1.0) < 1e-6) enlarged = rectified;
    else cv::resize(rectified, enlarged, cv::Size(), scale, scale, resizeInterpolation(scale, cfg.interpolation)); // [F]
    res.enlargementScale = scale;
    res.enlargedSize = enlarged.size();
    res.enlargedImagePath = outPath(cfg, stem, "_enlarged.png");
    if (!cv::imwrite(res.enlargedImagePath, enlarged)) return fail("OUTPUT", "gagal menulis gambar enlarged");
    cv::Mat enGray;
    cv::cvtColor(enlarged, enGray, cv::COLOR_BGR2GRAY);

    std::vector<double> rowEdges, colEdges;
    bool gridOk = false;
    res.dimensionsEstimated = false; res.gridFromLines = false;
    if (cfg.rowsOverride > 0 && cfg.colsOverride > 0 &&
        (cfg.gridDetectionMode == GridDetectionMode::Manual || cfg.gridDetectionMode == GridDetectionMode::Auto)) {
        rowEdges = uniformEdges(cfg.rowsOverride, enGray.rows);
        colEdges = uniformEdges(cfg.colsOverride, enGray.cols);
        gridOk = true;
    } else if (cfg.gridDetectionMode == GridDetectionMode::Manual) {
        return fail("GRID", "mode Manual memerlukan rowsOverride & colsOverride");
    } else {
        bool tryLines = (cfg.gridDetectionMode == GridDetectionMode::Auto || cfg.gridDetectionMode == GridDetectionMode::Lines);
        bool tryLayout = (cfg.gridDetectionMode == GridDetectionMode::Auto || cfg.gridDetectionMode == GridDetectionMode::Layout);
        if (tryLines && detectGridLines(enGray, rowEdges, colEdges)) { gridOk = true; res.gridFromLines = true; }
        else if (tryLayout && detectGridLayout(enGray, rowEdges, colEdges)) { gridOk = true; res.dimensionsEstimated = true; }
        else if (cfg.rowsOverride > 0 && cfg.colsOverride > 0) {
            rowEdges = uniformEdges(cfg.rowsOverride, enGray.rows);
            colEdges = uniformEdges(cfg.colsOverride, enGray.cols);
            gridOk = true; res.dimensionsEstimated = true;
        }
    }
    if (!gridOk) return fail("GRID", "dimensi grid tidak dapat ditentukan (ambigu; berikan rowsOverride/colsOverride)");
    int rows = (int)rowEdges.size() - 1, cols = (int)colEdges.size() - 1;
    if (rows <= 0 || cols <= 0) return fail("GRID", "jumlah baris/kolom tidak valid");
    // [D] batas dimensi & jumlah sel (manual & otomatis), hitung dengan uint64
    if (rows > MAX_ROWS || cols > MAX_COLS) return fail("GRID", "dimensi melebihi MAX_ROWS/MAX_COLS");
    std::uint64_t totalCells = (std::uint64_t)rows * (std::uint64_t)cols;
    if (totalCells > (std::uint64_t)MAX_CELLS) return fail("GRID", "jumlah sel melebihi MAX_CELLS");
    res.rows = rows; res.columns = cols; res.cellCount = (int)totalCells;

    res.cells.resize(res.cellCount);
    const double margin = cfg.cellMarginRatio;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            CellGeometry g; g.row = r; g.col = c; g.index = idx;
            double x0 = colEdges[c], x1 = colEdges[c + 1], y0 = rowEdges[r], y1 = rowEdges[r + 1];
            std::array<cv::Point2f,4> enC = {
                cv::Point2f((float)x0,(float)y0), cv::Point2f((float)x1,(float)y0),
                cv::Point2f((float)x1,(float)y1), cv::Point2f((float)x0,(float)y1) };
            for (int i = 0; i < 4; ++i)
                g.cornersRectified[i] = cv::Point2f(enC[i].x / (float)scale, enC[i].y / (float)scale);
            std::vector<cv::Point2f> src(g.cornersRectified.begin(), g.cornersRectified.end()), dstp;
            cv::perspectiveTransform(src, dstp, res.inversePerspectiveTransform);
            for (int i = 0; i < 4; ++i) g.cornersOriginal[i] = dstp[i];
            g.boundsRectified = cv::boundingRect(std::vector<cv::Point2f>(g.cornersRectified.begin(), g.cornersRectified.end()));
            g.boundsEnlarged = cv::Rect(iround(x0), iround(y0),
                                        std::max(1, iround(x1 - x0)), std::max(1, iround(y1 - y0)));
            g.boundsEnlarged &= cv::Rect(0, 0, enGray.cols, enGray.rows);
            res.cells[idx] = g;
        }
    }

    tesseract::TessBaseAPI api;
    const char* datapath = cfg.tessDataPath.empty() ? nullptr : cfg.tessDataPath.c_str();
    if (api.Init(datapath, cfg.ocrLanguage.c_str()) != 0)
        return fail("OCR", "gagal inisialisasi Tesseract (tessdata/language)");
    api.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    api.SetPageSegMode(tesseract::PSM_SINGLE_CHAR);

    res.ocr.resize(res.cellCount);
    res.recognizedCount = 0; res.uncertainCount = 0;
    const std::string debugDir = (fs::path(cfg.outputDirectory) / (stem + "_debug")).string();
    if (cfg.saveDebugImages) ensureDir(debugDir);

    for (int idx = 0; idx < res.cellCount; ++idx) {
        const CellGeometry& g = res.cells[idx];
        cv::Rect full = g.boundsEnlarged;
        int mx = (int)(full.width * margin), my = (int)(full.height * margin);
        cv::Rect roiRect(full.x + mx, full.y + my, std::max(1, full.width - 2 * mx), std::max(1, full.height - 2 * my));
        roiRect &= cv::Rect(0, 0, enlarged.cols, enlarged.rows);
        if (roiRect.width < 1 || roiRect.height < 1) return fail("SEGMENTATION", "ROI sel kosong setelah margin");
        cv::Mat roi = enlarged(roiRect);
        OcrChar best;
        int attempts = cfg.multiAttemptOcr ? 3 : 1;
        for (int v = 0; v < attempts; ++v) {
            cv::Mat norm = normalizeCell(roi, v);
            OcrChar cur = ocrSingleChar(api, norm);
            if (cur.ch != '\0' && cur.conf > best.conf) best = cur;
            if (best.ch != '\0' && best.conf >= 85.0) break;
        }
        CellOCRResult o; o.row = g.row; o.col = g.col; o.index = idx; o.confidence = best.conf;
        if (best.ch != '\0' && best.conf >= cfg.minOcrConfidence) {
            o.character = best.ch; o.isValid = true; o.isUncertain = false; ++res.recognizedCount;
        } else {
            o.character = '\0'; o.isValid = false; o.isUncertain = true; ++res.uncertainCount;
            if (cfg.saveDebugImages) {
                std::string dp = (fs::path(debugDir) / ("cell_" + std::to_string(idx) + ".png")).string();
                if (cv::imwrite(dp, roi)) o.debugImagePath = dp;
            }
        }
        res.cells[idx].ocrConfidence = o.confidence;
        res.ocr[idx] = o;
    }
    api.End();

    // [06] laporan ditulis SETELAH status final ditetapkan + cek nilai balik
    res.extractionTextPath = outPath(cfg, stem, "_extraction.txt");
    if (res.uncertainCount > 0) {
        res.success = false; res.failedStage = "OCR_VALIDATION";
        res.errorMessage = "[OCR_VALIDATION] terdapat " + std::to_string(res.uncertainCount) +
                           " sel uncertain; ekstraksi tidak diserahkan ke solver";
        res.rawLetters.clear();
        if (!writeExtractionReport(res, res.extractionTextPath))
            return fail("OUTPUT", "gagal menulis laporan ekstraksi");
        return res;
    }
    res.rawLetters.reserve(res.cellCount);
    for (int idx = 0; idx < res.cellCount; ++idx) res.rawLetters.push_back(res.ocr[idx].character);
    res.success = true;
    std::string verr;
    if (!validateExtractionResult(res, verr)) return fail("VALIDATION", verr);
    if (!writeExtractionReport(res, res.extractionTextPath))
        return fail("OUTPUT", "gagal menulis laporan ekstraksi");
    return res;
}

// ============================ VISUALISASI [H] ==============================
bool renderSolvedImage(const ExtractionResult& extraction, const std::vector<WordMatch>& matches,
                       const std::string& outputPath) {
    if (!extraction.success) return false;
    std::string verr;
    if (!validateExtractionResult(extraction, verr)) return false;
    // [H] tolak WordMatch tidak valid, bukan melewati indeks salah
    for (const auto& m : matches) {
        std::string merr;
        if (!validateWordMatch(extraction, m, merr)) return false;
    }
    cv::Mat background = cv::imread(extraction.originalImagePath, cv::IMREAD_COLOR);
    if (background.empty()) return false;
    const std::vector<cv::Scalar> palette = {
        {0,0,255},{255,0,0},{0,165,255},{0,200,0},{200,0,200},
        {0,220,220},{255,0,255},{128,0,255},{0,128,255},{255,128,0} };
    int thickness = std::max(2, (int)std::lround(std::max(background.cols, background.rows) / 500.0));
    for (size_t w = 0; w < matches.size(); ++w) {
        const WordMatch& m = matches[w];
        cv::Scalar color = palette[w % palette.size()];
        for (int idx : m.cellIndices) {
            const auto& corners = extraction.cells[idx].cornersOriginal;
            cv::Point2f cen(0, 0);
            for (auto& p : corners) cen += p;
            cen *= 0.25f;
            // [H] inset terukur & konsisten agar kata overlap tetap terbaca
            cv::Rect br = cv::boundingRect(std::vector<cv::Point2f>(corners.begin(), corners.end()));
            double minDim = std::max(1.0, (double)std::min(br.width, br.height));
            double frac = std::min(0.4, ((w % 4) + 1) * thickness / (0.5 * minDim));
            std::vector<cv::Point> poly;
            for (auto& p : corners) {
                cv::Point2f q = p + (cen - p) * (float)frac;
                poly.emplace_back(iround(q.x), iround(q.y));
            }
            std::vector<std::vector<cv::Point>> polys{poly};
            cv::polylines(background, polys, true, color, thickness, cv::LINE_AA);
        }
        if (!m.cellIndices.empty()) {
            int s = m.cellIndices.front();
            cv::Point2f tl = extraction.cells[s].cornersOriginal[0];
            cv::putText(background, m.word, cv::Point(iround(tl.x), std::max(12, iround(tl.y) - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, color, std::max(1, thickness - 1), cv::LINE_AA);
        }
    }
    return cv::imwrite(outputPath, background);
}

} // namespace wsimg
