// ============================================================================
//  WordSearchImageExtractorTests.cpp — Unit/acceptance tests (HAS main())
//  [09] degradasi dipisah wajib-sukses vs boleh-gagal; rotasi 90 verifikasi
//  urutan huruf bila sukses; verifikasi TEPI POLIGON (>=3 sisi), bukan bbox;
//  tes baru: NaN/inf/enum/bahasa, MAX_CELLS, penghitung OCR, huruf WordMatch,
//  laporan uncertain.
// ============================================================================
#include "WordSearchImageExtractor.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <set>
#include <cmath>
#include <limits>

namespace fs = std::filesystem;
using namespace wsimg;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) { ++g_pass; std::cout << "[PASS] " << name << "\n"; }
    else    { ++g_fail; std::cout << "[FAIL] " << name << (detail.empty() ? "" : " :: " + detail) << "\n"; }
}
static std::string OD = "test_out";
static ExtractionConfig cfg() {
    ExtractionConfig c; c.outputDirectory = OD; c.targetCellPixels = 160; c.saveDebugImages = true; return c;
}
static unsigned long long g_rng = 12345;
static int jitterInt(int range) { g_rng = g_rng * 6364136223846793005ULL + 1; return (int)((g_rng >> 33) % (2 * range + 1)) - range; }

static std::string makeBoard(int rows, int cols, const std::string& letters,
                             bool withLines, int cell, const std::string& name,
                             int lineThick = 2, double jitter = 0.0, bool incomplete = false) {
    int pad = cell / 2, W = cols * cell + pad * 2, H = rows * cell + pad * 2;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(255, 255, 255));
    if (withLines) {
        for (int r = 0; r <= rows; ++r) {
            if (incomplete && (r % 3 == 1)) continue;
            cv::line(img, cv::Point(pad, pad + r * cell), cv::Point(pad + cols * cell, pad + r * cell), cv::Scalar(0,0,0), lineThick);
        }
        for (int c = 0; c <= cols; ++c) {
            if (incomplete && (c % 3 == 1)) continue;
            cv::line(img, cv::Point(pad + c * cell, pad), cv::Point(pad + c * cell, pad + rows * cell), cv::Scalar(0,0,0), lineThick);
        }
    }
    double fscale = cell / 40.0; int thick = std::max(2, cell / 12);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            std::string s(1, letters[r * cols + c]); int baseline = 0;
            cv::Size ts = cv::getTextSize(s, cv::FONT_HERSHEY_SIMPLEX, fscale, thick, &baseline);
            int jx = jitter > 0 ? jitterInt((int)(cell * jitter)) : 0;
            int jy = jitter > 0 ? jitterInt((int)(cell * jitter)) : 0;
            cv::Point org(pad + c * cell + (cell - ts.width) / 2 + jx, pad + r * cell + (cell + ts.height) / 2 + jy);
            cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, fscale, cv::Scalar(0,0,0), thick);
        }
    std::string path = (fs::path(OD) / name).string();
    cv::imwrite(path, img);
    return path;
}
static std::string makeBoardIrregular(int rows, int cols, const std::string& letters,
                                      int cell, const std::string& name) {
    std::vector<int> cx(cols);
    cx[0] = cell;
    for (int c = 1; c < cols; ++c)
        cx[c] = cx[c - 1] + (c % 2 == 1 ? (int)(cell * 0.6) : (int)(cell * 1.4));
    int pad = cell / 2, W = cx[cols - 1] + cell, H = rows * cell + pad * 2;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(255, 255, 255));
    double fscale = cell / 40.0; int thick = std::max(2, cell / 12);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            std::string s(1, letters[r * cols + c]); int baseline = 0;
            cv::Size ts = cv::getTextSize(s, cv::FONT_HERSHEY_SIMPLEX, fscale, thick, &baseline);
            cv::Point org(cx[c] - ts.width / 2, pad + r * cell + (cell + ts.height) / 2);
            cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, fscale, cv::Scalar(0,0,0), thick);
        }
    std::string path = (fs::path(OD) / name).string();
    cv::imwrite(path, img);
    return path;
}
static std::string warpBoard(const std::string& src, const std::string& name, bool strong) {
    cv::Mat b = cv::imread(src, cv::IMREAD_COLOR);
    int W = b.cols + 200, H = b.rows + 200;
    cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(230,230,230));
    std::vector<cv::Point2f> s = { {0,0},{(float)b.cols,0},{(float)b.cols,(float)b.rows},{0,(float)b.rows} };
    std::vector<cv::Point2f> dst = strong
        ? std::vector<cv::Point2f>{ {200,60},{(float)W-40,180},{(float)W-160,(float)H-40},{40,(float)H-160} }
        : std::vector<cv::Point2f>{ {120,80},{(float)W-60,140},{(float)W-120,(float)H-60},{60,(float)H-120} };
    cv::Mat Hm = cv::getPerspectiveTransform(s, dst);
    cv::Mat warped; cv::warpPerspective(b, warped, Hm, cv::Size(W, H));
    warped.copyTo(canvas(cv::Rect(0, 0, W, H)));
    std::string path = (fs::path(OD) / name).string();
    cv::imwrite(path, canvas);
    return path;
}
static WordMatch pathMatch(const std::string& letters, int cols, int r0, int c0, int dr, int dc, int len, const std::string& dir) {
    WordMatch m; m.direction = dir; m.startRow = r0; m.startCol = c0;
    for (int k = 0; k < len; ++k) { int idx = (r0 + dr * k) * cols + (c0 + dc * k); m.cellIndices.push_back(idx); m.word += letters[idx]; }
    m.endRow = r0 + dr * (len - 1); m.endCol = c0 + dc * (len - 1);
    return m;
}
static bool fileNonEmpty(const std::string& p) { std::error_code ec; auto sz = fs::file_size(p, ec); return !ec && sz > 0; }
static bool pixelChanged(const cv::Mat& o, const cv::Mat& s, int x, int y) {
    if (x < 0 || y < 0 || x >= o.cols || y >= o.rows) return false;
    cv::Vec3b a = o.at<cv::Vec3b>(y, x), b = s.at<cv::Vec3b>(y, x);
    return (std::abs(a[0]-b[0]) + std::abs(a[1]-b[1]) + std::abs(a[2]-b[2])) > 24;
}
static int changedInCell(const cv::Mat& orig, const cv::Mat& solved, const CellGeometry& g) {
    cv::Rect r = cv::boundingRect(std::vector<cv::Point2f>(g.cornersOriginal.begin(), g.cornersOriginal.end()));
    r &= cv::Rect(0, 0, orig.cols, orig.rows);
    int changed = 0;
    for (int y = r.y; y < r.y + r.height; ++y)
        for (int x = r.x; x < r.x + r.width; ++x)
            if (pixelChanged(orig, solved, x, y)) ++changed;
    return changed;
}
// [09] verifikasi tepi poligon: cari garis di sepanjang normal tiap sisi
// (menuju centroid, menutupi inset). >=3 sisi dianggap kotak benar.
static int sidesWithLine(const cv::Mat& orig, const cv::Mat& solved, const CellGeometry& g) {
    cv::Point2f cen(0, 0);
    for (auto& p : g.cornersOriginal) cen += p;
    cen *= 0.25f;
    int hit = 0;
    for (int e = 0; e < 4; ++e) {
        cv::Point2f a = g.cornersOriginal[e], b = g.cornersOriginal[(e + 1) % 4];
        cv::Point2f m = (a + b) * 0.5f;
        bool found = false;
        for (double t = 0; t <= 0.45 && !found; t += 0.03) {
            cv::Point2f q = m + (cen - m) * (float)t;
            int x = (int)std::lround(q.x), y = (int)std::lround(q.y);
            for (int dy = -2; dy <= 2 && !found; ++dy)
                for (int dx = -2; dx <= 2 && !found; ++dx)
                    if (pixelChanged(orig, solved, x + dx, y + dy)) found = true;
        }
        if (found) ++hit;
    }
    return hit;
}
static int distinctPaletteInCell(const cv::Mat& solved, const CellGeometry& g) {
    static const std::vector<cv::Vec3b> pal = { {0,0,255},{255,0,0},{0,165,255},{0,200,0},{200,0,200},{0,220,220},{255,0,255},{128,0,255},{0,128,255},{255,128,0} };
    cv::Rect r = cv::boundingRect(std::vector<cv::Point2f>(g.cornersOriginal.begin(), g.cornersOriginal.end()));
    r &= cv::Rect(0, 0, solved.cols, solved.rows);
    std::set<int> found;
    for (int y = r.y; y < r.y + r.height; ++y)
        for (int x = r.x; x < r.x + r.width; ++x) {
            cv::Vec3b p = solved.at<cv::Vec3b>(y, x);
            for (size_t k = 0; k < pal.size(); ++k)
                if (std::abs(p[0]-pal[k][0]) + std::abs(p[1]-pal[k][1]) + std::abs(p[2]-pal[k][2]) < 60) { found.insert((int)k); break; }
        }
    return (int)found.size();
}
static int pickControl(const ExtractionResult& r, const std::vector<WordMatch>& ms) {
    std::vector<bool> word(r.cellCount, false);
    for (const auto& m : ms) for (int idx : m.cellIndices) if (idx >= 0 && idx < r.cellCount) word[idx] = true;
    for (int idx = 0; idx < r.cellCount; ++idx) {
        if (word[idx]) continue;
        int rr = idx / r.columns, cc = idx % r.columns;
        bool adj = false;
        for (int dr = -1; dr <= 1 && !adj; ++dr)
            for (int dc = -1; dc <= 1 && !adj; ++dc) {
                int r2 = rr + dr, c2 = cc + dc;
                if (r2 >= 0 && r2 < r.rows && c2 >= 0 && c2 < r.columns && word[r2 * r.columns + c2]) adj = true;
            }
        if (!adj) return idx;
    }
    return -1;
}

static void test_helpers() {
    check(computeEnlargementScale(20,20,160,6)==6.0, "scale 20px -> 6x");
    check(computeEnlargementScale(32,32,160,6)==5.0, "scale 32px -> 5x");
    check(computeEnlargementScale(40,40,160,6)==4.0, "scale 40px -> 4x");
    check(computeEnlargementScale(80,80,160,6)==2.0, "scale 80px -> 2x");
    check(computeEnlargementScale(160,160,160,6)==1.0, "scale 160px -> 1x");
    check(computeEnlargementScale(200,200,160,6)==1.0, "scale besar -> min 1x");
    check(!fitsOutputLimits(4000,4000,3.0,12000,60000000ull), "batas sisi 12000 terlampaui");
    check(fitsOutputLimits(1000,1000,6.0,12000,60000000ull), "6000x6000=36MP <= 60MP");
    check(!fitsOutputLimits(4000,4000,4.0,12000,60000000ull), "16000^2 > 60MP");
    check(estimateImageBytes(1000,1000,3)==3000000ull, "estimasi byte");
    check(isSupportedImageExt("a.JPG") && isSupportedImageExt("b.png") && isSupportedImageExt("c.jpeg"), "ext jpg/jpeg/png");
    check(!isSupportedImageExt("a.txt") && !isSupportedImageExt("noext"), "ext lain ditolak");
    check(validateRawLetters("ABCDEFGHIJKL",3,4), "raw 3x4 valid");
    check(!validateRawLetters("ABCDEFGHIJK",3,4), "raw kurang panjang");
    check(!validateRawLetters("ABCDEFGHIJK1",3,4), "raw non A-Z");
}
static void test_config() { // [C][D][01]
    std::string img = makeBoard(3,3,"ABCDEFGHI",true,90,"cfg_base.png");
    auto bad = [&](ExtractionConfig c, const std::string& name) {
        auto r = extractWordSearchImage(img, c);
        check(!r.success && r.failedStage == "CONFIG", name, "stage=" + r.failedStage);
    };
    ExtractionConfig c;
    c = cfg(); c.cellMarginRatio = 0.8;  bad(c, "config margin 0.8 ditolak");
    c = cfg(); c.maxScale = -2.0;        bad(c, "config maxScale negatif ditolak");
    c = cfg(); c.targetCellPixels = 0;   bad(c, "config targetCell 0 ditolak");
    c = cfg(); c.preDetectMaxSide = 0;   bad(c, "config preDetectMax 0 ditolak");
    c = cfg(); c.minOcrConfidence = 150; bad(c, "config confidence 150 ditolak");
    c = cfg(); c.rowsOverride = 3; c.colsOverride = 0; bad(c, "config override tidak berpasangan");
    c = cfg(); c.rowsOverride = 300; c.colsOverride = 300; bad(c, "config override > MAX ditolak");
    c = cfg(); c.rowsOverride = 200; c.colsOverride = 200; bad(c, "config override > MAX_CELLS ditolak");
    c = cfg(); c.maxScale = std::numeric_limits<double>::infinity(); bad(c, "config maxScale inf ditolak");
    c = cfg(); c.maxScale = std::numeric_limits<double>::quiet_NaN(); bad(c, "config maxScale NaN ditolak");
    c = cfg(); c.minOcrConfidence = std::numeric_limits<double>::quiet_NaN(); bad(c, "config confidence NaN ditolak");
    c = cfg(); c.cellMarginRatio = std::numeric_limits<double>::infinity(); bad(c, "config margin inf ditolak");
    c = cfg(); c.minBoardAreaRatio = std::numeric_limits<double>::quiet_NaN(); bad(c, "config areaRatio NaN ditolak");
    c = cfg(); c.ocrLanguage = ""; bad(c, "config ocrLanguage kosong ditolak");
    c = cfg(); c.gridDetectionMode = (GridDetectionMode)9; bad(c, "config gridMode tak valid ditolak");
    c = cfg(); c.interpolation = (Interpolation)9; bad(c, "config interpolasi tak valid ditolak");
    std::string e; check(validateExtractionConfig(cfg(), e), "config default valid", e);
}
static void test_validate() { // [G][04]
    ExtractionResult r; r.rows=2; r.columns=3; r.cellCount=6; r.recognizedCount=6; r.uncertainCount=0;
    r.rawLetters="ABCDEF"; r.success=true; r.cells.resize(6); r.ocr.resize(6);
    for (int i=0;i<6;++i){ int rr=i/3, cc=i%3;
        r.cells[i].row=rr; r.cells[i].col=cc; r.cells[i].index=i;
        r.ocr[i].row=rr; r.ocr[i].col=cc; r.ocr[i].index=i;
        r.ocr[i].character='A'+i; r.ocr[i].isValid=true; r.ocr[i].isUncertain=false; }
    std::string e;
    check(validateExtractionResult(r,e), "validate positif", e);
    { auto b=r; b.ocr[2].index=99; check(!validateExtractionResult(b,e), "validate index bukan row-major"); }
    { auto b=r; b.uncertainCount=1; b.recognizedCount=5; b.success=true; check(!validateExtractionResult(b,e), "success+uncertain ditolak"); }
    { auto b=r; b.rawLetters="ABCDE"; check(!validateExtractionResult(b,e), "rawLetters != rows*cols ditolak"); }
    { auto b=r; b.cells[5].row=9; check(!validateExtractionResult(b,e), "koordinat sel di luar batas ditolak"); }
    { auto b=r; b.ocr[1].isValid=false; b.ocr[1].isUncertain=false; check(!validateExtractionResult(b,e), "status OCR tidak konsisten ditolak"); }
    { auto b=r; b.ocr[1].isValid=false; b.ocr[1].isUncertain=true; // sum tetap 6 tapi per-sel beda
      check(!validateExtractionResult(b,e), "penghitung OCR tidak cocok per sel ditolak"); }
    { // [04] MAX_CELLS di validateExtractionResult (rows,cols <= MAX tapi produk > MAX_CELLS)
      ExtractionResult b; b.rows=200; b.columns=101; b.cellCount=20200;
      b.recognizedCount=20200; b.uncertainCount=0; b.success=true;
      b.cells.resize(20200); b.ocr.resize(20200);
      for (int i=0;i<20200;++i){ int rr=i/101, cc=i%101;
        b.cells[i].row=rr; b.cells[i].col=cc; b.cells[i].index=i;
        b.ocr[i].row=rr; b.ocr[i].col=cc; b.ocr[i].index=i;
        b.ocr[i].character='A'; b.ocr[i].isValid=true; b.ocr[i].isUncertain=false; }
      check(!validateExtractionResult(b,e), "validate MAX_CELLS ditolak"); }
}
static void verifyRenderVisual(const ExtractionResult& r, const std::vector<WordMatch>& ms,
                               const std::string& solved, const std::string& name, int controlIdx) {
    cv::Mat orig = cv::imread(r.originalImagePath, cv::IMREAD_COLOR);
    cv::Mat sol = cv::imread(solved, cv::IMREAD_COLOR);
    bool allBoxes = true, allEdges = true;
    for (const auto& m : ms)
        for (int idx : m.cellIndices) {
            if (changedInCell(orig, sol, r.cells[idx]) <= 0) allBoxes = false;
            if (sidesWithLine(orig, sol, r.cells[idx]) < 3) allEdges = false;
        }
    check(allBoxes, name + " kotak muncul di semua sel kata");
    check(allEdges, name + " garis mengikuti tepi poligon (>=3 sisi)");
    if (controlIdx >= 0)
        check(changedInCell(orig, sol, r.cells[controlIdx]) == 0, name + " sel non-kata tidak dikotak");
}
static void test_board(const std::string& name, int rows,int cols,const std::string& letters,
                       bool lines, const std::string& file) {
    std::string img = makeBoard(rows,cols,letters,lines,90,file);
    ExtractionResult r = extractWordSearchImage(img, cfg());
    std::string e;
    bool ok = r.success && r.rawLetters==letters && r.rows==rows && r.columns==cols
              && r.cellCount==rows*cols && validateExtractionResult(r,e);
    check(ok, name, "raw='"+r.rawLetters+"' err="+r.errorMessage+" stage="+r.failedStage);
    if (!r.success) return;
    int dlen = std::min(rows, cols);
    std::vector<WordMatch> ms;
    ms.push_back(pathMatch(letters, cols, 0, 0, 0, 1, cols, "RIGHT"));
    ms.push_back(pathMatch(letters, cols, 0, 0, 1, 0, rows, "DOWN"));
    ms.push_back(pathMatch(letters, cols, 0, 0, 1, 1, dlen, "DOWN_RIGHT"));
    std::string solved=(fs::path(OD)/(name+"_solved.png")).string();
    bool rok = renderSolvedImage(r,ms,solved);
    check(rok && fileNonEmpty(solved), name+" render solved");
    check(fileNonEmpty(r.originalImagePath)&&fileNonEmpty(r.enlargedImagePath)&&fileNonEmpty(r.rectifiedImagePath),
          name+" output images");
    if (rok) verifyRenderVisual(r, ms, solved, name, pickControl(r, ms));
}
static void test_control_cell() {
    int rows=4, cols=5; std::string letters="ABCDEFGHIJKLMNOPQRST";
    std::string img=makeBoard(rows,cols,letters,true,90,"ctrl.png");
    ExtractionResult r=extractWordSearchImage(img,cfg());
    if (!r.success) { check(false,"control-cell extract",r.errorMessage); return; }
    std::vector<WordMatch> ms{ pathMatch(letters,cols,0,0,0,1,cols,"RIGHT") };
    std::string solved=(fs::path(OD)/"ctrl_solved.png").string();
    bool rok=renderSolvedImage(r,ms,solved);
    check(rok,"control-cell render");
    if (rok) verifyRenderVisual(r,ms,solved,"control",pickControl(r,ms));
}
static void test_eight_directions() {
    int rows=5, cols=5; std::string letters="ABCDEFGHIJKLMNOPQRSTUVWXY";
    std::string img = makeBoard(rows,cols,letters,true,90,"eight.png");
    ExtractionResult r = extractWordSearchImage(img, cfg());
    if (!r.success) { check(false, "eight-directions extract", r.errorMessage); return; }
    std::vector<WordMatch> ms;
    ms.push_back(pathMatch(letters,cols,2,0,0,1,5,"RIGHT"));
    ms.push_back(pathMatch(letters,cols,0,4,0,-1,5,"LEFT"));
    ms.push_back(pathMatch(letters,cols,4,4,-1,0,5,"UP"));
    ms.push_back(pathMatch(letters,cols,0,0,1,0,5,"DOWN"));
    ms.push_back(pathMatch(letters,cols,0,0,1,1,5,"DOWN_RIGHT"));
    ms.push_back(pathMatch(letters,cols,4,4,-1,-1,5,"UP_LEFT"));
    ms.push_back(pathMatch(letters,cols,0,4,1,-1,5,"DOWN_LEFT"));
    ms.push_back(pathMatch(letters,cols,4,0,-1,1,5,"UP_RIGHT"));
    std::string solved=(fs::path(OD)/"eight_solved.png").string();
    bool rok = renderSolvedImage(r,ms,solved);
    check(rok && fileNonEmpty(solved), "eight-directions render");
    if (!rok) return;
    verifyRenderVisual(r, ms, solved, "eight", pickControl(r, ms));
    cv::Mat sol = cv::imread(solved, cv::IMREAD_COLOR);
    check(distinctPaletteInCell(sol, r.cells[2*cols+2]) >= 2, "overlap pusat membedakan >=2 warna kata");
}
static void test_render_invalid() { // [H][05]
    std::string letters="ABCDEFGHI"; std::string img=makeBoard(3,3,letters,true,90,"rinv.png");
    ExtractionResult r=extractWordSearchImage(img,cfg());
    if (!r.success) { check(false,"render-invalid extract",r.errorMessage); return; }
    std::string out=(fs::path(OD)/"rinv_solved.png").string();
    auto bad=[&](WordMatch m,const std::string& name){ check(!renderSolvedImage(r,{m},out), name); };
    check(renderSolvedImage(r,{pathMatch(letters,3,0,0,0,1,3,"RIGHT")},out), "render WordMatch valid diterima");
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.word="AB"; bad(m,"render panjang kata != indeks ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.cellIndices[1]=m.cellIndices[0]; bad(m,"render indeks duplikat ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.cellIndices[2]=99; bad(m,"render indeks di luar batas ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.startRow=2; bad(m,"render koordinat awal salah ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.direction="DOWN"; bad(m,"render arah tidak cocok ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.word=""; bad(m,"render word kosong ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.word[0]='Z'; bad(m,"render huruf != rawLetters ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.direction=""; bad(m,"render direction kosong (>1 huruf) ditolak"); }
    { auto m=pathMatch(letters,3,0,0,0,1,3,"RIGHT"); m.word[0]='a'; bad(m,"render huruf non-kapital ditolak"); }
}
static void test_negative() {
    ExtractionConfig c=cfg();
    auto r1=extractWordSearchImage((fs::path(OD)/"tidak_ada.png").string(),c);
    check(!r1.success && r1.failedStage=="INPUT", "file tidak ditemukan -> INPUT");
    std::string corrupt=(fs::path(OD)/"corrupt.png").string();
    { std::ofstream f(corrupt,std::ios::binary); f<<"bukan gambar png asli"; }
    auto r2=extractWordSearchImage(corrupt,c);
    check(!r2.success && r2.failedStage=="INPUT", "file rusak -> INPUT");
    std::string big=makeBoard(4,4,"ABCDEFGHIJKLMNOP",true,90,"big.png");
    ExtractionConfig csmall=c; csmall.maxInputPixels=10;
    auto r3=extractWordSearchImage(big,csmall);
    check(!r3.success && r3.failedStage=="INPUT", "gambar terlalu besar -> INPUT");
    std::string blank=(fs::path(OD)/"blank.png").string();
    { cv::Mat b(400,400,CV_8UC3,cv::Scalar(255,255,255)); cv::imwrite(blank,b); }
    auto r4=extractWordSearchImage(blank,c);
    check(!r4.success && r4.failedStage=="BOARD_DETECTION", "papan tak terdeteksi -> BOARD_DETECTION");
    std::string txt=(fs::path(OD)/"note.txt").string();
    { std::ofstream f(txt); f<<"halo"; }
    auto r5=extractWordSearchImage(txt,c);
    check(!r5.success && r5.failedStage=="INPUT", "format tidak didukung -> INPUT");
    std::string para=(fs::path(OD)/"paragraph.png").string();
    { cv::Mat p(500,700,CV_8UC3,cv::Scalar(255,255,255));
      const char* lines[]={"THE QUICK BROWN FOX JUMPS","OVER THE LAZY DOG NEAR THE","RIVER BANK WHILE THE SUN SETS","AND THE WIND BLOWS SOFTLY"};
      for (int i=0;i<4;++i) cv::putText(p,lines[i],cv::Point(30,90+i*110),cv::FONT_HERSHEY_SIMPLEX,1.0,cv::Scalar(0,0,0),2);
      cv::imwrite(para,p); }
    auto r6=extractWordSearchImage(para,c);
    check(!r6.success && r6.failedStage=="BOARD_DETECTION", "paragraf teks bukan papan -> BOARD_DETECTION", "stage="+r6.failedStage);
}
static void test_uncertain() { // [06] laporan memuat stage final
    std::string letters="ABCDEFGH ";
    std::string img=makeBoard(3,3,letters,true,90,"uncertain.png");
    ExtractionResult r=extractWordSearchImage(img,cfg());
    check(!r.success && r.uncertainCount>=1 && r.rawLetters.empty(),
          "sel uncertain tidak disamarkan jadi huruf valid",
          "uncertain="+std::to_string(r.uncertainCount)+" stage="+r.failedStage);
    std::ifstream f(r.extractionTextPath);
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(content.find("failedStage=OCR_VALIDATION") != std::string::npos,
          "laporan uncertain memuat failedStage=OCR_VALIDATION");
}
static void test_alphabet() {
    std::string letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    while ((int)letters.size() < 30) letters += "X";
    std::string img=makeBoard(5,6,letters,true,90,"alphabet.png");
    ExtractionResult r=extractWordSearchImage(img,cfg());
    std::string missing;
    for (int i=0;i<26;++i)
        if (i<(int)r.ocr.size() && (!r.ocr[i].isValid || r.ocr[i].character!=letters[i])) missing += letters[i];
    check(r.success && missing.empty(), "cakupan OCR A-Z",
          "recognized="+std::to_string(r.recognizedCount)+" salah/kosong='"+missing+"'");
}
// [09] dua kategori degradasi
static bool mustSucceed(const ExtractionResult& r, const std::string& letters) {
    return r.success && r.rawLetters == letters;
}
static bool mayFail(const ExtractionResult& r, const std::string& letters) {
    if (r.success) return r.rawLetters == letters;
    return r.failedStage=="OCR_VALIDATION" || r.failedStage=="GRID" || r.failedStage=="BOARD_DETECTION";
}
static void test_degradations() {
    std::string letters="ABCDEFGHIJKLMNOPQRST"; int rows=4, cols=5;
    std::string base=makeBoard(rows,cols,letters,true,90,"deg_base.png");
    cv::Mat b=cv::imread(base,cv::IMREAD_COLOR);
    // ringan: WAJIB sukses
    cv::Mat blurMild; cv::GaussianBlur(b,blurMild,cv::Size(3,3),0.8);
    std::string pbm=(fs::path(OD)/"deg_blur_mild.png").string(); cv::imwrite(pbm,blurMild);
    check(mustSucceed(extractWordSearchImage(pbm,cfg()),letters), "buram ringan -> wajib sukses & raw benar");
    cv::Mat lightMild=b.clone();
    for (int y=0;y<lightMild.rows;++y) for (int x=0;x<lightMild.cols;++x) {
        double f=0.80+0.20*(x/(double)lightMild.cols);
        for (int ch=0;ch<3;++ch) lightMild.at<cv::Vec3b>(y,x)[ch]=(uchar)std::min(255.0,lightMild.at<cv::Vec3b>(y,x)[ch]*f);
    }
    std::string plm=(fs::path(OD)/"deg_light_mild.png").string(); cv::imwrite(plm,lightMild);
    check(mustSucceed(extractWordSearchImage(plm,cfg()),letters), "pencahayaan ringan -> wajib sukses & raw benar");
    // berat: boleh gagal pada tahap yang tepat
    cv::Mat blur; cv::GaussianBlur(b,blur,cv::Size(7,7),2.5);
    std::string pblur=(fs::path(OD)/"deg_blur.png").string(); cv::imwrite(pblur,blur);
    check(mayFail(extractWordSearchImage(pblur,cfg()),letters), "buram berat -> sukses atau gagal anggun");
    cv::Mat light=b.clone();
    for (int y=0;y<light.rows;++y) for (int x=0;x<light.cols;++x) {
        double f=0.40+0.60*(x/(double)light.cols);
        for (int ch=0;ch<3;++ch) light.at<cv::Vec3b>(y,x)[ch]=(uchar)std::min(255.0,light.at<cv::Vec3b>(y,x)[ch]*f);
    }
    std::string plight=(fs::path(OD)/"deg_light.png").string(); cv::imwrite(plight,light);
    check(mayFail(extractWordSearchImage(plight,cfg()),letters), "pencahayaan berat -> sukses atau gagal anggun");
    std::string pstrong=warpBoard(base,"deg_strong.png",true);
    check(mayFail(extractWordSearchImage(pstrong,cfg()),letters), "perspektif kuat -> sukses atau gagal anggun");
    std::string pthin=makeBoard(rows,cols,letters,true,90,"deg_thin.png",1,0.0,true);
    check(mayFail(extractWordSearchImage(pthin,cfg()),letters), "grid tipis/tidak lengkap -> sukses atau gagal anggun");
    // [B] jarak PUSAT huruf tidak seragam -> ditolak
    std::string pirr=makeBoardIrregular(rows,cols,letters,90,"deg_irregular.png");
    auto ri=extractWordSearchImage(pirr,cfg());
    check(!ri.success && (ri.failedStage=="GRID" || ri.failedStage=="BOARD_DETECTION"),
          "lineless tidak teratur -> ditolak (GRID/BOARD_DETECTION)", "stage="+ri.failedStage);
    ExtractionConfig co=cfg(); co.rowsOverride=rows; co.colsOverride=cols;
    auto ro=extractWordSearchImage(pirr,co);
    check(mayFail(ro,letters), "lineless tidak teratur + override -> sukses atau OCR_VALIDATION",
          "raw='"+ro.rawLetters+"' stage="+ro.failedStage);
}
// [09] rotasi 90: bila sukses, urutan huruf harus benar (row-major hasil rotasi)
static void test_rotation90() {
    std::string letters="ABCDEFGHIJKLMNOPQRST"; int rows=4, cols=5;
    std::string base=makeBoard(rows,cols,letters,true,90,"rot_base.png");
    cv::Mat b=cv::imread(base,cv::IMREAD_COLOR);
    cv::Mat rot; cv::transpose(b,rot); cv::flip(rot,rot,1); // 90 CW
    std::string prot=(fs::path(OD)/"deg_rot.png").string(); cv::imwrite(prot,rot);
    int nr=cols, nc=rows;
    std::string expected(nr*nc, ' ');
    for (int r=0;r<nr;++r) for (int c=0;c<nc;++c)
        expected[r*nc+c] = letters[(rows-1-c)*cols + r];
    auto rr=extractWordSearchImage(prot,cfg());
    bool ok = rr.success ? (rr.rawLetters==expected)
                         : (rr.failedStage=="OCR_VALIDATION"||rr.failedStage=="GRID"||rr.failedStage=="BOARD_DETECTION");
    check(ok, "rotasi 90 -> urutan huruf benar bila sukses, else gagal anggun",
          "raw='"+rr.rawLetters+"' stage="+rr.failedStage);
}
int main() {
    std::error_code ec; fs::create_directories(OD, ec);
    std::cout << "=== WordSearchImageExtractor acceptance tests (checklist 01-09) ===\n";
    test_helpers();
    test_config();
    test_validate();
    test_board("png_lines",4,5,"ABCDEFGHIJKLMNOPQRST",true,"board_png.png");
    test_board("jpg_lines",4,5,"ABCDEFGHIJKLMNOPQRST",true,"board_jpg.jpg");
    test_board("lineless",4,5,"ABCDEFGHIJKLMNOPQRST",false,"board_lineless.png");
    test_board("rectangular",3,6,"ABCDEFGHIJKLMNOPQR",true,"board_rect.png");
    {
        std::string base=makeBoard(4,5,"ABCDEFGHIJKLMNOPQRST",true,90,"persp_base.png");
        std::string p=warpBoard(base,"board_persp.png",false);
        ExtractionResult r=extractWordSearchImage(p,cfg());
        std::string e;
        check(r.success && r.rawLetters=="ABCDEFGHIJKLMNOPQRST" && validateExtractionResult(r,e),
              "papan perspektif", "raw='"+r.rawLetters+"' err="+r.errorMessage);
    }
    test_control_cell();
    test_eight_directions();
    test_render_invalid();
    test_negative();
    test_uncertain();
    test_alphabet();
    test_degradations();
    test_rotation90();
    std::cout << "\n=== RESULT: " << g_pass << " PASS, " << g_fail << " FAIL ===\n";
    return g_fail==0 ? 0 : 1;
}
