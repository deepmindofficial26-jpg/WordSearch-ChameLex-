// ============================================================================
//  WordSearchImageExtractor.hpp
//  WordSearchImageExtractor v1.0 — Public interface (NO implementation here)
//  Dependency: OpenCV (core, imgproc, imgcodecs, calib3d) + Tesseract OCR.
//  C++17. Tidak memiliki main(). Tidak mengubah wordsearch_engine.cpp.
// ============================================================================
#ifndef WORDSEARCH_IMAGE_EXTRACTOR_HPP
#define WORDSEARCH_IMAGE_EXTRACTOR_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace wsimg {

// [D] Batas eksplisit dimensi & jumlah sel (berlaku manual maupun otomatis).
constexpr int MAX_ROWS  = 200;
constexpr int MAX_COLS  = 200;
constexpr int MAX_CELLS = 20000;

enum class GridDetectionMode { Auto, Lines, Layout, Manual };
enum class Interpolation { Cubic, Lanczos4, Area };

struct ExtractionConfig {
    // [07] CATATAN: batas ini diperiksa SETELAH decoding (cv::imread sudah
    // mengalokasikan citra). Ini bukan perlindungan penuh terhadap file
    // berukuran ekstrem sebelum decode; untuk itu diperlukan pembacaan
    // metadata/dimensi terlebih dahulu (belum diterapkan di v1.0).
    std::uint64_t maxInputPixels   = 25000000ull;
    int           targetCellPixels = 160;
    double        maxScale         = 6.0;
    int           maxOutputSide    = 12000;
    std::uint64_t maxOutputPixels  = 60000000ull;
    int           preDetectMaxSide = 1600;
    int           preDetectMinSide = 700;
    double        minOcrConfidence = 65.0;
    std::string   ocrLanguage      = "eng";
    std::string   tessDataPath     = "";
    bool          multiAttemptOcr  = true;
    double        cellMarginRatio  = 0.10;
    int           rowsOverride     = 0;
    int           colsOverride     = 0;
    GridDetectionMode gridDetectionMode = GridDetectionMode::Auto;
    double        minBoardAreaRatio = 0.02;
    bool          saveDebugImages  = true;
    std::string   outputDirectory  = ".";
    Interpolation interpolation    = Interpolation::Cubic;
};

struct CellGeometry {
    int row = 0, col = 0, index = 0;
    std::array<cv::Point2f, 4> cornersRectified{};
    std::array<cv::Point2f, 4> cornersOriginal{};
    cv::Rect boundsRectified{};
    cv::Rect boundsEnlarged{};
    double ocrConfidence = 0.0;
};

struct CellOCRResult {
    char character = '\0';
    double confidence = 0.0;
    bool isValid = false;
    bool isUncertain = true;
    int row = 0, col = 0, index = 0;
    std::string debugImagePath;
};

struct ExtractionResult {
    bool success = false;
    std::string errorMessage;
    std::string failedStage;
    int rows = 0, columns = 0;
    std::string rawLetters;
    std::string dataOrder = "ROW_MAJOR";
    int cellCount = 0, recognizedCount = 0, uncertainCount = 0;
    std::vector<CellGeometry> cells;
    std::vector<CellOCRResult> ocr;
    std::string originalImagePath;
    std::string rectifiedImagePath;
    std::string enlargedImagePath;
    std::string extractionTextPath;
    std::array<cv::Point2f, 4> boardCornersOriginal{};
    cv::Mat perspectiveTransform;
    cv::Mat inversePerspectiveTransform;
    cv::Size rectifiedSize{};
    cv::Size enlargedSize{};
    double enlargementScale = 1.0;
    bool dimensionsEstimated = false;
    bool gridFromLines = false;
};

struct WordMatch {
    std::string word;
    int startRow = 0, startCol = 0, endRow = 0, endCol = 0;
    std::string direction;
    std::vector<int> cellIndices;
};

ExtractionResult extractWordSearchImage(const std::string& imagePath,
                                        const ExtractionConfig& config = ExtractionConfig{});
bool renderSolvedImage(const ExtractionResult& extraction,
                       const std::vector<WordMatch>& matches,
                       const std::string& outputPath);
bool validateExtractionResult(const ExtractionResult& result, std::string& error);
bool validateExtractionConfig(const ExtractionConfig& cfg, std::string& error); // [C]
bool writeExtractionReport(const ExtractionResult& result, const std::string& path);

// Helper murni (tanpa OpenCV) — dapat diuji tanpa citra.
inline double computeEnlargementScale(double cellW, double cellH,
                                      int targetCellPixels, double maxScale) {
    double mn = (cellW < cellH ? cellW : cellH);
    if (mn <= 0.0) return 1.0;
    double s = static_cast<double>(targetCellPixels) / mn;
    if (s < 1.0) s = 1.0;
    if (s > maxScale) s = maxScale;
    return s;
}
inline bool fitsOutputLimits(int w, int h, double scale,
                             int maxSide, std::uint64_t maxPixels) {
    double ow = w * scale, oh = h * scale;
    if (ow > maxSide || oh > maxSide) return false;
    return (ow * oh) <= static_cast<double>(maxPixels);
}
inline std::uint64_t estimateImageBytes(int w, int h, int channels) {
    return static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) *
           static_cast<std::uint64_t>(channels);
}
inline bool isSupportedImageExt(const std::string& path) {
    auto pos = path.find_last_of('.');
    if (pos == std::string::npos) return false;
    std::string ext = path.substr(pos + 1);
    for (auto& c : ext) c = (c >= 'A' && c <= 'Z') ? char(c + 32) : c;
    return ext == "jpg" || ext == "jpeg" || ext == "png";
}
inline bool validateRawLetters(const std::string& letters, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return false;
    if (letters.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) return false;
    for (char c : letters) if (c < 'A' || c > 'Z') return false;
    return true;
}

} // namespace wsimg
#endif
