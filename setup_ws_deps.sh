#!/usr/bin/env bash
# ============================================================================
#  setup_ws_deps.sh — Automasi dependensi WordSearchImageExtractor (OpenCV 5)
#
#  Memasang & memverifikasi:
#    - OpenCV 5 : core, imgproc, imgcodecs, calib3d
#    - Tesseract OCR (libtesseract + baseapi.h) & Leptonica
#    - tessdata bahasa Inggris (eng.traineddata) + TESSDATA_PREFIX
#    - toolchain C++17 (clang/g++) + pkg-config
#  Lalu: smoke test kompilasi, build engine + extractor, tulis ws_env.sh/build_ws.sh
#
#  Pakai:
#    bash setup_ws_deps.sh                 # deps + build (default)
#    bash setup_ws_deps.sh --deps-only     # pasang deps saja
#    bash setup_ws_deps.sh --build-only    # skip instalasi, build saja
#    bash setup_ws_deps.sh --native        # tambah -march=native (TIDAK portabel)
#    bash setup_ws_deps.sh --no-upgrade    # tanpa pkg upgrade
#    bash setup_ws_deps.sh -j2 --outdir bin
#
#  Target utama: Termux (Android/ARM64). Di Linux desktop script memberi
#  perintah paket yang tepat (dan menjalankannya bila --auto-install).
# ============================================================================
set -uo pipefail

SCRIPT_NAME="setup_ws_deps.sh"
DO_DEPS=1; DO_BUILD=1; DO_UPGRADE=1; NATIVE=0; AUTO_INSTALL=0
JOBS=""; OUTDIR="."; ENGINE_SRC=""; CXX_BIN="${CXX:-}"
PREFIX="${PREFIX:-/usr}"

if [ -t 1 ]; then C_G=$'\033[32m'; C_Y=$'\033[33m'; C_R=$'\033[31m'; C_B=$'\033[36m'; C_0=$'\033[0m'
else C_G=""; C_Y=""; C_R=""; C_B=""; C_0=""; fi
say()  { printf '%s\n' "$*"; }
step() { printf '\n%s==> %s%s\n' "$C_B" "$*" "$C_0"; }
ok()   { printf '%s[OK]%s %s\n'   "$C_G" "$C_0" "$*"; }
warn() { printf '%s[!!]%s %s\n'   "$C_Y" "$C_0" "$*"; }
die()  { printf '%s[XX]%s %s\n'   "$C_R" "$C_0" "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --deps-only)    DO_BUILD=0 ;;
    --build-only)   DO_DEPS=0; DO_UPGRADE=0 ;;
    --no-upgrade)   DO_UPGRADE=0 ;;
    --native)       NATIVE=1 ;;
    --auto-install) AUTO_INSTALL=1 ;;
    --engine)       shift; ENGINE_SRC="${1:-}" ;;
    --cxx)          shift; CXX_BIN="${1:-}" ;;
    --outdir)       shift; OUTDIR="${1:-}" ;;
    -j|--jobs)      shift; JOBS="${1:-}" ;;
    -h|--help)      usage ;;
    *) die "Opsi tidak dikenal: $1 (lihat --help)" ;;
  esac
  shift
done

IS_TERMUX=0
case "$PREFIX" in */com.termux/*) IS_TERMUX=1 ;; esac
[ -d /data/data/com.termux ] && IS_TERMUX=1

# ---------------------------------------------------------------- toolchain
step "1/8 Toolchain C++17"
if [ -z "$CXX_BIN" ]; then
  if have clang++; then CXX_BIN=clang++
  elif have g++; then CXX_BIN=g++
  else CXX_BIN=""; fi
fi
if [ -z "$CXX_BIN" ] && [ "$DO_DEPS" = 1 ] && [ "$IS_TERMUX" = 1 ]; then
  warn "clang++ belum ada; memasang clang + pkg-config + make"
  pkg install -y clang pkg-config make || die "gagal memasang toolchain"
  have clang++ && CXX_BIN=clang++
fi
[ -n "$CXX_BIN" ] && have "$CXX_BIN" || die "Compiler C++ tidak ditemukan. Termux: pkg install clang"
ok "compiler: $CXX_BIN ($($CXX_BIN --version 2>/dev/null | head -1))"

if ! have pkg-config && [ "$DO_DEPS" = 1 ] && [ "$IS_TERMUX" = 1 ]; then
  pkg install -y pkg-config || warn "pkg-config gagal dipasang (fallback manual dipakai)"
fi
have pkg-config && ok "pkg-config tersedia" || warn "pkg-config tidak ada -> pakai fallback manual"

# ---------------------------------------------------------------- repo
if [ "$DO_DEPS" = 1 ] && [ "$IS_TERMUX" = 1 ]; then
  step "2/8 Repository Termux"
  if [ "$DO_UPGRADE" = 1 ]; then
    pkg update -y || warn "pkg update gagal (lanjut)"
    say "Menjalankan pkg upgrade (bila diminta memilih file konfigurasi, pilih N/default)..."
    pkg upgrade -y || warn "pkg upgrade gagal/tidak selesai (lanjut)"
  else
    pkg update -y || warn "pkg update gagal (lanjut)"
  fi
  ok "repo siap"
else
  step "2/8 Repository (dilewati)"
fi

# ---------------------------------------------------------------- OpenCV
OPENCV_PC=""
opencv_version() { pkg-config --modversion "$1" 2>/dev/null; }

pick_opencv_pc() {
  have pkg-config || return 1
  local n
  for n in opencv5 opencv4 opencv; do
    if pkg-config --exists "$n" 2>/dev/null; then OPENCV_PC="$n"; return 0; fi
  done
  return 1
}

install_opencv_termux() {
  local cand=""
  if have pkg; then
    cand="$(pkg search '^opencv' 2>/dev/null | sed -n 's/^\([^\/ ]*\)\/.*/\1/p' | sort -u | head -1)"
  fi
  [ -n "$cand" ] || cand="opencv"
  say "Memasang paket: $cand"
  pkg install -y "$cand" && return 0
  warn "pkg install $cand gagal"
  return 1
}

desktop_hint() {
  if   have apt-get; then say "  sudo apt-get install -y libopencv-dev libtesseract-dev libleptonica-dev tesseract-ocr tesseract-ocr-eng"
  elif have dnf;     then say "  sudo dnf install -y opencv-devel tesseract-devel leptonica-devel tesseract-langpack-eng"
  elif have pacman;  then say "  sudo pacman -S --needed opencv tesseract tesseract-data-eng leptonica"
  elif have brew;    then say "  brew install opencv tesseract leptonica"
  else say "  (pasang OpenCV>=5 + Tesseract + Leptonica lewat package manager kamu)"; fi
}

step "3/8 OpenCV 5 (core, imgproc, imgcodecs, calib3d)"
if [ "$IS_TERMUX" != 1 ] && [ "$DO_DEPS" = 1 ]; then
  warn "Bukan Termux. Paket yang dibutuhkan:"; desktop_hint
  if [ "$AUTO_INSTALL" = 1 ] && have apt-get; then
    sudo apt-get update && sudo apt-get install -y libopencv-dev libtesseract-dev \
         libleptonica-dev tesseract-ocr tesseract-ocr-eng || warn "apt gagal"
  fi
fi

pick_opencv_pc || true
if [ -z "$OPENCV_PC" ] && [ "$DO_DEPS" = 1 ] && [ "$IS_TERMUX" = 1 ]; then
  install_opencv_termux || true
  # beberapa repo menaruh .pc di lokasi non-standar
  for d in "$PREFIX/lib/pkgconfig" "$PREFIX/lib64/pkgconfig" /usr/local/lib/pkgconfig; do
    [ -d "$d" ] && export PKG_CONFIG_PATH="${PKG_CONFIG_PATH:+$PKG_CONFIG_PATH:}$d"
  done
  pick_opencv_pc || true
fi

OCV_VER=""; OCV_CFLAGS=""; OCV_LIBS=""
if [ -n "$OPENCV_PC" ]; then
  OCV_VER="$(opencv_version "$OPENCV_PC")"
  OCV_CFLAGS="$(pkg-config --cflags "$OPENCV_PC")"
  OCV_LIBS="$(pkg-config --libs "$OPENCV_PC")"
  ok "pkg-config: $OPENCV_PC (versi $OCV_VER)"
  case "${OCV_VER%%.*}" in
    5) ok "OpenCV 5 terpenuhi (sesuai kebutuhan extractor)" ;;
    *) warn "Terdeteksi OpenCV $OCV_VER (bukan 5.x). Kode extractor memakai subset API"
       warn "yang stabil di 4.x/5.x sehingga tetap bisa dikompilasi. Untuk 5.x asli:"
       warn "cari paket opencv5 di repo kamu, atau build OpenCV 5 dari sumber." ;;
  esac
else
  warn "Tidak ada .pc OpenCV -> mencoba fallback manual (header + lib)"
  INC=""; LIBD=""
  for d in "$PREFIX/include/opencv5" "$PREFIX/include/opencv4" "$PREFIX/include" /usr/local/include/opencv5 /usr/local/include/opencv4; do
    [ -f "$d/opencv2/core.hpp" ] && { INC="$d"; break; }
  done
  for d in "$PREFIX/lib" "$PREFIX/lib64" /usr/local/lib; do
    ls "$d"/libopencv_core* >/dev/null 2>&1 && { LIBD="$d"; break; }
  done
  if [ -n "$INC" ] && [ -n "$LIBD" ]; then
    OCV_CFLAGS="-I$INC"; OCV_LIBS="-L$LIBD -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_calib3d"
    ok "fallback: include=$INC lib=$LIBD"
  else
    say ""
    say "OpenCV tidak ditemukan. Kandidat paket yang tersedia di repo:"
    have pkg && pkg search opencv 2>/dev/null | head -20
    say ""
    say "Pasang manual lalu jalankan ulang script ini:"
    say "  pkg install opencv        # Termux"
    desktop_hint
    die "OpenCV belum terpasang"
  fi
fi

# verifikasi 4 modul wajib benar-benar bisa dipakai
for m in core imgproc imgcodecs calib3d; do
  found=0
  for d in "$PREFIX/include/opencv5" "$PREFIX/include/opencv4" "$PREFIX/include" /usr/local/include/opencv5 /usr/local/include/opencv4; do
    [ -f "$d/opencv2/$m.hpp" ] && { found=1; break; }
  done
  [ "$found" = 1 ] && ok "modul opencv2/$m.hpp ada" || warn "opencv2/$m.hpp tidak terlihat di include standar (akan diuji kompilasi)"
done

# ---------------------------------------------------------------- Tesseract
step "4/8 Tesseract OCR + Leptonica"
TESS_OK=0
if have pkg-config && pkg-config --exists tesseract 2>/dev/null; then
  TESS_OK=1; ok "pkg-config tesseract $(pkg-config --modversion tesseract)"
fi
if [ "$TESS_OK" = 0 ] && [ "$DO_DEPS" = 1 ] && [ "$IS_TERMUX" = 1 ]; then
  pkg install -y tesseract leptonica || pkg install -y tesseract || warn "pkg install tesseract gagal"
  if have pkg-config && pkg-config --exists tesseract 2>/dev/null; then
    TESS_OK=1; ok "pkg-config tesseract $(pkg-config --modversion tesseract)"
  fi
fi

TESS_CFLAGS=""; TESS_LIBS=""
if [ "$TESS_OK" = 1 ]; then
  TESS_CFLAGS="$(pkg-config --cflags tesseract 2>/dev/null)"
  TESS_LIBS="$(pkg-config --libs tesseract 2>/dev/null)"
  if have pkg-config && pkg-config --exists lept 2>/dev/null; then
    TESS_CFLAGS="$TESS_CFLAGS $(pkg-config --cflags lept)"
    TESS_LIBS="$TESS_LIBS $(pkg-config --libs lept)"
    ok "pkg-config lept $(pkg-config --modversion lept)"
  else
    TESS_LIBS="$TESS_LIBS -llept"
  fi
else
  TH=""; TL=""
  for d in "$PREFIX/include" /usr/local/include /usr/include; do
    [ -f "$d/tesseract/baseapi.h" ] && { TH="$d"; break; }
  done
  for d in "$PREFIX/lib" /usr/local/lib /usr/lib; do
    ls "$d"/libtesseract* >/dev/null 2>&1 && { TL="$d"; break; }
  done
  [ -n "$TH" ] && [ -n "$TL" ] || {
    say "Tesseract dev tidak ditemukan. Pasang:"
    say "  pkg install tesseract leptonica     # Termux"
    desktop_hint
    die "libtesseract/baseapi.h belum tersedia"
  }
  TESS_CFLAGS="-I$TH"; TESS_LIBS="-L$TL -ltesseract -llept"
  ok "fallback tesseract: include=$TH lib=$TL"
fi

# ---------------------------------------------------------------- tessdata
step "5/8 tessdata bahasa Inggris (eng)"
find_eng() {
  local d
  for d in "$PREFIX/share/tessdata" "$PREFIX/share/tesseract/tessdata" \
           "$PREFIX/share/tessdata/4.0.0" /usr/share/tessdata \
           /usr/share/tesseract-ocr/5/tessdata /usr/share/tesseract-ocr/4.00/tessdata \
           /usr/local/share/tessdata "${TESSDATA_PREFIX:-}"; do
    [ -n "$d" ] && [ -f "$d/eng.traineddata" ] && { printf '%s' "$d"; return 0; }
  done
  return 1
}

TESSDIR="$(find_eng || true)"
if [ -z "$TESSDIR" ] && [ "$DO_DEPS" = 1 ]; then
  if [ "$IS_TERMUX" = 1 ]; then
    PK="$(pkg search 'tessdata|tesseract-data' 2>/dev/null | sed -n 's/^\([^\/ ]*\)\/.*/\1/p' | sort -u | grep -Ei 'eng$' | head -1 || true)"
    if [ -n "$PK" ]; then
      say "Memasang data bahasa: $PK"
      pkg install -y "$PK" || warn "pkg install $PK gagal"
    fi
  elif have apt-get && [ "$AUTO_INSTALL" = 1 ]; then
    sudo apt-get install -y tesseract-ocr-eng || warn "apt eng gagal"
  fi
  TESSDIR="$(find_eng || true)"
fi
if [ -z "$TESSDIR" ]; then
  warn "eng.traineddata belum ada -> mencoba unduh (tessdata_fast)"
  TESSDIR="$PREFIX/share/tessdata"
  mkdir -p "$TESSDIR" 2>/dev/null || TESSDIR="$HOME/.local/share/tessdata"
  mkdir -p "$TESSDIR" || die "tidak bisa membuat folder tessdata"
  URL="https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata"
  if have curl;      then curl -fL --retry 2 -o "$TESSDIR/eng.traineddata" "$URL" || warn "curl gagal"
  elif have wget;    then wget -O "$TESSDIR/eng.traineddata" "$URL" || warn "wget gagal"
  else warn "curl/wget tidak ada; pasang dulu: pkg install curl"; fi
fi
[ -f "$TESSDIR/eng.traineddata" ] || die "eng.traineddata tetap tidak tersedia. Unduh manual ke: $TESSDIR"
export TESSDATA_PREFIX="$TESSDIR"
ok "TESSDATA_PREFIX=$TESSDATA_PREFIX"
if have tesseract; then
  if tesseract --list-langs 2>/dev/null | grep -qx 'eng'; then ok "tesseract melihat 'eng'"
  else warn "tesseract --list-langs tidak menampilkan eng (TESSDATA_PREFIX sudah di-set di ws_env.sh)"; fi
else
  warn "binary CLI 'tesseract' tidak ada — tidak masalah, extractor memakai libtesseract API"
fi

# ---------------------------------------------------------------- env file
step "6/8 Menulis ws_env.sh + build_ws.sh"
ALL_CFLAGS="$OCV_CFLAGS $TESS_CFLAGS"
ALL_LIBS="$OCV_LIBS $TESS_LIBS"
OPT="-O2"; [ "$NATIVE" = 1 ] && OPT="-O3 -march=native"

cat > ws_env.sh <<EOF
# dibuat oleh $SCRIPT_NAME — source file ini sebelum build manual
export TESSDATA_PREFIX="$TESSDATA_PREFIX"
export PKG_CONFIG_PATH="${PKG_CONFIG_PATH:-}"
export WS_CXX="$CXX_BIN"
export WS_CFLAGS="$ALL_CFLAGS"
export WS_LIBS="$ALL_LIBS"
export WS_OPT="$OPT"
EOF
ok "ws_env.sh ditulis"

# ---------------------------------------------------------------- smoke test
step "7/8 Smoke test kompilasi (OpenCV + Tesseract)"
TMPD="$(mktemp -d 2>/dev/null || echo "./.ws_smoke_$$")"
mkdir -p "$TMPD"
cat > "$TMPD/smoke.cpp" <<'CPP'
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <tesseract/baseapi.h>
#include <iostream>
int main() {
    cv::Mat m(8, 8, CV_8UC1, cv::Scalar(0));
    cv::Mat g; cv::GaussianBlur(m, g, cv::Size(3, 3), 0);
    cv::Point2f s[4] = {{0,0},{8,0},{8,8},{0,8}};
    cv::Point2f d[4] = {{0,0},{8,0},{8,8},{0,8}};
    cv::Mat H = cv::getPerspectiveTransform(s, d);   // wajib calib3d di OpenCV 5
    tesseract::TessBaseAPI api;                      // libtesseract API
    (void)api.Init(nullptr, "eng");
    api.End();
    std::cout << "smoke OK: cv " << CV_VERSION << ", H " << H.rows << "x" << H.cols << "\n";
    return 0;
}
CPP
# shellcheck disable=SC2086
if $CXX_BIN -std=c++17 $OPT $ALL_CFLAGS "$TMPD/smoke.cpp" $ALL_LIBS -o "$TMPD/smoke" 2>"$TMPD/err.txt"; then
  ok "smoke test berhasil dikompilasi"
  "$TMPD/smoke" || warn "smoke binary gagal dijalankan"
else
  say "---- error kompilasi ----"; cat "$TMPD/err.txt"; say "-------------------------"
  rm -rf "$TMPD"
  die "OpenCV/Tesseract belum bisa dipakai kompilasi"
fi
rm -rf "$TMPD"

# ---------------------------------------------------------------- build
step "8/8 Build engine + extractor"
if [ "$DO_BUILD" = 0 ]; then
  say "(--deps-only) Build dilewati. Perintah build manual:"
  say "  source ./ws_env.sh"
  say "  $CXX_BIN -std=c++17 \$WS_OPT -pthread -DWS_WITH_IMAGE engine.cpp WordSearchImageExtractor.cpp \$WS_CFLAGS \$WS_LIBS -o engine"
  exit 0
fi

EX_DIR="utils"
EX_CPP="$EX_DIR/WordSearchImageExtractor.cpp"
EX_HPP="$EX_DIR/WordSearchImageExtractor.hpp"
[ -f "$EX_CPP" ] || die "$EX_CPP tidak ada"
[ -f "$EX_HPP" ] || die "$EX_HPP tidak ada"

if [ -z "$ENGINE_SRC" ]; then
  for f in engine.cpp wordsearch_engine.cpp main.cpp; do
    [ -f "$f" ] && { ENGINE_SRC="$f"; break; }
  done
fi
[ -n "$ENGINE_SRC" ] && [ -f "$ENGINE_SRC" ] || die "engine.cpp tidak ditemukan (pakai --engine <file.cpp>)"
ok "engine sumber: $ENGINE_SRC"

mkdir -p "$OUTDIR" || die "tidak bisa membuat outdir: $OUTDIR"
BIN="$OUTDIR/engine"
JFLAG=""; [ -n "$JOBS" ] && JFLAG="-j$JOBS"

cat > build_ws.sh <<EOF
#!/usr/bin/env bash
# dibuat oleh $SCRIPT_NAME — build ulang cepat
set -e
cd "\$(dirname "\$0")"
source ./ws_env.sh
exec "\$WS_CXX" -std=c++17 \$WS_OPT $JFLAG -pthread -DWS_WITH_IMAGE -I"$EX_DIR" \\
  "$ENGINE_SRC" "$EX_CPP" \$WS_CFLAGS \$WS_LIBS -o "$BIN"
EOF
chmod +x build_ws.sh 2>/dev/null || true
ok "build_ws.sh ditulis"

say "Mengompilasi (bisa lama di ARM)..."
# shellcheck disable=SC2086
if $CXX_BIN -std=c++17 $OPT -pthread -DWS_WITH_IMAGE -I"$EX_DIR" $ALL_CFLAGS \
     "$ENGINE_SRC" "$EX_CPP" $ALL_LIBS -o "$BIN" 2>build_err.txt; then
  rm -f build_err.txt
  ok "BUILD SUKSES -> $BIN"
else
  say "---- error build ----"; head -60 build_err.txt; say "---------------------"
  die "build gagal (log lengkap: build_err.txt)"
fi

if [ -x "$BIN" ]; then
  if printf '/quit\n' | "$BIN" >/dev/null 2>&1; then ok "engine bisa dijalankan"
  else warn "engine tidak merespons /quit — cek manual: ./$BIN"; fi
fi

say ""
say "${C_G}================= SELESAI =================${C_0}"
say "OpenCV      : ${OPENCV_PC:-manual} ${OCV_VER}"
say "Tesseract   : OK (API) | tessdata: $TESSDATA_PREFIX"
say "Binary      : $BIN"
say ""
say "Jalankan engine:"
say "  source ./ws_env.sh && ./$BIN"
say "  ws> /load papan.png"
say "  ws> /words words.txt"
say "  ws> /solve"
say ""
say "Build ulang cepat : ./build_ws.sh"
say "Benchmark         : clang++ -O2 -std=c++17 benchmark_ws.cpp -o bench_ws && ./bench_ws"
say "${C_G}===========================================${C_0}"