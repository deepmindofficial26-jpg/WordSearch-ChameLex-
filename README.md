<p align="center">
  <img src="docs/assets/chamelex-wordsearch.png" alt="ChameLex — dark chameleon above a word-search board" width="760">
</p>

<h1 align="center">ChameLex — Word Search Engine</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Language-C%2B%2B17-blue.svg" alt="C++17">
  <img src="https://img.shields.io/badge/Engine-v1.4-informational.svg" alt="Engine v1.4">
  <img src="https://img.shields.io/badge/Search-8%20Directions-8a2be2.svg" alt="Eight directions">
  <img src="https://img.shields.io/badge/SIMD-SSE2%20%2B%20AVX2-007ec6.svg" alt="SSE2 and AVX2">
  <img src="https://img.shields.io/badge/Image%20OCR-OpenCV%20%2B%20Tesseract-green.svg" alt="OpenCV and Tesseract">
  <img src="https://img.shields.io/badge/Status-Under%20Development-orange.svg" alt="Under development">
</p>

---

**ChameLex** is a C++17 Word Search engine. It loads a letter board from a text file or an image, loads a list of target words, and searches for every occurrence across eight directions. The engine combines a letter-position index, selectable serial/parallel search modes, optional SIMD character comparison, and a persistent worker pool.

The repository also includes an image-extraction module and a standalone benchmark runner. Image loading is compiled into the engine when `WS_WITH_IMAGE` is enabled. The supplied setup script prepares the required dependencies and builds the image-enabled executable.

> **Version note:** The engine banner identifies the supplied implementation as **Word Search Engine v1.4**. This README describes the source contained in this archive; it does not declare a stable production release.

## Project overview

| Component | Responsibility |
|---|---|
| **ChameLex Word Search Engine** | Loads a board and target-word list, builds a letter-position index, searches in eight directions, aggregates matches, and displays/saves results. |
| **Word Search Image Extractor** | Detects and rectifies a word-search board in an image, extracts its letters with Tesseract OCR, and produces intermediate/review images and an extraction report. |
| **Benchmark System** | Runs the engine repeatedly and reports timing, workload, direction, worker, and memory statistics. |
| **Dependency and Build Script** | Checks or installs the C++ toolchain, OpenCV, Tesseract, Leptonica, and English tessdata; then builds the engine and helper scripts. |

## Architecture

The diagram separates board acquisition from the search pipeline. A board may already be available as text, or it may be extracted from an image first. The target-word list is loaded independently.

```mermaid
flowchart TD
    A["Board input"] --> B{"Input type?"}
    B -->|"Text file"| TXT["Load board text"]
    B -->|"JPG / JPEG / PNG"| IMG["Image extraction"]
    IMG --> DET["Board location + perspective correction"]
    DET --> OCR["Tesseract OCR + letter-grid validation"]
    OCR --> REVIEW["Extraction outputs / review"]
    REVIEW --> TXT

    TXT --> DIM["Resolve W × H and fill order"]
    DIM --> INDEX["Build A–Z position index"]
    WORDS["Target words file"] --> WLOAD["Load, normalize and deduplicate words"]
    INDEX --> READY{"Board and words ready?"}
    WLOAD --> READY

    READY --> CAND["Collect candidate start positions"]
    CAND --> SEARCH["Search in eight directions"]
    SEARCH --> MODE["Direct / indexed serial / indexed parallel"]
    MODE --> SIMD["Scalar or SIMD comparison"]
    SIMD --> AGG["Aggregate per-word matches"]
    AGG --> RESULT["Result board + report"]
    RESULT --> SAVE["Display / save / render answer image"]

    subgraph BENCH["Benchmark path"]
      DATA["Board + word files"] --> PREFLIGHT["Pre-flight validation"]
      PREFLIGHT --> RUNS["Warm-up and repeated engine runs"]
      RUNS --> STATS["Median, timing, workload, direction and RSS statistics"]
    end
```

### How the workflow operates

1. **Prepare a board.** Supply a text board or an image containing a word-search grid.
2. **Extract an image board, if needed.** The image pipeline locates the board, corrects its perspective, and reads the letter cells. The extraction path rejects uncertain/incomplete results rather than silently forcing a questionable board.
3. **Load the board.** `/load` reads the text or image. Text boards can use explicit dimensions; image boards use dimensions detected by extraction. The engine builds an index of every A–Z letter position.
4. **Load target words.** `/words` reads the word list, normalizes it for searching, and removes duplicates.
5. **Configure and search.** `/solve` searches all loaded words in the eight supported directions, using the selected search mode, worker count, SIMD setting, and chunk configuration.
6. **Inspect or export results.** Review the terminal result, show the original/result board, save a text result, or render an answer image when the board originated from an image.
7. **Benchmark.** Use the standalone benchmark runner or the engine's `/bench` and `/chunkbench` commands to measure repeated runs and configuration choices.

### Search engine — stages and mechanisms

The following describes the implementation in `engine.cpp`.

```mermaid
flowchart TD
    A["/solve"] --> B["Check board and word-list state"]
    B --> C["Use board's A–Z position index"]
    C --> D["Collect possible start positions per word"]
    D --> E{"Search mode"}
    E -->|"DIRECT_SERIAL"| F["Direct serial scan"]
    E -->|"INDEXED_SERIAL"| G["Indexed serial scan"]
    E -->|"INDEXED_PARALLEL_STATIC"| H["Static worker partition"]
    E -->|"INDEXED_PARALLEL_DYNAMIC"| I["Dynamic chunk scheduling"]
    F --> J["Directional character comparison"]
    G --> J
    H --> J
    I --> J
    J --> K["Scalar / SSE2 / AVX2 comparison path"]
    K --> L["Worker-local match buffers and counters"]
    L --> M["Aggregate matches by word"]
    M --> N["Build result mask and report"]
    N --> O["Display result / save / render"]
```

#### Stage 1 — Board loading and letter index

The engine accepts a board as a text file or, in an image-enabled build, as a `.jpg`, `.jpeg`, or `.png` image. Text boards are represented as uppercase A–Z letters and must contain exactly `W × H` cells. Dimensions may be supplied to `/load` or configured with `/dim`; the text fill order can be selected with `/fill row|col`.

After loading, the engine builds an index containing the board positions for each letter from A through Z. The board and its index are committed together, so an unsuccessful board load does not replace the previously active board.

The configured limits in `Config` include a maximum of 64 Mi cells, 100,000 words, and 1,024 characters per word. The board-file and word-file byte limits are also enforced by the loader.

#### Stage 2 — Word-list loading

`/words <file>` loads the target-word list. The loader supports a UTF-8 byte-order mark (BOM), normalizes words for the engine's A–Z search representation, and removes duplicate entries. Words longer than the configured maximum are tracked and reported rather than being treated as ordinary searchable words.

The board and word list are independent inputs. Both must be loaded before `/solve` can run.

#### Stage 3 — Candidate start-position collection

For each target word, the engine uses the board's letter-position index to identify positions containing the word's first letter. These positions form the candidate start set. This avoids treating every board cell as an equally likely starting point for every word.

The candidate-collection phase is measured separately from the directional search and result aggregation phases.

#### Stage 4 — Eight-direction search

Every candidate is checked along the engine's eight direction vectors:

| Direction | Movement |
|---|---|
| `RIGHT` | Left to right |
| `LEFT` | Right to left |
| `UP` | Bottom to top |
| `DOWN` | Top to bottom |
| `UP_RIGHT` | Diagonal up and right |
| `UP_LEFT` | Diagonal up and left |
| `DOWN_RIGHT` | Diagonal down and right |
| `DOWN_LEFT` | Diagonal down and left |

A candidate is accepted only when the complete word fits within the board bounds and its characters match along that direction. The result records the word identifier, start and end positions, direction, and worker identifier.

#### Stage 5 — Search modes

The engine exposes four search modes:

| Mode | Description |
|---|---|
| `DIRECT_SERIAL` | Direct serial search without the indexed parallel scheduling path. |
| `INDEXED_SERIAL` | Uses the letter-position index in a serial search. |
| `INDEXED_PARALLEL_STATIC` | Uses indexed search with static work distribution across workers. |
| `INDEXED_PARALLEL_DYNAMIC` | Uses indexed search with dynamically assigned chunks. |

The default engine configuration is `INDEXED_PARALLEL_DYNAMIC`. Parallel work is handled by a persistent thread pool rather than creating a new set of threads for every individual word-search task.

#### Stage 6 — SIMD character comparison

The implementation includes scalar comparison and compile/runtime-gated SSE2 and AVX2 comparison paths. `/simd` selects `off`, `auto`, `sse2`, or `avx2`.

- `off` uses scalar comparison.
- `auto` selects the best available compiled path supported by the CPU.
- `sse2` requests SSE2 when that path is compiled.
- `avx2` requests AVX2 when the CPU and build support it; otherwise the resolver falls back to scalar comparison.

SIMD is used for horizontal character comparison. It does not change the eight-direction search semantics.

#### Stage 7 — Parallel scheduling and aggregation

The engine supports a configurable worker count, up to the `Config::MAX_THREADS` limit. Dynamic mode can use automatic chunk sizing or a user-specified chunk size. Worker-local result buffers and counters reduce shared writes during the search; the aggregation phase then combines matches by target word and constructs the final result mask.

The report includes candidate counts, character comparisons, total matches, found/not-found/too-long word counts, worker activity, phase timings, and direction totals.

#### Stage 8 — Result and image rendering

The result board marks the cells belonging to found words. `/board` displays the original board and `/result` displays the result mask. `/save` writes a text representation of the result board.

When the active board was extracted from an image, the engine can create an answer image. The implementation draws one long colored capsule/line for each matched word over the original image so the matched path remains visible in its source context. `/render` can regenerate this answer image from the last solve.

## Quick start

### 1. Requirements

- A C++17-compatible compiler (`clang++` or `g++`).
- `pthread` support.
- OpenCV with the `core`, `imgproc`, `imgcodecs`, and `calib3d` modules for image-enabled builds.
- Tesseract development library and headers.
- Leptonica development library.
- English Tesseract language data (`eng.traineddata`).
- `pkg-config` is recommended for discovering dependency compile and link flags.
- Bash for the supplied setup script.

The setup script is designed to support Termux on Android/ARM64 and provides package hints for common desktop Linux distributions. It checks the available OpenCV package metadata and can use a manual include/library fallback. The script accepts OpenCV 4.x package metadata as a compatibility fallback, while its primary documented target is OpenCV 5.

### 2. Install dependencies and build (recommended)

Run from the repository root:

```bash
bash setup_ws_deps.sh
```

The script checks the toolchain and dependencies, verifies the OpenCV/Tesseract headers with a smoke-test compilation, writes `ws_env.sh` and `build_ws.sh`, and builds the image-enabled engine.

Useful script options:

| Option | Purpose |
|---|---|
| `--deps-only` | Prepare/check dependencies but skip the final engine build. |
| `--build-only` | Skip dependency installation and build using the current environment. |
| `--native` | Use `-O3 -march=native`; the resulting binary is not portable to all CPUs. |
| `--no-upgrade` | Skip the package upgrade step. |
| `--auto-install` | Allow the script's supported desktop package installation path. |
| `--engine <file.cpp>` | Select an engine source file. |
| `--cxx <compiler>` | Select the C++ compiler. |
| `--outdir <directory>` | Choose the output directory. |
| `-j <n>` / `--jobs <n>` | Pass a parallel job setting to the generated build script. |
| `--help` | Display script usage. |

After a successful build:

```bash
source ./ws_env.sh
./engine
```

The setup script writes `build_ws.sh` for subsequent builds in the same configured environment:

```bash
./build_ws.sh
```

### 3. Manual image-enabled build

If the dependencies are already installed and `pkg-config` can locate OpenCV and Tesseract:

```bash
clang++ -std=c++17 -O2 -pthread -DWS_WITH_IMAGE -Iutils \
  engine.cpp utils/WordSearchImageExtractor.cpp \
  $(pkg-config --cflags --libs opencv5 tesseract lept) \
  -o engine
```

If your system exposes OpenCV under another `pkg-config` name, replace `opencv5` with the detected module (commonly `opencv4`). The exact package name depends on the installed distribution.

### 4. Build without image extraction

The engine source supports a build without `WS_WITH_IMAGE`. In that configuration, image loading and image-answer rendering are unavailable; text-board searching remains available.

```bash
clang++ -std=c++17 -O2 -pthread engine.cpp -o engine
```

### 5. Build the standalone benchmark runner

The benchmark runner is a separate executable and does not require the OpenCV/Tesseract link flags:

```bash
clang++ -O2 -std=c++17 utils/benchmark_ws.cpp -o bench_ws
```

Run it with:

```bash
./bench_ws
```

The benchmark runner uses POSIX process and pipe APIs, so its implementation targets Unix-like environments.

## Using the engine

Start the executable:

```bash
./engine
```

The interactive prompt is `ws>`. Commands begin with `/`.

### Basic workflow

For a text board:

```text
ws> /load board.txt 15 15
ws> /words words.txt
ws> /solve
ws> /board
ws> /result
ws> /save result.txt
```

For an image board:

```text
ws> /load puzzle.png
ws> /words words.txt
ws> /solve
```

If the board came from an image, the solve flow can ask whether to create an answer image. The image extraction path requires a clean, complete grid; uncertain extraction is rejected rather than forced.

### Command reference

| Command | Purpose |
|---|---|
| `/help` | Show the interactive command list and usage notes. |
| `/load <file.txt> [W H]` | Load a text board. Optional dimensions define its width and height. |
| `/load <image.jpg/png>` | Extract a board from an image when built with image support. |
| `/words <file>` | Load the target-word list. |
| `/solve` | Search loaded words and display the report/result. |
| `/render [file.png]` | Regenerate the answer image from the last solve when the board originated from an image. |
| `/bench [runs]` | Benchmark the engine's search modes and SIMD paths with warm-up and repeated runs. |
| `/chunkbench [runs]` | Compare dynamic chunk settings: auto, 16, 32, 64, 128, 256, and 512. |
| `/gen W H N [seed]` | Generate a board and word list for testing, then auto-load the generated data. |
| `/threads <n>` | Set the worker count (1–256). |
| `/mode direct\|serial\|static\|dynamic` | Select the search mode. |
| `/simd off\|auto\|sse2\|avx2` | Select the horizontal SIMD comparison path. |
| `/chunk <n>\|auto` | Set the dynamic chunk override or restore automatic sizing. |
| `/fill row\|col` | Set text-board fill order. Image boards always use row-major order. |
| `/dim W H` | Set explicit dimensions for text boards. |
| `/dim auto` | Return text-board dimensions to automatic-square mode. |
| `/strict on\|off` | Control handling of unsupported characters in text input. |
| `/info` | Show board, index, memory, RSS, limits, and image status. |
| `/board [full]` | Display the original board. |
| `/result [full]` | Display the result board; unmarked cells are shown as `.`. |
| `/save <file>` | Save the completed result board as text. |
| `/clear` or `/lobby` | Return to the lobby screen. |
| `/quit` or `/exit` | Exit the engine. |

**Input rules:** the board search representation uses uppercase letters A–Z. The number of board letters must equal `W × H`. Board coordinates are zero-based internally.

### Search configuration examples

Use serial indexed search:

```text
ws> /mode serial
ws> /solve
```

Use dynamic parallel search with eight workers and automatic chunk sizing:

```text
ws> /mode dynamic
ws> /threads 8
ws> /chunk auto
ws> /solve
```

Request automatic SIMD selection:

```text
ws> /simd auto
ws> /solve
```

These commands change runtime configuration; they do not modify the source files.

## Image extraction

Image extraction is integrated into the engine when it is built with `-DWS_WITH_IMAGE` and linked with `utils/WordSearchImageExtractor.cpp`.

Supported input extensions shown by the engine banner are `.jpg`, `.jpeg`, and `.png`.

The image path includes board location, perspective correction, letter-grid detection, OCR, and validation. The engine also contains a smart locator path that can attempt multiple configurations and overlapping image tiles when locating a board. Objects outside the board are intended to be ignored by the locator.

The extraction module writes intermediate image outputs and an extraction report. The exact output paths are derived from the configured output directory and source image name. The engine's image loading flow uses the extracted row-major letter sequence to create the active board.

**Extraction is deliberately conservative.** If the grid is incomplete or OCR contains uncertain cells, the engine stops the image load and asks for a better source image instead of silently accepting uncertain letters. Check the extraction output and source image when a load fails.

When a successful image-origin board is solved, the answer renderer can draw a distinct capsule-shaped path for each found word over the original image. Words that are not found do not receive a highlighted path.

## Benchmarking

There are two benchmark entry points.

### Engine-integrated benchmarks

Inside the engine:

```text
ws> /bench
ws> /chunkbench
```

- `/bench [runs]` compares the search modes and available SIMD paths, using warm-up and repeated measurements.
- `/chunkbench [runs]` sweeps the configured dynamic chunk-size candidates.

### Standalone benchmark runner

Build and run:

```bash
clang++ -O2 -std=c++17 utils/benchmark_ws.cpp -o bench_ws
./bench_ws
```

The standalone runner performs pre-flight checks for board and word-list inputs, launches engine runs, and summarizes repeated measurements. It reports:

- Successful and failed runs.
- Board dimensions and number of target words.
- Search mode, SIMD path, and chunk configuration.
- Minimum, median, mean, maximum, and standard deviation for total and search time.
- Candidate positions, character comparisons, matches, and found/not-found/too-long word counts.
- Worker activity and the largest worker share.
- Candidate collection, search, aggregation, board-load, index-build, and word-load timings.
- Direction totals for all eight directions.
- Current and peak resident memory (RSS).
- Cross-engine median comparisons when multiple engine executables are supplied.

Benchmark measurements depend on the machine, compiler, build flags, CPU SIMD support, board, word list, and system load. Record those details when comparing results. A single run is not a general performance guarantee.

## Repository layout

```text
.
├── README.md
├── engine.cpp
├── setup_ws_deps.sh
├── utils/
│   ├── WordSearchImageExtractor.cpp
│   ├── WordSearchImageExtractor.hpp
│   ├── WordSearchImageExtractorTests.cpp
│   └── benchmark_ws.cpp
└── docs/
    └── assets/
        └── chamelex-wordsearch.png
```

## Development status

<details>
<summary><strong>Under development — validation and release considerations</strong></summary>

The archive contains the engine, image-extraction implementation, extractor tests, benchmark runner, and dependency/build script. Their presence documents implemented components, but does not by itself establish a stable release or comprehensive end-to-end validation on every supported platform.

Areas to validate during continued development include:

- verify board and word-list behavior against a reproducible collection of text fixtures;
- test all eight directions, edge boundaries, repeated occurrences, and words longer than the board dimensions;
- run the extractor tests against representative board images with different sizes, lighting, rotation, perspective, and surrounding objects;
- verify OCR rejection behavior for incomplete or ambiguous grids;
- compare serial and parallel modes for identical match sets;
- test SIMD fallback behavior on CPUs without the requested instruction set;
- record repeatable benchmark datasets and the compiler, CPU, and build configuration;
- verify the setup script on each target platform and document any platform-specific dependency differences.

</details>

## Contributing

Contributions and issue reports are welcome. When proposing a change:

1. Identify the affected area (search engine, image extraction, benchmark runner, or build setup).
2. Include a small reproducible board and word list for search-related changes.
3. Include a representative source image and extraction outputs for image-pipeline changes.
4. Record compiler, dependency versions, CPU features, and build flags.
5. Include repeatable before/after benchmark measurements for performance-related changes.
6. Avoid committing generated binaries, private data, or unrelated local files.

## License

The supplied archive does not contain a `LICENSE` file. No license is declared by this README. Add a license file and update this section if the project owner intends to distribute the repository under a specific license.

---

<p align="center">
  <sub>ChameLex — Word Search Engine</sub>
</p>
