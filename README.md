# LexiVision Studio

> **From-Scratch Multimodal Vision-Language Retrieval, Patch-Level Visual Grounding & CLIP-Style Contrastive Learning Desktop Web App.**

[![CI](https://github.com/trivial-greater/lexivision-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/trivial-greater/lexivision-studio/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release v0.1.0](https://img.shields.io/badge/release-v0.1.0-16a34a.svg)](https://github.com/trivial-greater/lexivision-studio/releases)

`lexivision-studio` bridges **Computer Vision**, **Natural Language Processing**, and **Cross-Modal Contrastive Representation Learning** in pure NumPy / SciPy / OpenCV—packaged as a sleek, zero-external-web-framework local desktop Web application with SQLite persistence.

![LexiVision Studio Live UI](figures/studio_ui_live.png)

---

## Roadmap & Milestone Tracker

| Milestone | Scope | Linked Issues | Status |
| :--- | :--- | :--- | :--- |
| **M1: Architecture & CV Engine** | Scaffolding, CI (Py 3.11–3.13), privacy audit, multi-scale CV descriptors (LAB/HSV SPM, from-scratch HOG, 8-ch Gabor bank, 2D FFT), spatial patch grid, procedural GT multimodal benchmark | `#1`, `#2` | Completed |
| **M2: NLP Semantics & Parser** | From-scratch BPE subword tokenizer (EN/ZH visual bridge), Okapi BM25 + SVD/LSA semantic embedder, negation subtraction & 2D spatial prior parser | `#3` | Completed |
| **M3: Cross-Modal Alignment & Grounding** | Pure-NumPy CLIP symmetric InfoNCE dual-encoder (exact L2-norm Jacobian backprop + AdamW, verified via finite-diff gradcheck `<1e-5`), Regularized CCA baseline, patch-level Visual Grounding & Leave-One-Out token attribution | `#4`, `#5` | Completed |
| **M4: LexiVision Studio Web App** | SQLite multimodal gallery store, threaded Python REST API server, dark glassmorphic 4-tab interactive Studio UI & Windows one-click launcher (`launch_studio.bat`) | `#6`, `#7` | Completed |
| **M5: Benchmarks, Live UI Audit & Release** | Held-out 120-scene retrieval & 60-object grounding benchmarks, publication-grade figures, math derivations, live browser QA & `v0.1.0` Release | `#8` | Completed |

---

## Key Features of the Studio Software

1. **Cross-Modal Search (EN & ZH):** Query local galleries using English or Chinese natural language, negation clauses (`not dark`, `不要暗色`), spatial cues (`top-left`, `右下角`), or **Composed Image + Text** retrieval (`ref image + modifier text` with adjustable weight $\alpha$). Switch live between **CLIP InfoNCE** and **Regularized CCA**.
2. **Patch-Level Visual Grounding Inspector:** Computes $5\times 5$ overlapping cross-modal attention scores, renders a smooth Turbo heatmap overlay with predicted bounding box and attention peak, displays the $5\times 5$ score matrix, and computes **Leave-One-Out per-token attribution bars**.
3. **Upload & Image → Text Tagging:** Drag-and-drop any local PNG/JPG/WEBP photo to obtain zero-shot semantic tag predictions and nearest multimodal neighbors, or index it persistently into SQLite.
4. **Interactive Contrastive Learning Lab:** Tune epochs, initial temperature $\tau$, learning rate, embedding dimension, and weight decay—retrain pure-NumPy InfoNCE & Reg-CCA live on your gallery and watch the dual-axis SVG Loss / Recall@1 dynamics update in real time.

---

## Benchmark Results (Reproducible via `scripts/run_benchmarks.py`)

Evaluated on **120 procedural multimodal scenes** (90 train / 30 unseen held-out test scenes, **60 unseen ground-truth object bounding boxes**; raw JSON in [`results/benchmark_summary.json`](results/benchmark_summary.json), full derivations in [`docs/math_and_architecture.md`](docs/math_and_architecture.md)).

### 1. Held-Out Bidirectional Cross-Modal Retrieval (`N_test = 30`)

![Cross-Modal Retrieval Benchmark](figures/retrieval_benchmark.png)

| Alignment Method | T2I R@1 ↑ | T2I R@5 ↑ | T2I MRR ↑ | I2T R@1 ↑ | I2T R@5 ↑ | I2T MRR ↑ | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | 6.7% | 13.3% | 0.144 | 3.3% | 13.3% | 0.121 | — |
| Regularized CCA *(Linear)* | **100.0%** | **100.0%** | **1.000** | 83.3% | **100.0%** | 0.906 | 0.04s |
| **CLIP InfoNCE *(Pure-NumPy MLP)*** | 80.0% | **100.0%** | 0.894 | **93.3%** | **100.0%** | **0.961** | 0.82s |

> **Key Takeaway:** Because symmetric InfoNCE optimizes both $I \to T$ and $T \to I$ cross-entropy simultaneously on the unit hypersphere (learning temperature $\tau = 0.0633$), it outperforms linear Reg-CCA by **+10.0% on held-out Image → Text R@1 (`93.3%` vs `83.3%`)** while achieving **100% Recall@5** in both directions in under 1 second on CPU.

---

### 2. Held-Out Patch-Level Visual Grounding (`60 Unseen Objects`)

![Visual Grounding Showcase](figures/grounding_showcase.png)

| Grounding Mode | Pointing Game Acc ↑ | Mean IoU ↑ | IoU@0.25 ↑ |
| :--- | :---: | :---: | :---: |
| Random Patch Baseline | 26.7% | 0.095 | 18.3% |
| **CLIP Zero-Spatial Hint** *(color + shape only)* | **61.7%** | **0.281** | **55.0%** |
| **CLIP + Spatial Prior Fusion** *(full phrase)* | **93.3%** | **0.469** | **93.3%** |

---

### 3. Shared Hypersphere Vision-Language Embedding Space

![Shared Embedding Space](figures/embedding_space.png)

---

## Launch the Desktop Web App

### Option 1: One-Click Launcher (Windows)

Double-click [`launch_studio.bat`](launch_studio.bat) — automatically starts the local backend and opens `http://127.0.0.1:8765` in your browser.

### Option 2: CLI / Python

```bash
git clone https://github.com/trivial-greater/lexivision-studio.git
cd lexivision-studio
pip install -e .

# Launch LexiVision Studio (bootstraps 48 demo scenes into SQLite on first run)
lexivision serve --host 127.0.0.1 --port 8765
```

### Run Tests, Benchmarks & Privacy Audit

```bash
python scripts/privacy_check.py
python -m unittest discover -s tests -v
python scripts/run_benchmarks.py
```

---

## Project Layout

```text
lexivision-studio/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11–3.13 + privacy audit)
├── docs/math_and_architecture.md   # Complete CV/NLP/InfoNCE/CCA/Grounding mathematical derivations
├── figures/                        # Live UI screenshot & publication-grade benchmark figures
├── results/benchmark_summary.json  # Structured quantitative benchmark JSON
├── launch_studio.bat               # Windows one-click desktop Web app launcher
├── scripts/
│   ├── privacy_check.py            # Pre-commit & CI secret / PII / local-path scanner
│   └── run_benchmarks.py           # Reproducible retrieval & visual grounding benchmark suite
├── src/lexivision/
│   ├── vision/                     # Multi-scale HOG/Gabor/LAB/SPM, PatchGrid, GT scenes
│   ├── nlp/                        # From-scratch BPE tokenizer (EN/ZH), BM25+LSA, query parser
│   ├── multimodal/                 # Pure-NumPy CLIP InfoNCE, Reg-CCA, VisualGrounder, metrics
│   ├── app/                        # SQLite GalleryStore, StudioEngine, REST API & dark glass UI
│   └── cli.py                      # `lexivision serve` CLI
└── tests/                          # Unit, InfoNCE finite-diff gradcheck & REST E2E tests
```

## License

MIT License — see [LICENSE](LICENSE).
