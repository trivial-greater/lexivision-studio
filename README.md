# LexiVision Studio

> **From-Scratch Multimodal Vision-Language Retrieval, Patch-Level Visual Grounding & CLIP-Style Contrastive Learning Desktop Web App.**

[![CI](https://github.com/trivial-greater/lexivision-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/trivial-greater/lexivision-studio/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`lexivision-studio` is both a **from-scratch multimodal ML engine (CV + NLP)** and a **ready-to-run local desktop Web application** (zero external web-framework or GPU dependencies).

---

## Roadmap & Live Progress

| Milestone | Scope | Linked Issues | Status |
| :--- | :--- | :--- | :--- |
| **M1: Architecture & CV Engine** | Scaffolding, CI, privacy audit, multi-scale CV descriptors (HOG/Gabor/LAB/SPM), spatial patch grid, procedural GT multimodal benchmark dataset | `#1`, `#2` | Completed |
| **M2: NLP Semantics & Parser** | From-scratch BPE/Subword + Char-Ngram tokenizer, BM25 + LSA semantic embedder, structured visual attribute/spatial/negation query parser | `#3` | Completed |
| **M3: Cross-Modal Alignment & Grounding** | Pure-NumPy CLIP-style symmetric InfoNCE dual-encoder (exact L2-norm Jacobian backprop + AdamW), Regularized CCA baseline, patch-level Visual Grounding | `#4`, `#5` | Completed |
| **M4: LexiVision Studio Web App** | SQLite multimodal gallery index, threaded Python REST API server, dark glassmorphic interactive UI, drag-drop upload & live InfoNCE trainer | `#6`, `#7` | Completed |
| **M5: Benchmarks, Live UI Audit & Release** | InfoNCE vs Reg-CCA retrieval/grounding benchmarks, publication figures, math derivations, live UI verification & `v0.1.0` Release | `#8` | In Progress |
