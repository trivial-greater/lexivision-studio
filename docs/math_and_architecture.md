# Mathematical Foundations & Architecture of LexiVision Studio

This document specifies the mathematical formulations implemented from scratch across the Computer Vision, Natural Language Processing, and Cross-Modal Alignment subsystems of `lexivision-studio`.

---

## 1. Multi-Scale Computer Vision Representation (`lexivision.vision`)

For an RGB image $I \in \{0,\dots,255\}^{H\times W\times 3}$ resized to $128\times 128$, `VisualFeatureExtractor` constructs a unit-normalized descriptor $v \in \mathbb{R}^{d_v}$ combining four complementary visual channels:

1. **Spatial Pyramid Color (LAB + Saturation-Weighted HSV):** Computed over the global frame plus $2\times 2$ spatial quadrants (`TL`, `TR`, `BL`, `BR`) so color identity and coarse spatial layout are preserved simultaneously.
2. **From-Scratch Multi-Cell HOG:** Sobel gradients $(G_x, G_y)$ yield magnitudes $M = \sqrt{G_x^2 + G_y^2}$ and unsigned orientations $\theta = \mathrm{atan2}(G_y, G_x) \bmod 180^\circ$, binned across 9 orientations over a $4\times 4$ lattice with L2-Hys clamping ($\le 0.25$) and renormalization.
3. **8-Channel Gabor Texture Filter Bank:** Real 2D Gabor kernels across 4 orientations $\theta \in \{0, \frac{\pi}{4}, \frac{\pi}{2}, \frac{3\pi}{4}\}$ and 2 wavelengths $\lambda \in \{5, 10\}$ extract mean and standard deviation energy per channel.
4. **Spectral & Composition Cues:** Radial 2D FFT low/mid/high-frequency energy ratios, Canny edge density, horizontal-vs-vertical gradient anisotropy, and luminance contrast.

---

## 2. NLP Representation & Structured Query Semantics (`lexivision.nlp`)

1. **From-Scratch BPE Subword Tokenizer:** Iteratively merges the most frequent adjacent symbol pairs $(a, b)$ across the corpus vocabulary (terminated by `</w>`), capturing morphological stems alongside word unigrams, bigrams, and a bilingual English/Chinese visual lexicon bridge.
2. **Okapi BM25 + Latent Semantic Analysis (LSA):** For term $w$ in document $d$ of length $|d|$:
   $$\mathrm{BM25}(w, d) = \frac{\mathrm{tf}(w, d)\,(k_1 + 1)}{\mathrm{tf}(w, d) + k_1\!\left(1 - b + b\frac{|d|}{\overline{|d|}}\right)} \cdot \ln\!\left(1 + \frac{N - \mathrm{df}(w) + 0.5}{\mathrm{df}(w) + 0.5}\right)$$
   Factorizing the document-term matrix $D = U\Sigma V^\top$ via SVD projects sparse token vectors into a dense $k$-dimensional semantic latent space $t_{\text{LSA}} = d V_k$, concatenated with explicit visual-concept indicators.
3. **Structured Negation & Spatial Priors:** Clauses following negation triggers (`not`, `without`, `不要`, `不含`) undergo semantic vector subtraction:
   $$t_{\text{query}} = \mathrm{norm}\!\left(t_{\text{pos}} - \gamma\, t_{\text{neg}}\right)$$
   Spatial cues (`top-left`, `右下角`, etc.) synthesize a continuous 2D Gaussian prior $G(x, y)$ over patch centers for grounding fusion.

---

## 3. Symmetric InfoNCE Dual-Encoder & Exact L2-Norm Backpropagation (`lexivision.multimodal`)

Dual 2-layer $\tanh$ MLP projection heads map standardized vision and text features onto the unit hypersphere $\mathbb{S}^{d_e - 1}$:

$$u_i = \tanh(v_i W_{v1} + b_{v1}) W_{v2} + b_{v2}, \qquad \hat{u}_i = \frac{u_i}{r_i}, \quad r_i = \sqrt{\|u_i\|_2^2 + \epsilon}$$

$$z_i = \tanh(t_i W_{t1} + b_{t1}) W_{t2} + b_{t2}, \qquad \hat{z}_i = \frac{z_i}{\rho_i}, \quad \rho_i = \sqrt{\|z_i\|_2^2 + \epsilon}$$

With learnable log-temperature $s = \ln(1/\tau)$, the scaled cosine similarity matrix is $L = e^s \hat{U}\hat{Z}^\top \in \mathbb{R}^{B\times B}$. The **Symmetric InfoNCE Loss** is:

$$\mathcal{L} = \frac{1}{2}\left[-\frac{1}{B}\sum_{i=1}^B \ln \frac{e^{L_{ii}}}{\sum_j e^{L_{ij}}} - \frac{1}{B}\sum_{j=1}^B \ln \frac{e^{L_{jj}}}{\sum_i e^{L_{ij}}}\right]$$

### Analytical Gradients (Verified via Central Finite Differences $< 10^{-5}$)

Let $P_{\text{row}} = \mathrm{softmax}_{\text{row}}(L)$ and $P_{\text{col}} = \mathrm{softmax}_{\text{col}}(L)$. Then:

$$\frac{\partial \mathcal{L}}{\partial L} = \frac{1}{2B}\big((P_{\text{row}} - I) + (P_{\text{col}} - I)\big), \qquad \frac{\partial \mathcal{L}}{\partial s} = \sum_{i,j}\frac{\partial \mathcal{L}}{\partial L_{ij}}\,L_{ij}$$

$$\frac{\partial \mathcal{L}}{\partial \hat{U}} = e^s \frac{\partial \mathcal{L}}{\partial L}\hat{Z}, \qquad \frac{\partial \mathcal{L}}{\partial \hat{Z}} = e^s \left(\frac{\partial \mathcal{L}}{\partial L}\right)^\top \hat{U}$$

Backpropagating through $\ell_2$-normalization onto the tangent space of the hypersphere gives:

$$\frac{\partial \mathcal{L}}{\partial u_i} = \frac{1}{r_i}\left(g_{\hat{u}_i} - \langle g_{\hat{u}_i}, \hat{u}_i\rangle\,\hat{u}_i\right)$$

Parameters are optimized with decoupled **AdamW** and cosine learning-rate annealing.

---

## 4. Regularized Canonical Correlation Analysis (Baseline)

For centered vision/text matrices $V_c, T_c$, we solve the regularized whitening SVD:

$$M = (\Sigma_{vv} + \lambda_v I)^{-1/2}\,\Sigma_{vt}\,(\Sigma_{tt} + \lambda_t I)^{-1/2} = A\Lambda B^\top$$

yielding projection matrices $W_v = (\Sigma_{vv} + \lambda_v I)^{-1/2} A_{:,:k}$ and $W_t = (\Sigma_{tt} + \lambda_t I)^{-1/2} B_{:,:k}$.

---

## 5. Patch-Level Visual Grounding & Leave-One-Out Attribution

Given an image $I$ decomposed into $5\times 5$ overlapping crops $\{P_{r,c}\}$, each patch is encoded into the shared InfoNCE hypersphere $\hat{u}_{r,c}$ and scored against query $\hat{z}_q$:

$$S(r, c) = (1 - \beta)\,\widetilde{\langle \hat{u}_{r,c}, \hat{z}_q \rangle} + \beta\,G_{\text{spatial}}(r, c)$$

Bicubic upsampling + Gaussian smoothing yields the Turbo attention heatmap, while the top-15% connected activation cluster around the peak determines the predicted bounding box. Query explainability computes Leave-One-Out token contributions $\Delta_w = \langle \hat{u}_I, \hat{z}_q\rangle - \langle \hat{u}_I, \hat{z}_{q \setminus \{w\}}\rangle$.
