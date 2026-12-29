# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

Meniscus replaces the four-tool single-cell preprocessing chain — ambient RNA removal, doublet detection, normalization plus HVG-PCA, and batch integration or denoising — with one Negative Binomial count-physics model.

Built on row-block streamed sparse shards (under 2^31 nonzeros per shard, with backed AnnData support), Meniscus scaled to 1,059,210 real-density 10x cells (2.234B nonzeros, 23,036 active genes) on a single GPU in v0.8.4 and reaches 0.7009 All-9 open scIB mean (0.7291 across 7 clean-integer cohorts; v0.8.4 latent core unchanged in v0.9.0).

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## What Is New in v0.19.0

v0.19.0 upgrades Meniscus's ambient RNA module (`_ambient.py` + `model.py`) to an **equal-terms depth-growth generative model with empirical droplet-variance lineage merging and Vuong gene-sampling uncertainty**, paired with **bounded 8M-nnz row-slabbed deterministic droplet sorting and exact `P = 25` basis BLAS factorization** — while leaving spectral embedding, doublet detection, flow calibration, occupancy, alignment, and denoising **100% byte-for-byte unchanged (`0.0000` delta across all 15 open doublet cohorts, all 6 depth-thinning cohorts, Kang, MCV, and all 14/14 same-container GPU embedding & doublet hashes)**:

- **Real-tissue & barnyard ambient sweep across all 6/6 open cohorts (at 99.06%–99.93% native retention):** Brain E18 with empties rises **14.47% -> 33.17%** (**+18.70 pp**, faster **31.20 -> 27.28 s**, lower VRAM **3.48 -> 2.96 GB**); PBMC 5' de novo rises **23.28% -> 28.52%** (**+5.24 pp**) and with empties **27.68% -> 28.72%** (**31.28 -> 27.00 s**); Heart 10k rises **21.66% -> 24.54%** de novo and **23.52% -> 24.74%** with empties; 20k PBMC rises **31.35% -> 31.59%** de novo and **31.06% -> 31.66%** with empties; `hgmm_1k_v3` barnyard rises **76.37% -> 84.67%** with empties (**+8.30 pp**) and **76.62% -> 80.58%** de novo (**+3.96 pp**); `sc3` 10k barnyard rises **88.39% -> 91.81%** with empties and **90.47% -> 93.94%** de novo (both faster, **57.74 -> 54.78 s** and **55.51 -> 53.14 s**).
- **Hostile & format nulls driven to zero, sharper permutation stability:** 21-draw heavy-noise depth-gradient `fog` false claims drop **14 / 21 -> 0 / 21** (**0.0000%**); genuine 2D-Poisson binary `0/1` and `normalize_total+log1p` float32 format nulls drop **12.485894% / 13.273161% -> 0.000000%** via a molecule-count pairing test; Class-2 `pbmc_5p` row-shuffle ambient drift tightens **6.3x** (**0.044269% -> 0.007063%**) and column-shuffle drift tightens **1.7x** (**0.001491% -> 0.000880%**); all 5 mandatory null classes remain 100% clean.
- **Zero downstream regressions, fewer open cliffs (`22 -> 3`) & bounded GPU/CPU memory:** All 15/15 open doublet cohorts (`open_8 = 0.6196`, `all_15 = 0.5707`, 5-seed flips **3.53%**, `pure_hm-12k = 0`), all 6/6 `+40k` real-empty cohorts, `119k 8-ch` GPU (**270.00 -> 243.41 s**, VRAM **7.49 GB**), `40x`-PCR `QuadAUROC` (**0.4885**), Kang (**0.9979 / 0.6647**), MCV, `sc3` / `HMEC-orig` physical NVML (**13.510 -> 13.498 GiB** / **15.338 -> 15.327 GiB**), and **254 / 254 tests pass** across both PyTorch 2.16 and PyTorch 2.8 (`ast.If` net **-14** branches, `0` new dependencies). On genuine 2D-Poisson `0.5x / 2x` sweeps across all 20 scalar/tuple `_ambient.py` constants, **19 / 20 are `HARMLESS_FLAT`** with `0 / 40` null or `fog` breaks (only `SWAP_SPREAD = 0.4` remains sensitive on planted soup).
- **Honest CPU/GPU runtime trade:** Equal-terms soup-vs-no-soup rival settling and iterative droplet sorting increase single-machine 8-thread CPU wall time (`c3d-highmem-16`, 8 threads: `300k_1ch` **838.83 -> 1561.35 s**, `119k_8ch` **1370.01 -> 2564.71 s**, `100k_1ch` **404.15 -> 819.37 s**, `wide_4kx20k` **169.93 -> 178.36 s**) and small-tissue GPU peak NVML (`+1.7`–`+3.8 GiB` on 1k–10k tissues; `sc3` and `HMEC-orig` stay flat at **20.491 / 22.002 GiB**).

### Paired v0.19.0 Ambient Accuracy, Hostile Nulls, Physical Memory (`Host + NVML`), Speed & Megascale CPU Benchmarks (Same-Run Paired vs v0.18.0)

Each CPU row ran sequentially in isolated OS subprocesses on the **same dedicated Google Cloud Spot `c3d-highmem-16` VM (`8` threads)**; each GPU cohort ran sequentially in isolated OS subprocesses on the **same NVIDIA L40S GPU container** on the exact v0.19.0 source tree (verifying 14/14 bit-exact `sha_Z` and `sha_dbl` across all paired NVML cohorts). Every benchmark row from v0.18.0 is preserved below alongside the new `fog` and format-null rows.

| Benchmark / Invariant | Meniscus v0.18.0 | Meniscus v0.19.0 |
|---|---:|---:|
| 6-tissue mean physical Host+NVML / NVML VRAM de novo (GiB) | 12.630 / 6.845 | **14.668 / 8.831** |
| 6-tissue mean physical Host+NVML / NVML VRAM empty (GiB) | 12.920 / 7.026 | **14.725 / 8.787** |
| SC3 physical Host+NVML / NVML VRAM de novo (GiB) | 20.459 / 13.510 | **20.491 / 13.498** |
| 20k PBMC physical Host+NVML / NVML VRAM de novo (GiB) | 14.786 / 8.299 | **15.295 / 8.756** |
| HMEC-orig-MULTI physical Host+NVML / NVML VRAM (GiB) | 21.957 / 15.338 | **22.002 / 15.327** |
| Perez 111k physical Host+NVML / NVML VRAM (GiB) | 54.996 / 8.865 | **56.083 / 9.953** |
| 40x-PCR PBMC 5p 3x-thinning QuadAUROC z+z^2 (1x / 40x) | 0.4943 / 0.4885 | **0.4942 / 0.4885** |
| 3x-thinning 6-cohort mean QuadAUROC z+z^2 (Refit / Inductive) | 0.5289 / 0.5402 | **0.5289 / 0.5402** |
| 3x-thinning 20k PBMC QuadAUROC z+z^2 (Refit / Inductive) | 0.5016 / 0.5342 | **0.5016 / 0.5342** |
| 3x-thinning PBMC 5p QuadAUROC z+z^2 (Refit / Inductive) | 0.5042 / 0.5272 | **0.5042 / 0.5272** |
| 3x-thinning Heart 10k QuadAUROC z+z^2 (Refit / Inductive) | 0.5807 / 0.5608 | **0.5807 / 0.5608** |
| 3x-thinning Kang IFN-beta QuadAUROC z+z^2 (Refit / Inductive) | 0.5034 / 0.4932 | **0.5034 / 0.4932** |
| 3x-thinning PBMC-ch QuadAUROC z+z^2 (Refit / Inductive) | 0.4939 / 0.5015 | **0.4939 / 0.5015** |
| 3x-thinning sc3 QuadAUROC z+z^2 (Refit / Inductive) | 0.5896 / 0.6245 | **0.5896 / 0.6245** |
| 8-channel 119k PBMC 274.4M nnz (L40S s / VRAM GB / doublets) | 270.00 / 7.49 / 7896 | **243.41 / 7.49 / 7886** |
| Over-called SC3 + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.9086 / 96.98% / 8 / 63.94 | **0.9086 / 96.98% / 8 / 57.89** |
| Over-called HTO + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.3922 / 27.05% / 3 / 30.71 | **0.3922 / 27.05% / 3 / 29.20** |
| Over-called PBMC-ch + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.5778 / 44.95% / 2 / 26.90 | **0.5778 / 44.95% / 2 / 24.35** |
| Over-called PBMC 5p + 40k distinct real empties (cell calls / empty FPs / K / L40S s) | 637 / 0 / 26 / 32.45 | **637 / 0 / 26 / 32.46** |
| Over-called Brain + 40k distinct real empties (K / empty FPs / L40S s) | 53 / 1 / 30.58 | **53 / 1 / 26.71** |
| Over-called Heart + 40k distinct real empties (K / cell calls / empty FPs / L40S s) | 66 / 362 / 1 / 36.10 | **66 / 362 / 1 / 34.83** |
| 2-batch PBMC 5p Batch 1 + 20k real empties (B1 cell calls / B1 empty FPs) | 302 / 0 | **302 / 0** |
| 40x-PCR PBMC 5p + 4k real empties (1x / 40x cell calls / empty FPs) | 125 / 134 / 0 | **125 / 134 / 0** |
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | 1.517 / 1.503 / 1.564 | **1.605 / 1.572 / 1.613** |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | 1.562 / 7.70 | **1.665 / 5.95** |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | 0.328 / 0.148 | **0.300 / 0.112** |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.4999 / 0.5060 | **0.4999 / 0.5060** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5305 / 0.5238 | **0.5305 / 0.5238** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.4970 / 0.5093 | **0.4970 / 0.5093** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5069 / 0.4997 | **0.5069 / 0.4997** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5048 / 0.5106 | **0.5048 / 0.5106** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5003 / 0.4907 | **0.5003 / 0.4907** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8949 / 0.7788 | **0.8949 / 0.7788** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.4961 / 0.4952 | **0.4961 / 0.4952** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.4940 / 0.5307 / 43.45 | **0.4940 / 0.5307 / 47.75** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 1.50 / 1.60 | **1.41 / 1.54** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 79.27 / 1675.7 | **111.54 / 4269.4** |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 169.93 / 2313.4 | **178.36 / 2937.9** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.6196 | **0.6196** |
| Same-species 4-cohort mean (F1) | 0.4506 | **0.4506** |
| Barnyard 4-cohort mean (F1) | 0.7887 | **0.7887** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5707 / 0.8480 / 0.6500 / 0.0723 | **0.5707 / 0.8480 / 0.6500 / 0.0723** |
| All-15 open doublet panel total wall time (L40S s) | 321.18 | **385.36** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8762 / 56.03 / 9.73 | **0.8762 / 54.86 / 9.73** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.3797 / 0.3376 | **0.3797 / 0.3376** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8987 / 5.03 | **0.8987 / 5.03** |
| hm-6k (F1 / VRAM GB) | 0.8967 / 3.40 | **0.8967 / 4.78** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4804 / 4.97 | **0.4804 / 4.97** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3312 | **0.3312** |
| Xi-Li pbmc-ch (F1) | 0.6068 | **0.6068** |
| GSE152981 PBMC HTO doublets (F1) | 0.3839 | **0.3839** |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2703 / 46.31 / 7.96 | **0.2703 / 58.39 / 7.96** |
| Pure-singlet false doublets (hm-12k / sc3) | 0 / 13 | **0 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 3.53% | **3.53%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 32.52 / 43.65 | **32.51 / 43.82** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 27.68% / 23.28% / 2.96 | **28.72% / 28.52% / 4.33** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 14.47% / 0.00% / 3.48 | **33.17% / 0.00% / 2.96** |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 23.52% / 21.66% / 3.28 | **24.74% / 24.54% / 4.13** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 31.06% / 31.35% / 42.61 / 6.87 | **31.66% / 31.59% / 44.73 / 6.87** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 76.37% / 76.62% / 2.83 | **84.67% / 80.58% / 3.92** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 88.39% / 57.74 / 9.91 / 8350.9 | **91.81% / 54.78 / 9.91 / 8398.7** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 113.63 / 5.79 / 47235.6 | **144.57 / 5.89 / 47234.9** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9979 / 0.6647 / 38.70 / 2.96 | **0.9979 / 0.6647 / 43.25 / 4.17** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07283 / 0.04775 | **0.07283 / 0.04775** |
| Same-host 8-thread CPU 300k x 4k (329.2M nnz) wall (s) / host RSS (GiB) | 838.83 / 9.829 | **1561.35 / 10.066** |
| Same-host 8-thread CPU 119k x 4k 8-channel (130.8M nnz) wall (s) / host RSS (GiB) | 1370.01 / 7.166 | **2564.71 / 6.755** |
| Same-host 8-thread CPU 100k x 4k (109.8M nnz) wall (s) / host RSS (GiB) | 404.15 / 5.505 | **819.37 / 5.442** |
| Hostile depth-gradient fog null (21 draws, false claims) | 14 | **0** |
| Format null strictly binary 0-1 6-type 10x (% removed) | 12.49% | **0.00%** |
| Format null normalize-total log1p float32 6-type 10x (% removed) | 13.27% | **0.00%** |

## Prior Release Highlights (v0.18.0)

v0.18.0 delivers a **zero-dependency, bit-exact megascale CPU storage and operator factorization** across `_ambient.py`, `_spectral.py`, `_doublet.py`, `_flow.py`, `_alignment.py`, `_directmark.py`, and `model.py` — slashing single-machine 8-thread CPU fit time by **1.41x–1.90x** and host RAM by **0.78–1.55 GiB** with **zero new statistical constants** (`22` unchanged) and **100.000% exact parity** across all 7 CPU cohorts, all 15 open doublet cohorts, all 6 ambient tissues, all 6 `3x`-thinning cohorts, all 5 null classes, and all 14 paired GPU physical-memory runs:

- **Megascale 8-thread CPU speedup (`c3d-standard-60`, 8 threads, same-host paired vs v0.17.0):** 300k x 4,096 (`329.22M` nnz) drops **1346.63 s -> 754.75 s** (**1.78x** faster, host RSS **10.416 -> 10.199 GiB**); 8-channel 119k x 4,096 (`130.81M` nnz) drops **1864.61 s -> 1091.37 s** (**1.71x** faster); 100k x 4,096 drops **593.39 -> 421.49 s** (RSS **6.337 -> 5.556 GiB**); wide 4k x 20k drops **235.14 -> 151.54 s** (RSS **3917.6 -> 2421.9 MB**); 6-type 4k x 2k drops **138.73 -> 73.06 s** (**1.90x**, RSS **3237.4 -> 1647.7 MB**).
- **Exact zero-dependency CPU factorization:** Reuses bounded rate-mark replay (`_directmark.py`), exact ragged count tables & streaming peer likelihoods (`_ambient.py`), direct sorted `_CleanCSR` materialization, unique-depth-row gain banks (`_flow.py`), bounded CPU residual mark caches (`_spectral.py`), packed CPU k-NN & scratch-reused LLR scoring (`_doublet.py`), and zero-allocation centroid updates (`_alignment.py`).
- **GPU parity, lower atlas VRAM & full compatibility:** Every accuracy and null metric across all 15 doublet cohorts, 6 ambient tissues, 6 depth-thinning cohorts, Kang, MCV, and all 5 null classes matches v0.17.0 identically (`0.0000` delta), all 14/14 paired L40S physical `Host + NVML` cohorts are SHA-256 bit-identical (`HMEC-orig 22.401 -> 21.957 GiB`), large-atlas GPU VRAM drops on both `119k 8-ch` (**8.08 -> 7.49 GB**) and `Perez 111k` (**6.37 -> 5.79 GB**, wall **139.55 -> 135.08 s**), and **242 / 242 tests pass** across both PyTorch 2.16 and PyTorch 2.8 (`0` new dependencies).

### Paired v0.18.0 Megascale CPU, Physical Memory (`Host + NVML`), Speed, Accuracy & Null Benchmarks (Same-Run Paired vs v0.17.0)

Each CPU row ran sequentially in isolated OS subprocesses on the **same dedicated Google Cloud Spot `c3d-standard-60` VM (`8` threads)**; each GPU row ran sequentially in isolated OS subprocesses on the **same NVIDIA L40S GPU container** on the exact v0.18.0 source tree. Every benchmark row from v0.17.0 is preserved below alongside the new megascale CPU rows.

| Benchmark / Cohort | Meniscus v0.17.0 | Meniscus v0.18.0 |
|---|---:|---:|
| Same-host 8-thread CPU 300k x 4k (329.2M nnz) wall (s) / host RSS (GiB) | 1346.63 / 10.416 | **754.75 / 10.199** |
| Same-host 8-thread CPU 119k x 4k 8-channel (130.8M nnz) wall (s) / host RSS (GiB) | 1864.61 / **6.702** | **1091.37** / 6.725 |
| Same-host 8-thread CPU 100k x 4k (109.8M nnz) wall (s) / host RSS (GiB) | 593.39 / 6.337 | **421.49 / 5.556** |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 235.14 / 3917.6 | **151.54 / 2421.9** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 138.73 / 3237.4 | **73.06 / 1647.7** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 3.24 / 3.61 | **1.94 / 2.12** |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | **0.317 / 0.083** | 0.346 / 0.089 |
| 6-tissue mean physical Host+NVML / NVML VRAM de novo (GiB) | **12.599 / 6.813** | 12.631 / 6.846 |
| 6-tissue mean physical Host+NVML / NVML VRAM empty (GiB) | **12.777 / 6.883** | 12.918 / 7.025 |
| SC3 physical Host+NVML / NVML VRAM de novo (GiB) | 20.462 / 13.511 | **20.462 / 13.511** |
| 20k PBMC physical Host+NVML / NVML VRAM de novo (GiB) | **14.785 / 8.298** | 14.787 / 8.300 |
| HMEC-orig-MULTI physical Host+NVML / NVML VRAM (GiB) | 22.401 / 15.784 | **21.957 / 15.339** |
| Perez 111k physical Host+NVML / NVML VRAM (GiB) | **54.992 / 8.862** | 54.994 / 8.864 |
| 40x-PCR PBMC 5p 3x-thinning QuadAUROC z+z^2 (1x / 40x) | 0.4942 / 0.4885 | **0.4942 / 0.4885** |
| 8-channel 119k PBMC 274.4M nnz (L40S s / VRAM GB / doublets) | 238.25 / 8.08 / 7886 | **237.47 / 7.49 / 7886** |
| Over-called SC3 + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.9086 / 96.98% / 8 / 58.78 | **0.9086 / 96.98% / 8 / 58.72** |
| Over-called HTO + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.3922 / 27.05% / 3 / 28.47 | **0.3922 / 27.05% / 3 / 28.46** |
| Over-called PBMC-ch + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.5778 / 44.95% / 2 / **24.57** | **0.5778 / 44.95% / 2** / 24.96 |
| Over-called PBMC 5p + 40k distinct real empties (cell calls / empty FPs / K / L40S s) | 637 / 0 / 26 / **30.01** | **637 / 0 / 26** / 30.15 |
| Over-called Brain + 40k distinct real empties (K / empty FPs / L40S s) | 53 / 1 / **27.53** | **53 / 1** / 27.60 |
| Over-called Heart + 40k distinct real empties (K / cell calls / empty FPs / L40S s) | 66 / 362 / 1 / **31.97** | **66 / 362 / 1** / 32.33 |
| 2-batch PBMC 5p Batch 1 + 20k real empties (B1 cell calls / B1 empty FPs) | 302 / 0 | **302 / 0** |
| 40x-PCR PBMC 5p + 4k real empties (1x / 40x cell calls / empty FPs) | 125 / 134 / 0 | **125 / 134 / 0** |
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | **1.572 / 1.537 / 1.659** | 1.689 / 1.608 / 1.668 |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | **1.623** / 5.92 | 1.663 / **5.86** |
| 3x-thinning 6-cohort mean QuadAUROC z+z^2 (Refit / Inductive) | 0.5289 / 0.5402 | **0.5289 / 0.5402** |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.4999 / 0.5060 | **0.4999 / 0.5060** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5305 / 0.5238 | **0.5305 / 0.5238** |
| 3x-thinning 20k PBMC QuadAUROC z+z^2 (Refit / Inductive) | 0.5016 / 0.5342 | **0.5016 / 0.5342** |
| 3x-thinning PBMC 5p QuadAUROC z+z^2 (Refit / Inductive) | 0.5042 / 0.5272 | **0.5042 / 0.5272** |
| 3x-thinning Heart 10k QuadAUROC z+z^2 (Refit / Inductive) | 0.5807 / 0.5608 | **0.5807 / 0.5608** |
| 3x-thinning Kang IFN-beta QuadAUROC z+z^2 (Refit / Inductive) | 0.5034 / 0.4932 | **0.5034 / 0.4932** |
| 3x-thinning PBMC-ch QuadAUROC z+z^2 (Refit / Inductive) | 0.4939 / 0.5015 | **0.4939 / 0.5015** |
| 3x-thinning sc3 QuadAUROC z+z^2 (Refit / Inductive) | 0.5896 / 0.6245 | **0.5896 / 0.6245** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.4970 / 0.5093 | **0.4970 / 0.5093** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5069 / 0.4997 | **0.5069 / 0.4997** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5048 / 0.5106 | **0.5048 / 0.5106** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5003 / 0.4907 | **0.5003 / 0.4907** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8949 / 0.7788 | **0.8949 / 0.7788** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.4961 / 0.4952 | **0.4961 / 0.4952** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.4940 / 0.5307 / **42.63** | **0.4940 / 0.5307** / 42.66 |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.6169 | **0.6169** |
| Same-species 4-cohort mean (F1) | 0.4511 | **0.4511** |
| Barnyard 4-cohort mean (F1) | 0.7826 | **0.7826** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5692 / 0.8483 / 0.6481 / 0.0723 | **0.5692 / 0.8483 / 0.6481 / 0.0723** |
| All-15 open doublet panel total wall time (L40S s) | 289.81 | **288.89** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8762 / 52.55 / 9.73 | **0.8762 / 51.50 / 9.73** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.3556 / 0.3081 | **0.3556 / 0.3081** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8987 / 5.03 | **0.8987 / 5.03** |
| hm-6k (F1 / VRAM GB) | 0.8967 / 3.40 | **0.8967 / 3.40** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4825 / 4.97 | **0.4825 / 4.97** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3312 | **0.3312** |
| Xi-Li pbmc-ch (F1) | 0.6068 | **0.6068** |
| GSE152981 PBMC HTO doublets (F1) | 0.3839 | **0.3839** |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2704 / **42.34** / 7.96 | **0.2704** / 42.39 / **7.96** |
| Pure-singlet false doublets (hm-12k / sc3) | 0 / 13 | **0 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 3.53% | **3.53%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 32.45 / 43.58 | **31.54 / 43.47** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 27.68% / 23.28% / 2.97 | **27.68% / 23.28% / 2.96** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 14.47% / 0.00% / **3.47** | **14.47% / 0.00%** / 3.48 |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 23.52% / 21.66% / 3.28 | **23.52% / 21.66% / 3.28** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 31.06% / 31.35% / 39.73 / 6.87 | **31.06% / 31.35% / 39.70 / 6.87** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 76.37% / 76.62% / 2.83 | **76.37% / 76.62% / 2.83** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 88.39% / **57.37** / 9.91 / **8350.7** | **88.39%** / 58.49 / **9.91** / 8352.8 |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 139.55 / 6.37 / 47239.2 | **135.08 / 5.79 / 47238.1** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9979 / 0.6647 / 39.80 / 2.96 | **0.9979 / 0.6647 / 39.07 / 2.96** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07283 / 0.04775 | **0.07283 / 0.04775** |


## Prior Release Highlights (v0.17.0)

v0.17.0 combines bounded sparse GPU/CPU memory reductions (`_doublet.py`, `_ambient.py`, `_spectral.py`), exact integer-GCD PCR scale invariance for acquisition-flow depth calibration (`_flow.py`), droplet occupancy UX and reactive Merkle provenance (`model.py`), and comprehensive first-principles statistical robustness hardening across doublet detection, `transform()` OOD calibration, per-gene dispersion, PCR factor estimation, multi-type ambient removal, column-permutation-invariant null edges, and imbalanced batch alignment — with **zero new open statistical constants (22 unchanged)** and **166/166 tests passing on both PyTorch 2.16 and PyTorch 2.8**.

- **Bounded sparse GPU/CPU storage (`_doublet.py`, `_ambient.py`, `_spectral.py`):** Eliminates dense transient doublet and presence buffers via tiled sparse reductions and ordered segment totals, cutting **6-tissue mean combined Host `VmHWM` + physical NVML peak VRAM from 16.725 to 12.605 GiB (-4.120 GiB) de novo and 16.956 to 12.783 GiB (-4.173 GiB) with empties** (**SC3 33.581 to 20.469 GiB [-13.112 GiB]**, **20k PBMC 20.746 to 14.791 GiB [-5.955 GiB]**, **HMEC-orig 31.002 to 22.410 GiB [-8.592 GiB]**, **All-15 doublet wall 295.36 to 281.40 s [-13.96 s]**).
- **Exact integer-GCD PCR scale invariance for acquisition-flow depth calibration (`_flow.py`):** Normalizes the discrete single-molecule deletion step by exact integer count GCD (`g > 1`) during flow fitting, curing **40x-PCR 3x-thinning quadratic (`z + z^2`) depth AUROC on PBMC 5p from 0.6935 to 0.4885 (-20.50 pp, matching 1x 0.4942)** while leaving real UMI data (`g = 1`) untouched.
- **First-principles statistical robustness hardening (`_doublet.py`, `_spectral.py`, `_ambient.py`, `_alignment.py`, `model.py`):**
  - Preserves 1D interior doublet geometry when `K_star == 1` (with an observed-density valley check so 1D continua stay quiet) and adds smooth collision-compensated cross-state heterotypic sampling for severely imbalanced tissues (`96/2/2` and `98/1/1`), lifting **Open-8 mean F1 0.5988 to 0.6169 (+1.81 pp)**, **All-15 mean F1 0.5600 to 0.5692 (+0.92 pp)**, cutting **5-seed PBMC flip share 5.29% to 3.53%**, and eliminating pure-singlet false doublets on `hm-12k` (`1 -> 0`).
  - Upgrades `transform()` and `meniscus_ood_distance` with slabbed scale-invariant Hellinger nearest-cluster `E[N_det | phi] == N_det` per-cell amplification bisection (zero rare-subtype runaway, exact 1x–40x amplification invariance, exact `0.0` single-protocol in-sample drift and `save/load` parity) plus locally normalized 15-NN distance combined with full-transcriptome Poisson-debiased Hellinger excess.
  - Uses per-gene delta-method EB-shrunk dispersion inside spectral Pearson weighting (preventing bursty housekeeping genes from outranking DE markers), smooth IRLS inverse-mean linear-intercept Fano estimation with integer-GCD molecule quantum for deep-UMI `phi_s`, canonical `(p_glob, theta_g, wiener_data)` column-permutation-invariant parallel-analysis null edges (**cutting PBMC 5p column-shuffle removal drift 12.5x from 0.0187% to 0.0015% and doublet flips from 19 to 6**), strictly monotone zero-swap pure-soup evaluation and zero-ambient housekeeping conservation (**lifting Brain E18 empty-droplet ambient removal from 0.00% to 14.47%**), harmonic batch balancing with `K == 1` stereographic lift for imbalanced alignment, and clean `N < 2` empty-basis handling.
- **Droplet occupancy UX & reactive Merkle provenance (`model.py`):** Writes per-barcode occupancy probabilities to `adata.obs["meniscus_occupancy"]` (`"occupancy_weights"` in dict output, `"n_occupied_barcodes"` in `uns["meniscus"]`), emits one `UserWarning` when unsupervised occupancy flags `>= 5%` empty barcodes (zero warnings across all 12/12 clean tissue runs), and deterministically chains upstream `provenance_sha256` into HDF5-safe `uns["meniscus"]["upstream_provenance_sha256"]` and `uns["meniscus"]["meniscus_provenance_sha256"]` (`< 1 ms`).

### Paired v0.17.0 Physical Memory (`Host + NVML`), Speed, PCR-Invariant Flow, Real-Empty Robustness, Accuracy & Null Benchmarks (Same-Run Paired vs v0.16.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.17.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.16.0 table is preserved below alongside the new physical `Host VmHWM + NVML VRAM` and `40x`-PCR acquisition-flow rows.

| Benchmark / Cohort | Meniscus v0.16.0 | Meniscus v0.17.0 |
|---|---:|---:|
| 6-tissue mean physical Host+NVML / NVML VRAM de novo (GiB) | 16.725 / 11.084 | **12.605 / 6.820** |
| 6-tissue mean physical Host+NVML / NVML VRAM empty (GiB) | 16.956 / 11.197 | **12.783 / 6.890** |
| SC3 physical Host+NVML / NVML VRAM de novo (GiB) | 33.581 / 26.946 | **20.469 / 13.518** |
| 20k PBMC physical Host+NVML / NVML VRAM de novo (GiB) | 20.746 / 14.463 | **14.791 / 8.305** |
| HMEC-orig-MULTI physical Host+NVML / NVML VRAM (GiB) | 31.002 / 25.014 | **22.410 / 15.791** |
| Perez 111k physical Host+NVML / NVML VRAM (GiB) | 54.989 / 8.858 | **54.999 / 8.869** |
| 40x-PCR PBMC 5p 3x-thinning QuadAUROC z+z^2 (1x / 40x) | 0.4974 / 0.6935 | **0.4942 / 0.4885** |
| 3x-thinning 6-cohort mean QuadAUROC z+z^2 (Refit / Inductive) | 0.5304 / 0.5303 | **0.5289 / 0.5402** |
| 3x-thinning 20k PBMC QuadAUROC z+z^2 (Refit / Inductive) | 0.4991 / 0.5180 | **0.5016 / 0.5342** |
| 3x-thinning PBMC 5p QuadAUROC z+z^2 (Refit / Inductive) | 0.5017 / 0.5327 | **0.5042 / 0.5272** |
| 3x-thinning Heart 10k QuadAUROC z+z^2 (Refit / Inductive) | 0.5887 / 0.5385 | **0.5807 / 0.5608** |
| 3x-thinning Kang IFN-beta QuadAUROC z+z^2 (Refit / Inductive) | 0.5065 / 0.4985 | **0.5034 / 0.4932** |
| 3x-thinning PBMC-ch QuadAUROC z+z^2 (Refit / Inductive) | 0.4957 / 0.5012 | **0.4939 / 0.5015** |
| 3x-thinning sc3 QuadAUROC z+z^2 (Refit / Inductive) | 0.5907 / 0.5931 | **0.5896 / 0.6245** |
| 8-channel 119k PBMC 274.4M nnz (L40S s / VRAM GB / doublets) | 234.46 / 8.06 / 7926 | **245.38 / 8.08 / 7886** |
| Over-called SC3 + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.9249 / 96.58% / 8 / 63.61 | **0.9086 / 96.98% / 8 / 60.68** |
| Over-called HTO + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.4302 / 30.72% / 3 / 25.59 | **0.3922 / 27.05% / 3 / 29.19** |
| Over-called PBMC-ch + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.6014 / 48.06% / 2 / 22.38 | **0.5778 / 44.95% / 2 / 25.48** |
| Over-called PBMC 5p + 40k distinct real empties (cell calls / empty FPs / K / L40S s) | 641 / 0 / 27 / 30.00 | **637 / 0 / 26 / 31.12** |
| Over-called Brain + 40k distinct real empties (K / empty FPs / L40S s) | 51 / 3 / 28.54 | **53 / 1 / 28.71** |
| Over-called Heart + 40k distinct real empties (K / cell calls / empty FPs / L40S s) | 63 / 343 / 0 / 33.37 | **66 / 362 / 1 / 33.85** |
| 2-batch PBMC 5p Batch 1 + 20k real empties (B1 cell calls / B1 empty FPs) | 307 / 0 | **302 / 0** |
| 40x-PCR PBMC 5p + 4k real empties (1x / 40x cell calls / empty FPs) | 123 / 124 / 0 | **125 / 134 / 0** |
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | 1.143 / 1.098 / 1.162 | 1.747 / 1.697 / 1.755 |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | 1.184 / 4.58 | 1.837 / 6.20 |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | 0.560 / 0.330 | 0.770 / 0.500 |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.4985 / 0.5080 | **0.4998 / 0.5061** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5289 / 0.5226 | **0.5305 / 0.5238** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.4966 / 0.5091 | **0.4970 / 0.5093** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.4982 / 0.5055 | **0.5069 / 0.4998** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5057 / 0.5113 | **0.5047 / 0.5106** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5013 / 0.4943 | **0.5003 / 0.4907** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8967 / 0.7832 | **0.8949 / 0.7788** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.4963 / 0.4948 | **0.4961 / 0.4952** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.4928 / 0.5329 / 42.89 | **0.4939 / 0.5309 / 38.91** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 3.69 / 3.72 | **3.28 / 3.26** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 143.96 / 3250.4 | 154.80 / 3259.0 |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 241.04 / 3344.4 | **228.70 / 3342.1** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.6169** |
| Same-species 4-cohort mean (F1) | 0.4668 | 0.4511 |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7826** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5600 / 0.8493 / 0.6486 / 0.0726 | **0.5692 / 0.8483 / 0.6481 / 0.0723** |
| All-15 open doublet panel total wall time (L40S s) | 295.36 | **281.40** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8901 / 55.81 / 13.07 | **0.8762 / 51.06 / 9.73** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.3556 / 0.3081** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8898 / 5.96 | **0.8987 / 5.03** |
| hm-6k (F1 / VRAM GB) | 0.8973 / 5.41 | **0.8967 / 3.40** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4774 / 5.07 | **0.4825 / 4.97** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | 0.3312 |
| Xi-Li pbmc-ch (F1) | 0.6195 | 0.6068 |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | 0.3839 |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2883 / 47.46 / 10.69 | **0.2704 / 41.82 / 7.96** |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **0 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **3.53%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 33.44 / 47.84 | **31.66 / 43.80** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 28.00% / 24.24% / 3.64 | **27.68% / 23.28% / 2.97** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 0.00% / 23.09% / 3.92 | **14.47% / 0.00% / 3.47** |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 22.82% / 24.29% / 4.22 | **23.52% / 21.66% / 3.28** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 32.79% / 32.68% / 43.69 / 6.27 | **31.06% / 31.35% / 41.15 / 6.87** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 81.81% / 81.04% / 2.94 | **76.37% / 76.62% / 2.83** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / 59.98 / 12.69 / 8033.8 | **88.39% / 55.08 / 9.91 / 8352.2** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 112.27 / 6.37 / 47238.7 | **111.47 / 6.37 / 47238.7** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9977 / 0.6837 / 32.15 / 2.68 | **0.9979 / 0.6647 / 34.75 / 2.96** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07282 / 0.04772 | **0.07283 / 0.04775** |

## Prior Release Highlights (v0.16.0)

v0.16.0 introduces closed-form acquisition-flow nonlinear (`z + z^2`) depth-invariance calibration (`_flow.py`), refines unsupervised per-sample droplet occupancy convergence and occupied-foreground parameter estimation (`_occupancy.py`, `model.py`), and speeds up large multi-sample GPU atlases (`>180M` nnz) by **2.12x** (`_matrix.py`) with zero new open statistical constants (22 unchanged).

- **Closed-form acquisition-flow nonlinear depth invariance (`_flow.py`, `model.py`):** Solves the exact global Lyapunov acquisition-flow equation (`G P + P G = Q`) streamed in bounded 4M-nnz row slabs over `RowBlockMatrix`, cutting 6-cohort 3x-thinning **quadratic (`z + z^2`) depth AUROC from `0.6309 -> 0.5304` (-10.05 pp) on refit and `0.6521 -> 0.5303` (-12.18 pp) on unseen inductive `transform()`** (with linear AUROC `0.4985 / 0.5080`, **`0.0` exact in-sample fit/query drift across all 6 cohorts**, `sc3` quadratic AUROC `0.8394 / 0.8870 -> 0.5907 / 0.5931`, **Kang multi-batch `bio_asw 0.6786 -> 0.6837` (+0.51 pp)**, `< 10 KB` checkpoint footprint, and exact `0.0` backward-compatible loading of `v0.15.0` checkpoints).
- **Refined occupancy convergence & occupied-foreground parameter estimation (`_occupancy.py`, `model.py`):** Tightens asymmetric-Laplace EM convergence and estimates sample PCR factors and gene dispersions strictly on the occupied foreground when excess empty droplets are present, improving every over-called `+40k` real-empty cohort in both accuracy/consistency and wall time (**SC3 + 40k F1 `0.9286 -> 0.9328`**, **HTO + 40k F1 `0.4273 -> 0.4302`**, **PBMC-ch + 40k F1 `0.5981 -> 0.6014`**, **Heart + 40k `72 -> 358` calls with `0` empty FPs and `K = 63`**, **Brain + 40k `869 -> 751` calls with `1` empty FP and `K = 51`**, **PBMC 5p + 40k `639` calls with `0` empty FPs and `35.29 -> 30.13s`**), plus `G = 1` spectral and `K_star = 0` occupied-`U` edge guards.
- **2.12x faster large multi-sample GPU atlases (`_matrix.py`):** Lets multi-sample sparse matrices stay resident on GPU when packed CSR fits within `1/4` of free VRAM (while keeping `free_mem - scratch` protection for small GPUs), cutting an 8-channel 119,185-cell (`274.4M`-nnz) PBMC atlas from **456.22s -> 215.11s (2.12x)** with bit-identical doublet calls (`7,599 == 7,599`, `K = 70 == 70`).

### Paired v0.16.0 Nonlinear Depth Invariance, Real-Empty Robustness, Large-Atlas Speed, Accuracy & Null Benchmarks (Same-Run Paired vs v0.15.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.16.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.15.0 table is preserved below alongside the new quadratic (`z + z^2`) depth-invariance and 8-channel 119k GPU rows.

| Benchmark / Cohort | Meniscus v0.15.0 | Meniscus v0.16.0 |
|---|---:|---:|
| 3x-thinning 6-cohort mean QuadAUROC z+z^2 (Refit / Inductive) | 0.6309 / 0.6521 | **0.5304 / 0.5303** |
| 3x-thinning 20k PBMC QuadAUROC z+z^2 (Refit / Inductive) | 0.5886 / 0.6354 | **0.4991 / 0.5180** |
| 3x-thinning PBMC 5p QuadAUROC z+z^2 (Refit / Inductive) | 0.5913 / 0.6382 | **0.5017 / 0.5327** |
| 3x-thinning Heart 10k QuadAUROC z+z^2 (Refit / Inductive) | 0.6376 / 0.5940 | **0.5887 / 0.5385** |
| 3x-thinning Kang IFN-beta QuadAUROC z+z^2 (Refit / Inductive) | 0.5634 / 0.5805 | **0.5065 / 0.4985** |
| 3x-thinning PBMC-ch QuadAUROC z+z^2 (Refit / Inductive) | 0.5648 / 0.5775 | **0.4957 / 0.5012** |
| 3x-thinning sc3 QuadAUROC z+z^2 (Refit / Inductive) | 0.8394 / 0.8870 | **0.5907 / 0.5931** |
| 8-channel 119k PBMC 274.4M nnz (L40S s / VRAM GB / doublets) | 456.22 / **6.21** / 7599 | **215.11** / 7.94 / **7599** |
| Over-called SC3 + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.9286 / **96.78%** / 8 / 64.51 | **0.9328** / 96.38% / **8 / 63.42** |
| Over-called HTO + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.4273 / 30.41% / 3 / 27.87 | **0.4302 / 30.72% / 3 / 25.50** |
| Over-called PBMC-ch + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.5981 / 47.66% / 2 / 24.80 | **0.6014 / 48.06% / 2 / 22.28** |
| Over-called PBMC 5p + 40k distinct real empties (cell calls / empty FPs / K / L40S s) | **640** / 0 / 27 / 35.29 | 639 / **0 / 27 / 30.13** |
| Over-called Brain + 40k distinct real empties (K / empty FPs / L40S s) | **52** / 1 / 32.72 | 51 / **1 / 28.43** |
| Over-called Heart + 40k distinct real empties (K / cell calls / empty FPs / L40S s) | **64** / 72 / 0 / 36.63 | 63 / **358 / 0 / 33.46** |
| 2-batch PBMC 5p Batch 1 + 20k real empties (B1 cell calls / B1 empty FPs) | 296 / 0 | **296 / 0** |
| 40x-PCR PBMC 5p + 4k real empties (1x / 40x cell calls / empty FPs) | 123 / **127** / 0 | **123** / 124 / **0** |
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | 1.495 / 1.459 / 1.621 | **1.186 / 1.207 / 1.231** |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | 1.613 / 6.05 | **1.288 / 4.34** |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | 0.70 / 0.470 | **0.54 / 0.329** |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.5328 / 0.5491 | **0.4985 / 0.5080** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5443 / 0.5471 | **0.5289 / 0.5226** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.5167 / 0.5421 | **0.4966 / 0.5091** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5151 / 0.5157 | **0.4982 / 0.5055** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5098 / 0.5182 | **0.5057 / 0.5113** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5157 / 0.5099 | **0.5013 / 0.4943** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8965 / **0.7838** | **0.8967** / 0.7832 |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.5024 / 0.5023 | **0.4963 / 0.4948** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.6371 / 0.7066 / 43.62 | **0.4928 / 0.5329 / 40.30** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 3.33 / 3.39 | **3.26 / 3.27** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 140.24 / **3273.7** | **139.09** / 3284.5 |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 236.78 / 3361.4 | **233.55 / 3340.4** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4668 | **0.4668** |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5600 / 0.8493 / 0.6486 / 0.0726 | **0.5600 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | **306.14** | 309.43 |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8901 / **57.04** / 13.07 | **0.8901** / 57.78 / **13.07** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8898 / 5.96 | **0.8898 / 5.96** |
| hm-6k (F1 / VRAM GB) | 0.8973 / 5.41 | **0.8973 / 5.41** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4774 / 5.07 | **0.4774 / 5.07** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | **0.3443** |
| Xi-Li pbmc-ch (F1) | 0.6195 | **0.6195** |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2883 / **47.44** / 10.69 | **0.2883** / 48.44 / **10.69** |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **1 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **5.29%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 32.96 / **47.01** | **32.60** / 47.68 |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 28.00% / 24.24% / 3.64 | **28.00% / 24.24% / 3.64** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 0.00% / 23.09% / **3.91** | **0.00% / 23.09%** / 3.92 |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 22.82% / 24.29% / 4.22 | **22.82% / 24.29% / 4.22** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 32.79% / 32.68% / **41.12** / 6.27 | **32.79% / 32.68%** / 41.28 / **6.27** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 81.81% / 81.04% / 2.94 | **81.81% / 81.04% / 2.94** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / **59.10** / 12.70 / 8033.5 | **90.85%** / 59.65 / **12.69 / 8033.5** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 110.83 / **6.35** / 47238.1 | **110.38** / 6.37 / **47237.6** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9977 / 0.6786 / **32.33 / 2.67** | **0.9977 / 0.6837** / 32.39 / 2.68 |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | **0.07280 / 0.04770** | 0.07282 / 0.04772 |

## Prior Release Highlights (v0.15.0)

v0.15.0 introduces unsupervised per-sample droplet occupancy estimation (`_occupancy.py`, `_doublet.py`, `model.py`) — solving over-called empty-barcode doublet collapse across every tested tissue and cross-assay cohort with zero UMI cutoffs, zero new open statistical constants (22 unchanged), zero VRAM increase, and 100% bit-exact preservation of all clean open benchmarks and 5-class nulls.

- **Zero-cutoff per-sample droplet occupancy (`_occupancy.py`):** Combines an exact symmetric next-molecule predictability vote with a two-component asymmetric Laplace quantized log-depth mixture and Jeffreys scale penalty, streamed directly over `RowBlockMatrix` with exact integer-GCD PCR count-scale invariance. Clean libraries (including all 15 open doublet cohorts, Kang multi-batch, and genuinely 5x/10x-thinned intact cells) stay on the bit-identical unweighted path (`ev <= 0`, `w_min = 1.0000`, `0.00%` genuine shallow cells rejected).
- **Occupied-foreground spectral rebuild & continuous-measure doublet detection (`model.py`, `_doublet.py`):** When excess low-complexity empty barcodes are statistically supported (`ev > 0`), Pass-1/Pass-2 spectral references are fitted on the occupied foreground and continuous occupancy weights `w_i` propagate through doublet scoring. Adding 40,000 distinct real empty barcodes previously collapsed v0.14.0 to `0.00%` recall across all 6 tested cohorts; v0.15.0 recovers **SC3 + 40k F1 0.9286 (96.78% recall, 481/497 TP, 63.29s vs 72.38s)**, **GSE152981 HTO + 40k F1 0.4273 (30.41% recall, 3 empty FPs, 27.23s vs 44.64s)**, **PBMC-ch + 40k F1 0.5981 (47.66% recall, 2 empty FPs, 24.07s vs 45.45s)**, **PBMC 5p + 40k 640 calls vs 650 clean (K=27 exact, 0 empty FPs)**, **Brain + 40k K=52 exact (1 empty FP)**, **Heart + 40k K=64 (72 calls, 0 empty FPs)**, **2-batch PBMC 5p (Batch 1 + 20k empties: 296 cell calls, 0 empty FPs, Batch 0 untouched)**, and **40x-PCR scaled empties (123 vs 127 calls, 0 empty FPs)**.

### Paired v0.15.0 Real-Empty Doublet Robustness, Speed, VRAM, Accuracy & Null Benchmarks (Same-Run Paired vs v0.14.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.15.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.14.0 table is preserved below alongside the flagship `+40k` distinct real-empty robustness panel.

| Benchmark / Cohort | Meniscus v0.14.0 | Meniscus v0.15.0 |
|---|---:|---:|
| Over-called SC3 + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.0000 / 0.00% / **0** / 72.38 | **0.9286 / 96.78%** / 8 / **63.29** |
| Over-called HTO + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.0000 / 0.00% / **0** / 44.64 | **0.4273 / 30.41%** / 3 / **27.23** |
| Over-called PBMC-ch + 40k distinct real empties (F1 / recall % / empty FPs / L40S s) | 0.0000 / 0.00% / **0** / 45.45 | **0.5981 / 47.66%** / 2 / **24.07** |
| Over-called PBMC 5p + 40k distinct real empties (cell calls / empty FPs / K / L40S s) | 0 / 0 / 13 / 48.25 | **640 / 0 / 27 / 34.41** |
| Over-called Brain + 40k distinct real empties (K / empty FPs / L40S s) | 17 / **0** / 50.09 | **52** / 1 / **31.36** |
| Over-called Heart + 40k distinct real empties (K / cell calls / empty FPs / L40S s) | 16 / 0 / 0 / 49.19 | **64 / 72 / 0 / 35.09** |
| 2-batch PBMC 5p Batch 1 + 20k real empties (B1 cell calls / B1 empty FPs) | 0 / 0 | **296 / 0** |
| 40x-PCR PBMC 5p + 4k real empties (1x / 40x cell calls / empty FPs) | 0 / 0 / 0 | **123 / 127 / 0** |
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | 1.467 / 1.420 / 1.494 | **1.387 / 1.345 / 1.387** |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | 1.554 / 5.70 | **1.492 / 5.58** |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | **0.58** / 0.450 | 0.67 / **0.428** |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.5328 / 0.5491 | **0.5328 / 0.5491** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5443 / 0.5471 | **0.5443 / 0.5471** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.5167 / 0.5421 | **0.5167 / 0.5421** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5151 / 0.5157 | **0.5151 / 0.5157** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5098 / 0.5182 | **0.5098 / 0.5182** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5157 / 0.5099 | **0.5157 / 0.5099** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8965 / 0.7838 | **0.8965 / 0.7838** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.5024 / 0.5023 | **0.5024 / 0.5023** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.6371 / 0.7066 / **41.30** | **0.6371 / 0.7066** / 42.42 |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 4.69 / **4.75** | **4.21** / 4.78 |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | **144.57 / 3249.9** | 164.81 / 3284.9 |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | **261.11** / 3348.8 | 287.77 / **3341.8** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4668 | **0.4668** |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5600 / 0.8493 / 0.6486 / 0.0726 | **0.5600 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | **271.51** | 303.22 |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8901 / **50.23** / 13.07 | **0.8901** / 56.31 / **13.07** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8898 / 5.96 | **0.8898 / 5.96** |
| hm-6k (F1 / VRAM GB) | 0.8973 / 5.41 | **0.8973 / 5.41** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4774 / 5.07 | **0.4774 / 5.07** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | **0.3443** |
| Xi-Li pbmc-ch (F1) | 0.6195 | **0.6195** |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2883 / **41.14** / 10.69 | **0.2883** / 47.50 / **10.69** |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **1 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **5.29%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | **31.87 / 45.62** | 32.26 / 47.18 |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 28.00% / 24.24% / 3.64 | **28.00% / 24.24% / 3.64** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 0.00% / 23.09% / 3.91 | **0.00% / 23.09% / 3.91** |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 22.82% / 24.29% / 4.22 | **22.82% / 24.29% / 4.22** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 32.79% / 32.68% / **40.60** / 6.27 | **32.79% / 32.68%** / 43.13 / **6.27** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 81.81% / 81.04% / 2.94 | **81.81% / 81.04% / 2.94** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / **56.95** / 12.70 / 8033.9 | **90.85%** / 58.44 / **12.70 / 8032.7** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | **114.53** / 6.35 / 47239.6 | 116.27 / **6.35 / 47237.8** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9977 / 0.6786 / **31.66** / 2.67 | **0.9977 / 0.6786** / 32.07 / **2.67** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07280 / 0.04770 | **0.07280 / 0.04770** |

## Prior Release Highlights (v0.14.0)

v0.14.0 introduces ordered-run sparse operator accumulation and a lazy shared-response compressed out-of-range exposure basis across `_directmark.py`, `_spectral.py`, `_doublet.py`, `_ambient.py`, and `model.py` — cutting peak GPU VRAM across every cohort, accelerating full fits and out-of-range `transform()` queries by 25x–31x on GPU and 146x–220x on matched 8-thread CPU, and preserving zero native CUDA extensions, zero user-facing tuning knobs, and zero new open statistical constants (22 open constants, unchanged from v0.10.0–v0.13.0).

- **Ordered-run sparse operator accumulation & lower peak VRAM (`_directmark.py`, `_spectral.py`, `_doublet.py`, `_ambient.py`):** Reuses bounded row-compressed count operators and accumulates sparse gene moments and synthetic counts in fixed ordered runs, cutting 20k PBMC peak VRAM by 31% (9.11 to 6.27 GB, wall 46.40 to 42.19s), Perez 111k PBMC peak VRAM by 25% (8.47 to 6.35 GB, wall 115.86 to 109.21s), HMEC-orig-MULTI wall from 53.50s to 45.94s (VRAM 12.42 to 10.69 GB), SC3 empty from 71.82s to 61.02s and de novo from 70.76s to 58.91s (VRAM 13.03 to 12.70 GB), sc3 doublets from 66.67s to 55.32s (PyTorch 2.8 CUDA 57.48s to 46.23s, 0 warnings), and total all-15 open doublet wall time from 324.89s to 298.38s while keeping bit-exact accuracy and 5-class null calibration.
- **Lazy shared-response compressed out-of-range exposure basis (`_directmark.py`, `model.py` — 31x faster GPU / 220x faster CPU OOR `transform()`):** Factors the shared Frullani exposure response onto a compact Chebyshev-Lobatto polynomial basis compiled lazily on the first out-of-range `transform()` call (0.0s overhead on `fit()`, `load()`, and in-range `transform()`; zero new checkpoint fields). On SC3 (L40S), 100x out-of-range `transform()` drops from 42.755s to 1.414s cold (30.2x) and 42.667s to 1.383s cached (30.9x), 0.01x drops from 34.902s to 1.390s (25.1x), singleton latency drops from 10.28ms to 5.12ms, and in-range `transform()` drops from 4.932s to 1.562s (3.16x) with exact 0.0 singleton and `save()`/`load()` parity. On matched 8-thread CPU (`wide 4k x 20k`), `fit()` accelerates from 254.30s to 242.97s (host RSS 3365.6 to 3342.1 MB) while 100x out-of-range `transform()` drops from 100.89s to 0.69s cold (146x) and 101.065s to 0.460s cached (220x).

### Paired v0.14.0 Speed, VRAM, Out-of-Range Transform, Accuracy & Null Benchmarks (Same-Run Paired vs v0.13.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.14.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.13.0 table is preserved below alongside the new v0.14.0 out-of-range `transform()` speed benchmarks.

| Benchmark / Cohort | Meniscus v0.13.0 | Meniscus v0.14.0 |
|---|---:|---:|
| SC3 100x OOR transform cold / cached / 0.01x OOR (L40S s) | 42.755 / 42.667 / 34.902 | **1.414 / 1.383 / 1.390** |
| SC3 in-range transform (L40S s) / 100x singleton (ms) | 4.932 / 10.28 | **1.562 / 5.12** |
| Matched 8-thread CPU wide 4k x 20k 100x OOR cold / cached (s) | 100.89 / 101.065 | **0.69 / 0.460** |
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.5328 / 0.5491 | **0.5328 / 0.5491** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5443 / 0.5471 | **0.5443 / 0.5471** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | **0.5166** / 0.5421 | 0.5167 / **0.5421** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5151 / 0.5157 | **0.5151 / 0.5157** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5098 / 0.5182 | **0.5098 / 0.5182** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5157 / 0.5099 | **0.5157 / 0.5099** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8965 / 0.7838 | **0.8965 / 0.7838** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.5024 / 0.5023 | **0.5024 / 0.5023** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.6371 / 0.7067 / 50.67 | **0.6371 / 0.7066 / 41.89** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 4.82 / 4.83 | **4.75 / 4.82** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 145.47 / **3265.2** | **142.36** / 3284.0 |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 254.30 / 3365.6 | **242.97 / 3342.1** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4668 | **0.4668** |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5600 / 0.8493 / 0.6486 / 0.0726 | **0.5600 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | 324.89 | **298.38** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s / VRAM GB) | 0.8901 / 66.67 / 13.43 | **0.8901 / 55.32 / 13.07** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1 / VRAM GB) | 0.8898 / 6.79 | **0.8898 / 5.96** |
| hm-6k (F1 / VRAM GB) | 0.8973 / 5.59 | **0.8973 / 5.41** |
| Xi-Li mkidney-ch (F1 / VRAM GB) | 0.4774 / 6.81 | **0.4774 / 5.07** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | **0.3443** |
| Xi-Li pbmc-ch (F1) | 0.6195 | **0.6195** |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s / VRAM GB) | 0.2883 / 53.50 / 12.42 | **0.2883 / 45.94 / 10.69** |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **1 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **5.29%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 34.51 / 57.48 | **31.70 / 46.23** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored % / VRAM GB) | 28.00% / 24.24% / 4.31 | **28.00% / 24.24% / 3.64** |
| Brain E18 ambient (empty / de novo unfloored % / VRAM GB) | 0.00% / 23.09% / 4.07 | **0.00% / 23.09% / 3.91** |
| Heart 10k ambient (empty / de novo unfloored % / VRAM GB) | 22.82% / 24.29% / 4.35 | **22.82% / 24.29% / 4.22** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 32.79% / 32.68% / 46.40 / 9.11 | **32.79% / 32.68% / 42.19 / 6.27** |
| hgmm 1k v3 barnyard ambient (empty / de novo % / VRAM GB) | 81.81% / 81.04% / 3.27 | **81.81% / 81.04% / 2.94** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / 71.82 / 13.03 / **8029.5** | **90.85% / 61.02 / 12.70** / 8031.5 |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 115.86 / 8.47 / 47239.0 | **109.21 / 6.35 / 47237.7** |
| Kang IFN-beta latent (batch / bio ASW / L40S s / VRAM GB) | 0.9977 / 0.6786 / 35.16 / 3.58 | **0.9977 / 0.6786 / 34.20 / 2.67** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07280 / 0.04770 | **0.07280 / 0.04770** |

## Prior Release Highlights (v0.13.0)

v0.13.0 delivers reproducible CUDA sparse matrix products, complete GPU speed recovery for Frullani rate SVD, faster whole-fit CPU scoring, and singular-Hessian ambient hardening across `_spectral.py`, `_directmark.py`, `_doublet.py`, `_matrix.py`, `_ambient.py`, and `model.py` while keeping zero native CUDA extensions, zero user-facing tuning knobs, and zero new open statistical constants (22 open constants, unchanged from v0.10.0–v0.12.0).

- **Complete GPU speed recovery for Frullani rate SVD (`_directmark.py` — 2.53x faster HMEC-orig, 1.64x faster SC3, 1.40x faster all-15 panel):** Replaces the atomic scatter contraction `cross.index_add_` with sparse-transpose `_csr_mm`, trims negligible trailing Chebyshev modes (`< 1e-9` of peak), and extends bounded-VRAM marked-value caching to multi-block matrices up to 120M nonzeros, cutting HMEC-orig-MULTI from 135.62s to 53.50s (2.53x), SC3 empty from 113.50s to 69.74s (1.63x) and de novo from 112.90s to 68.76s (1.64x), sc3 doublets from 109.74s to 66.63s (1.65x), sc3 3x-thinning refit from 83.18s to 47.16s (1.76x), 20k PBMC empty from 58.36s to 44.81s, Perez 111k PBMC from 123.07s to 111.27s, and total all-15 open doublet wall time from 454.46s to 323.89s while preserving v0.12.0's full 3x-thinning depth invariance (6-cohort mean LinAUROC 0.5328 refit / 0.5491 inductive) and accuracy.
- **Reproducible CUDA sparse matrix products (`_spectral.py`, `_doublet.py`, `_directmark.py`):** Evaluates CUDA CSR-dense products via fixed-row-order weighted sums (`torch.nn.functional.embedding_bag` in `_csr_mm`, with exact CPU matmul fallback), eliminating repeated-run CUDA reduction-order drift across spectral, doublet, and rate-SVD projections (`mkidney-ch` 2x repeat: 0 flips, `max_dp = 0.0`, 0 warnings on PyTorch 2.8 and 2.16).
- **Faster matched-thread whole-fit CPU engine (`_doublet.py`, `_matrix.py`, `_spectral.py`):** Compressed parent-row merging, shared IVF density index across observed and synthetic queries, and counting-scatter CPU CSR transpose cut matched 8-thread CPU runtime on top of v0.12.0 from 158.46s to 138.52s (1.14x) on 6-type 4k x 2k and from 261.74s to 234.06s (1.12x) on wide 4k x 20k while lowering host RSS (3357.4 to 3340.9 MB) with exact parity.
- **Singular-Hessian ambient hardening (`_ambient.py`):** Replaces bare `torch.linalg.solve` in the EM pace update with float64 `torch.linalg.solve_ex` plus a damped Levenberg-Marquardt ridge fallback, preventing `LinAlgError` crashes on degenerate ultra-low-gene sparse libraries with zero numerical change on well-conditioned datasets.

### Paired v0.13.0 Speed, CUDA Repeatability, Depth-Invariance, Accuracy & Memory Benchmarks (Same-Run Paired vs v0.12.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.13.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.12.0 table is preserved below alongside the new v0.13.0 speed and repeatability metrics.

| Benchmark / Cohort | Meniscus v0.12.0 | Meniscus v0.13.0 |
|---|---:|---:|
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.5328 / 0.5491 | **0.5328 / 0.5491** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.5443 / 0.5471 | **0.5443 / 0.5471** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.5167 / 0.5421 | **0.5166 / 0.5421** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.5151 / 0.5157 | **0.5151 / 0.5157** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.5098 / 0.5182 | **0.5098 / 0.5182** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.5157 / 0.5099 | **0.5157 / 0.5099** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8965 / 0.7838 | **0.8965 / 0.7838** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.5024 / 0.5023 | **0.5024 / 0.5023** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive / Refit L40S s) | 0.6371 / **0.7065** / 83.18 | **0.6371** / 0.7067 / **47.16** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 4.72 / 4.75 | **4.70 / 4.73** |
| Matched 8-thread CPU 6-type 4k x 2k wall (s) / host RSS (MB) | 158.46 / 3260.3 | **138.52 / 3251.8** |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 261.74 / 3357.4 | **234.06 / 3340.9** |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4667 | **0.4668** |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5599 / 0.8493 / 0.6486 / 0.0726 | **0.5600 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | 454.46 | **323.89** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s) | 0.8901 / 109.74 | **0.8901 / 66.63** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1) | 0.8898 | **0.8898** |
| hm-6k (F1) | 0.8973 | **0.8973** |
| Xi-Li mkidney-ch (F1) | 0.4771 | **0.4774** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | **0.3443** |
| Xi-Li pbmc-ch (F1) | 0.6195 | **0.6195** |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s) | 0.2883 / 135.62 | **0.2883 / 53.50** |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **1 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **5.29%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 34.50 / 69.55 | **34.06 / 57.50** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored %) | 28.00% / 24.24% | **28.00% / 24.24%** |
| Brain E18 ambient (empty / de novo unfloored %) | 0.00% / 23.09% | **0.00% / 23.09%** |
| Heart 10k ambient (empty / de novo unfloored %) | 22.82% / 24.29% | **22.82% / 24.29%** |
| 20k PBMC ambient (empty / de novo unfloored % / L40S s / VRAM GB) | 32.79% / 32.68% / 58.36 / **7.28** | **32.79% / 32.68% / 44.81** / 9.11 |
| hgmm 1k v3 barnyard ambient (empty / de novo %) | 81.81% / 81.04% | **81.81% / 81.04%** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / 113.50 / **12.69** / 8056.3 | **90.85% / 69.74** / 13.03 / **8031.9** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | 123.07 / **7.27** / 47238.9 | **111.27** / 8.47 / **47236.8** |
| Kang IFN-beta latent (batch / bio ASW / L40S s) | 0.9977 / 0.6786 / **32.14** | **0.9977 / 0.6786** / 32.77 |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07280 / 0.04770 | **0.07280 / 0.04770** |

## Prior Release Highlights (v0.12.0)

v0.12.0 upgrades depth-normalized rate geometry, matched-thread CPU spectral speed, and atomic per-library QC telemetry across `_directmark.py`, `_spectral.py`, and `model.py` while keeping `_ambient.py`, `_doublet.py`, `_matrix.py`, and `_denoising.py` bit-exact with v0.11.0 (100% pure-Python `py3-none-any`, zero native CUDA extensions, zero user-facing tuning knobs, and zero new open statistical constants: 22 open constants, unchanged from v0.11.0).

- **Pure-PyTorch Frullani depth-invariant rate SVD (`_directmark.py` — 3x-thinning AUROC 0.7184 to 0.5328 refit, 0.7515 to 0.5491 inductive):** Replaces the naive `log1p(x / L * L_ref)` rate embedding in `depth_norm_rate_svd` with a pure-PyTorch Frullani-calibrated log-rate operator and Chebyshev exposure schedule, collapsing 3x-thinning linear-probe depth separability across 6 real cohorts from 0.7184 to 0.5328 on refit and from 0.7515 to 0.5491 on unseen inductive `transform()` (20k PBMC 0.8659 to 0.5167 refit / 0.8823 to 0.5421 inductive; PBMC 5p 0.7970 to 0.5151 / 0.8180 to 0.5157; Heart 10k 0.6988 to 0.5098 / 0.7156 to 0.5182; Kang IFN-beta 0.6060 to 0.5157 / 0.6982 to 0.5099 with higher cell-type purity 0.8961 to 0.8965 and balanced purity 0.7829 to 0.7838) while improving Kang `bio_asw` (0.6778 to 0.6786) and `batch_asw` (0.9976 to 0.9977), improving MCV denoising on both Heart 10k and PBMC 5p, and maintaining exact row-independent `save()`/`load()` parity (`max_dZ = 0.0`) and backward-compatible v0.11.0 checkpoint loading.
- **CPU exact-Gram sparse-transpose fast path (`_spectral.py`):** Uses deterministic float64 `np.bincount` and zero-copy sparse-transpose `D^T @ U_L` on CPU in `_asinh_pearson_stats_streamed`, cutting matched 8-thread CPU dense Poisson(20) runtime from 7.49s to 5.59s (1.34x faster) and Poisson(3) runtime from 6.58s to 5.22s (1.26x faster) while keeping wide 4k x 20k CPU runtime faster (291.04s to 288.01s) and preserving exact float32/float64 dense Gram parity (0 spurious components across all 14 dense i.i.d. nulls).
- **Atomic per-library QC summary telemetry (`model.py`):** Emits `n_raw_barcodes`, `n_called_singlets`, `n_doublets_removed`, and `ambient_umi_frac` atomically in `adata.uns["meniscus"]` and dictionary returns (`n_raw_barcodes == n_called_singlets + n_doublets_removed`).

### Paired v0.12.0 Depth-Invariance, CPU Speed, Accuracy & Memory Benchmarks (Same-Run Paired vs v0.11.0)

Each GPU row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.12.0 source tree; CPU rows ran on matched 8-thread Google Cloud Spot CPUs. Every cohort from the v0.11.0 table is preserved below alongside the new v0.12.0 depth-invariance and matched-CPU metrics.

| Benchmark / Cohort | Meniscus v0.11.0 | Meniscus v0.12.0 |
|---|---:|---:|
| 3x-thinning 6-cohort mean LinAUROC (Refit / Inductive) | 0.7184 / 0.7515 | **0.5328 / 0.5491** |
| 3x-thinning 6-cohort mean same-depth k15 (Refit / Inductive) | 0.6508 / 0.6787 | **0.5443 / 0.5471** |
| 3x-thinning 20k PBMC LinAUROC (Refit / Inductive) | 0.8659 / 0.8823 | **0.5167 / 0.5421** |
| 3x-thinning PBMC 5p LinAUROC (Refit / Inductive) | 0.7970 / 0.8180 | **0.5151 / 0.5157** |
| 3x-thinning Heart 10k LinAUROC (Refit / Inductive) | 0.6988 / 0.7156 | **0.5098 / 0.5182** |
| 3x-thinning Kang IFN-beta LinAUROC (Refit / Inductive) | 0.6060 / 0.6982 | **0.5157 / 0.5099** |
| 3x-thinning Kang inductive cell-type purity (overall / balanced) | 0.8961 / 0.7829 | **0.8965 / 0.7838** |
| 3x-thinning PBMC-ch LinAUROC (Refit / Inductive) | 0.5535 / 0.5808 | **0.5024 / 0.5023** |
| 3x-thinning sc3 LinAUROC (Refit / Inductive) | 0.7890 / 0.8140 | **0.6371 / 0.7065** |
| Matched 8-thread CPU dense Poisson(3) / Poisson(20) wall (s) | 6.58 / 7.49 | **5.22 / 5.59** |
| Matched 8-thread CPU wide 4k x 20k wall (s) / host RSS (MB) | 291.04 / **3752.7** | **288.01** / 3772.2 |
| 14 dense i.i.d. nulls total spurious PCs | 0 | **0** |
| Open-8 doublet panel mean (F1) | 0.5988 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4667 | **0.4667** |
| Barnyard 4-cohort mean (F1) | 0.7308 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5599 / 0.8493 / 0.6486 / 0.0726 | **0.5599 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | **319.01** | 423.84 |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s) | 0.8901 / **63.56** | **0.8901** / 103.13 |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1435 / 0.3313 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1) | 0.8898 | **0.8898** |
| hm-6k (F1) | 0.8973 | **0.8973** |
| Xi-Li mkidney-ch (F1) | 0.4771 | **0.4771** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3443 | **0.3443** |
| Xi-Li pbmc-ch (F1) | 0.6195 | **0.6195** |
| GSE152981 PBMC HTO doublets (F1) | 0.4260 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s) | 0.2883 / **51.71** | **0.2883** / 129.17 |
| Pure-singlet false doublets (hm-12k / sc3) | 1 / 13 | **1 / 13** |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 5.29% | **5.29%** |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 0 / 0 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 33.70 / **55.92** | **33.70** / 69.70 |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 0 / 0 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored %) | 28.00% / 24.24% | **28.00% / 24.24%** |
| Brain E18 ambient (empty / de novo unfloored %) | 0.00% / 23.09% | **0.00% / 23.09%** |
| Heart 10k ambient (empty / de novo unfloored %) | 22.82% / 24.29% | **22.82% / 24.29%** |
| 20k PBMC ambient (empty / de novo unfloored % / VRAM GB) | 32.79% / 32.68% / 7.94 | **32.79% / 32.68% / 7.28** |
| hgmm 1k v3 barnyard ambient (empty / de novo %) | 81.81% / 81.04% | **81.81% / 81.04%** |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.85% / **65.35** / 12.69 / 8055.9 | **90.85%** / 112.90 / **12.69 / 8055.9** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB / RSS MB) | **118.12 / 6.35** / 47238.9 | 128.15 / 7.27 / **47237.5** |
| Kang IFN-beta latent (batch / bio ASW / L40S s) | 0.9976 / 0.6778 / **31.68** | **0.9977 / 0.6786** / 31.83 |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07282 / 0.04771 | **0.07280 / 0.04770** |

## Prior Release Highlights (v0.11.0)

v0.11.0 upgrades spectral variance exactness, pure-PyTorch GPU speed and memory, atlas-scale numerical stability, PyTorch 2.8 CUDA compatibility, and full-API CUDA determinism across `_spectral.py`, `_matrix.py`, `_ambient.py`, `_doublet.py`, `_denoising.py`, and `model.py` while remaining a 100% pure-Python (`py3-none-any`) package with zero native CUDA extensions, zero user-facing tuning knobs, and zero new open statistical constants (22 open constants, unchanged from v0.10.0).

- **Exact Gram variance contraction (`_spectral.py` — 233 to 0 spurious dense null components):** Replaces the Chebyshev variance approximation in `_asinh_pearson_stats_streamed` and `_asinh_pearson_stats_coo` with the exact column-wise Gram identity for the zero-offset residual operator, reducing dense variance error from 5.67e-2 to 2.97e-8, cutting spurious latent components across 14 dense i.i.d. nulls from 233 to 0 (preserving planted ranks 19/19 and 7/7), and lifting all-15 doublet accuracy (F1 0.5566 to 0.5599, AUROC 0.8490 to 0.8493, AUPRC 0.6433 to 0.6486, Brier 0.0731 to 0.0726; open-8 F1 0.5972 to 0.5988; Stoeckius CBMC AUPRC 0.2613 to 0.3313; HMEC-orig F1 0.2563 to 0.2883).
- **Portable pure-PyTorch GPU speed and memory engine (`_matrix.py`, `_spectral.py`, `_doublet.py`, `_ambient.py`):** Bounded-VRAM compact GPU CSR caching with per-sample multi-shard GPU gather and explicit-zero stripping, shortened spectral lifetimes, 4M-nnz chunked synthetic COO projection, contracted ambient `_by_type` peer sums with hoisted EM invariants, sync-free k-NN self-masking, and certified Hellinger-JSD lazy merging accelerate SC3 by 2.40x (153.14s to 63.84s, VRAM 14.96 to 12.69 GB, host RSS 8294.0 to 8056.6 MB), Perez 111k PBMC by 1.76x (194.58s to 110.77s, VRAM 9.23 to 6.35 GB), and the full 15-dataset doublet panel by 1.63x (500.50s to 307.65s).
- **Atlas-scale stability, PyTorch 2.8 warning cure, and full-API determinism:** Switching `_ambient.py:_likelihood` to the minority-weight Bernoulli-KL parameterization prevents binary32 overflow at 10^8+ cluster counts; replacing `.median(dim=1)` with deterministic sorted lower-median (`_row_median`) plus version-aware CUDA determinism scoping eliminates PyTorch 2.8 CUDA warning storms (11,348 and 9,808 warnings down to 0, accelerating mkidney-ch 3.70x and sc3 doublets 4.80x on PyTorch 2.8) and eliminates `denoise()` CUDA repeat drift (59,022 PBMC diffs and 162,165 heart diffs down to 0).

### Paired v0.11.0 Accuracy, Determinism, Speed & Memory Benchmarks (Same-Run Paired vs v0.10.0)

Each row ran in isolated OS subprocesses on an NVIDIA L40S GPU on the exact v0.11.0 source tree. Every cohort from the v0.10.0 table is preserved below alongside the new v0.11.0 metrics.

| Benchmark / Cohort | Meniscus v0.10.0 | Meniscus v0.11.0 |
|---|---:|---:|
| 14 dense i.i.d. nulls total spurious PCs | 233 | **0** |
| Open-8 doublet panel mean (F1) | 0.5972 | **0.5988** |
| Same-species 4-cohort mean (F1) | 0.4661 | **0.4667** |
| Barnyard 4-cohort mean (F1) | 0.7282 | **0.7308** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.5566 / 0.8490 / 0.6433 / 0.0731 | **0.5599 / 0.8493 / 0.6486 / 0.0726** |
| All-15 open doublet panel total wall time (L40S s) | 500.50 | **307.65** |
| 10x hgmm 1k v2 doublets (F1) | 1.0000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1 / L40S s) | 0.8893 / 150.61 | **0.8901 / 61.68** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.1298 / 0.2613 | **0.1435 / 0.3313** |
| Xi-Li hm-12k (F1) | **0.8938** | 0.8898 |
| hm-6k (F1) | **0.8997** | 0.8973 |
| Xi-Li mkidney-ch (F1) | **0.4774** | 0.4771 |
| Xi-Li HMEC-rep-MULTI (F1) | 0.3441 | **0.3443** |
| Xi-Li pbmc-ch (F1) | **0.6206** | 0.6195 |
| GSE152981 PBMC HTO doublets (F1) | 0.4224 | **0.4260** |
| HMEC-orig-MULTI (F1 / L40S s) | 0.2563 / 96.73 | **0.2883 / 50.93** |
| Pure-singlet false doublets (hm-12k / sc3) | **1 / 12** | 1 / 13 |
| Batch 0-vs-1 role-swap max prob diff | 0.0000 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 0 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | **3.17%** | 5.29% |
| PyTorch 2.8 CUDA warnings (mkidney-ch / sc3 doublets) | 11348 / 9808 | **0 / 0** |
| PyTorch 2.8 CUDA wall time (mkidney-ch / sc3 doublets s) | 120.66 / 266.30 | **32.60 / 55.51** |
| Denoise CUDA 2x repeat diffs (PBMC 5p / heart 10k) | 59022 / 162165 | **0 / 0** |
| PBMC 5p ambient (empty / de novo unfloored %) | **28.02% / 26.89%** | 28.00% / 24.24% |
| Brain E18 ambient (empty / de novo unfloored %) | **3.55%** / 0.00% | 0.00% / **23.09%** |
| Heart 10k ambient (empty / de novo unfloored %) | 22.82% / 24.24% | **22.82% / 24.29%** |
| 20k PBMC ambient (empty / de novo unfloored %) | 31.47% / 31.11% | **32.79% / 32.68%** |
| hgmm 1k v3 barnyard ambient (empty / de novo %) | 81.76% / **81.22%** | **81.81%** / 81.04% |
| sc3 Next GEM hgmm 10k empty (rem % / L40S s / VRAM GB / RSS MB) | 90.62% / 153.14 / 14.96 / 8294.0 | **90.85% / 63.84 / 12.69 / 8056.6** |
| Perez 111k PBMC 10-batch (L40S s / VRAM GB) | 194.58 / 9.23 | **110.77 / 6.35** |
| Kang IFN-beta latent (batch / bio ASW / L40S s) | 0.9976 / **0.6814** / 33.08 | **0.9976** / 0.6778 / **30.59** |
| MCV denoising Poisson deviance (heart 10k / PBMC 5p) | 0.07282 / 0.04772 | **0.07282 / 0.04771** |

## Prior Release Highlights (v0.10.0)

v0.10.0 upgrades doublet calibration and GPU determinism across `_doublet.py`, `_spectral.py`, `_ambient.py`, and `model.py` while keeping zero user-facing tuning knobs, zero ambient physics drift, and full v0.9.0 checkpoint compatibility.

- **Calibrated adaptive doublet calling (+10.11 pp open-8 F1, -91% to -99% pure-singlet false positives):** Replaces the fixed `t = 2.0` cutoff with a continuous adaptive threshold `t* = max(2.0, q_25(r_post_syn))` and smooth quadratic support regularization `p_obs * p_syn / (p_syn^2 + 0.05^2)`, paired with exact unweighted PU warmup on Pass 1, matched Pass-1 homotypic-control `w_het`, unconditional thinned self-copy masking, 3-pass iterative singlet-weighted k-NN, and 8-replicate Pass-3 Monte Carlo pooling. Across all 15 open doublet datasets on L40S, mean F1 rises from 0.4983 to 0.5566 (AUPRC 0.6385 to 0.6433, AUROC 0.8474 to 0.8490, Brier 0.0758 to 0.0731), open-8 mean F1 rises from 0.4961 to 0.5972, and pure-singlet false doublets drop from 104 to 1 on hm-12k and 141 to 12 on sc3.
- **Bit-exact CUDA determinism & batch-order symmetry:** Deterministic integer reductions (`_added`, `_det_coo_matmul_f64`), order-invariant per-sample RNG seeding from sorted library sizes, and a single CUDA-only scoped determinism guard drive same-seed `mkidney-ch` CUDA flips from 32 to 0 (with 0 warnings when `CUBLAS_WORKSPACE_CONFIG` is unset), cut 5-seed PBMC flip share from 4.49% to 3.17%, cut batch role-swap probability drift from 0.1253 to 0.0000, and leave global PyTorch CPU determinism untouched.
- **Direct ambient filter & lower GPU/host memory (-6.05 GB VRAM, -540 MB host RSS):** Replacing cuDNN `conv1d` with an exact direct matrix filter (`_blur`, exact to `4.44e-16` including `half >= size`) cuts sc3 peak VRAM from 21.01 to 14.96 GB, open-tissue VRAM by 32%–43%, and host RSS by ~540 MB while preserving exact 5-decimal parity on Kang latent integration and MCV denoising.

### Paired v0.10.0 Doublet, Ambient, Stability & Memory Benchmarks (Same-Run Paired vs v0.9.0)

Each row ran in isolated OS subprocesses on an NVIDIA L40S GPU.

| Benchmark / Cohort | Meniscus v0.9.0 | Meniscus v0.10.0 |
|---|---:|---:|
| Open-8 doublet panel mean (F1) | 0.4961 | **0.5972** |
| Same-species 4-cohort mean (F1) | 0.4314 | **0.4661** |
| Barnyard 4-cohort mean (F1) | 0.5608 | **0.7282** |
| All-15 open doublet panel (F1 / AUROC / AUPRC / Brier) | 0.4983 / 0.8474 / 0.6385 / 0.0758 | **0.5566 / 0.8490 / 0.6433 / 0.0731** |
| 10x hgmm 1k v2 doublets (F1) | 0.4000 | **1.0000** |
| sc3 Next GEM hgmm 10k doublets (F1) | 0.8645 | **0.8893** |
| Stoeckius CBMC 8k doublets (F1 / AUPRC) | 0.0859 / 0.2308 | **0.1298 / 0.2613** |
| Xi-Li hm-12k (F1) | 0.8929 | **0.8938** |
| hm-6k (F1) | 0.8660 | **0.8997** |
| Xi-Li mkidney-ch (F1) | 0.4020 | **0.4774** |
| Xi-Li HMEC-rep-MULTI (F1) | 0.2983 | **0.3441** |
| Xi-Li pbmc-ch (F1) | 0.5944 | **0.6206** |
| GSE152981 PBMC HTO doublets (F1) | **0.4309** | 0.4224 |
| HMEC-orig-MULTI (F1) | **0.2992** | 0.2563 |
| Pure-singlet false doublets (hm-12k / sc3) | 104 / 141 | **1 / 12** |
| Batch 0-vs-1 role-swap max prob diff | 0.1253 | **0.0000** |
| CUDA same-seed flips (mkidney-ch) | 32 | **0** |
| 5-seed doublet call flip share (PBMC 5p) | 4.49% | **3.17%** |
| PBMC 5p ambient (empty / de novo unfloored %) | 28.13% / 26.39% | **28.02% / 26.89%** |
| hgmm 1k v3 barnyard ambient (empty / de novo %) | 77.99% / 79.54% | **81.76% / 81.22%** |
| sc3 Next GEM hgmm 10k (L40S VRAM GB / RSS MB) | 21.01 / 8863.4 | **14.96 / 8316.0** |
| Kang IFN-beta latent (batch / bio ASW) | 0.9979 / 0.6847 | **0.9979 / 0.6847** |
| MCV denoising Poisson deviance (PBMC 5p / heart 10k) | 0.81603 / 0.81370 | **0.81603 / 0.81370** |

## Prior Release Highlights (v0.9.0)

Meniscus v0.9.0 rebuilds ambient RNA decontamination (`_ambient.py`, `model.py`) around a unified count-physics model separating constant-in-depth ambient soup, lane-wide swapped molecules, per-droplet second lineages (doublets and transitional paths), and endogenous expression with a hierarchical gene depth-exponent model.

- **Zero false removal on raw & empty-droplet nulls:** Removes 0.0000% across all 26 Class 1 nulls (without empty droplets on `log1p` & `binary 0/1`, and all raw 5/8-type equal-depth nulls), all 10 Class 5 nulls, all 15 raw empty-droplet nulls (8/8 single-type NB(3), 4/4 bulk NB(3), 3/3 mito 0%-soup), and uneven gene-depth nulls (`Laplace` 0.15: 0.0% total & worst gene).
- **De novo parity on full-size real tissues & barnyards:** Matches empty-droplet mode without empties on PBMC and heart (`pbmc_5p` 20.6%, `pbmc_10k` 37.1%, `20k_pbmc` 34.8%, `heart_10k` 24.5%, `brain` 19.7% dn / 2.7% em at 99.5%–99.9% ret), lifts `sc3` dn to 95.34% (+8.66 pp), reaches 79.0%/80.2% on `hgmm_1k_v3`, and clears 77.4%–82.3% on zero-donor `sc3_dom`.
- **Preserves doublets, paths, sorted lanes & exact-truth planted soup:** Keeps 100.0% of 0%-soup 70:30 doublets (97.0%/87.5% nat at 5%) and 100.0% of 5%–40% paths; lifts doublet AUROC to 0.9786 (0%), 0.9764 (5%), and 0.4466 on `sc3`. Beats v0.8.4 on 47/48 STD & UNTH planted 1%–20% pbL1 errors (all 12/12 0%-soup = 0.00%) and wins 9/9 empty-guided tests vs SoupX & DecontX.
- **Safe sorted lanes, lower VRAM & PyTorch >= 2.1 compat:** Deleting the circular bulk empty reading gives 0/12 >2x soup and max 1.67% own loss on 98.5%–99.5% PBMC lanes (0/12 >1% at 0% soup). Chunks doublets into 4,096-row blocks (20k PBMC VRAM 16.88 to 9.31 GB; `sc3` fits 22 GB L4 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), guards zero-row FFTs, and uses exact GPU sums.

### Ambient Decontamination Physics Comparison (v0.9.0 vs Paired v0.8.4, SoupX & DecontX)

Un-filtered off-target markers on real tissues mix dissolved soup with heterotypic doublets and low-level native RNA (Yang et al., *Genome Biology* 2020, `10.1186/s13059-020-1950-6`; *bioRxiv* `10.64898/2026.01.13.699237v2`). Removing only constant-in-depth soup and swapped RNA preserves doublets, paths, and sorted populations while delivering accurate planted-truth cleaning.

All v0.9.0 (`b236f36e`) and paired v0.8.4 (`13635af3`) values below come from one atomic run on NVIDIA L4 GPUs (with paired v0.8.4 `sc3` and `sc3_dom` on 48 GB L40S because v0.8.4 OOMs on 22 GB L4). SoupX 1.6.2 and DecontX 1.26.0 values use the same tissue and recipe (planted 1% and 3% R rows used separate soup draws; 10% used the same draw).

#### 1A. Exact-Truth Planted Soup (0 / 1 / 3 / 10 / 20%: Zero-Soup Rem % · pbL1 % (Stripped Pairs))

| Fixture & Mode | SoupX 1.6.2 / DecontX 1.26.0 (0 / 1 / 3 / 10%) | Meniscus v0.8.4 (paired L4) | Meniscus v0.9.0 (paired L4) |
|---|---|---|---|
| STD clean_heart empty | SX 1.0% / 79.0 / 39.8 / 56.9 · DX 0.04% / 49.0 / 28.6 / 20.9 | 0.01% / 34.0(0) / 25.8(0) / 17.9(0) / 16.7(0) | **0.00% / 24.3(0) / 16.3(0) / 10.3(0) / 8.0(0)** |
| STD clean_heart de novo | DX 0.03% / 62.3 / 67.5 / 68.1 | 0.01% / 45.5(0) / 53.9(0) / 70.4(0) / 76.1(0) | **0.00% / 34.6(0) / 22.1(0) / 11.9(0) / 9.2(0)** |
| STD clean_brain empty | SX 1.0% / 41.7 / 24.1 / 21.8 · DX 3.43% / 608.9 / 169.1 / 54.4 | 5.14% / 691.7(538) / 251.3(585) / 73.2(590) / 38.6(603) | **0.00% / 32.3(0) / 21.1(0) / 19.3(0) / 12.3(0)** |
| STD clean_brain de novo | DX 0.18% / 79.3 / 75.6 / 71.1 | 0.01% / 79.0(0) / 76.3(0) / 79.2(0) / 85.4(0) | **0.00% / 71.7(0) / 44.0(0) / 26.1(0) / 14.0(0)** |
| STD clean_pbmc empty | SX 1.0% / 38.9 / 63.6 / 57.8 · DX 0.30% / 49.8 / 39.8 / 26.8 | 0.60% / 93.5(20) / 43.4(19) / 32.1(30) / 36.7(40) | **0.00% / 32.5(0) / 24.3(0) / 19.0(1) / 17.5(3)** |
| STD clean_pbmc de novo | DX 0.10% / 47.3 / 43.9 / 41.2 | 0.01% / 35.4(0) / 31.2(0) / 52.5(0) / 89.0(0) | **0.00% / 35.5(7) / 26.9(7) / 20.8(3) / 17.7(2)** |
| UNTH clean_heart empty | — | 3.68% / 628.2(351) / 208.9(340) / 70.6(346) / 34.5(289) | **0.00% / 44.5(0) / 48.6(34) / 17.8(49) / 12.8(58)** |
| UNTH clean_heart de novo | — | 2.02% / 304.9(115) / 86.8(102) / 70.5(41) / 87.9(10) | **0.00% / 67.4(0) / 35.6(16) / 17.4(28) / 14.3(64)** |
| UNTH clean_brain empty | — | 14.69% / 1726.5(2432) / 558.9(2338) / 159.9(2279) / 74.5(2303) | **0.00% / 44.5(0) / 30.5(0) / 15.1(0) / 12.3(0)** |
| UNTH clean_brain de novo | — | 5.21% / 544.1(32) / 155.6(30) / 75.8(21) / 75.4(8) | **0.00% / 82.4(0) / 59.6(0) / 23.7(0) / 19.4(0)** |
| UNTH clean_pbmc empty | — | 3.19% / 294.2(12) / 91.8(12) / 32.9(14) / 39.5(12) | **0.00% / 51.0(0) / 28.2(0) / 19.6(2) / 18.0(1)** |
| UNTH clean_pbmc de novo | — | 1.02% / 139.2(3) / 65.0(4) / 48.6(2) / 71.4(0) | **0.00% / 45.5(0) / 39.1(1) / 29.3(3) / 22.5(1)** |

#### 1B. Biological Preservation, Sorted Lanes, Doublet AUROC & Dominated Barnyards

| Evaluation Axis | Raw / Ref | Meniscus v0.8.4 (same-run paired) | Meniscus v0.9.0 (paired) |
|---|---:|---:|---:|
| Bidirectional 70:30 doublets 0% soup (A70:B30 / B70:A30 %) | 100 / 100 | 17.2 / 26.8 (DecontX 14 / 27) | **100.0 / 100.0** |
| Bidirectional 70:30 doublets 5% soup (A70:B30 / B70:A30 raw %) | 100 / 100 | 15.4 / 25.8 (nat 16.0 / 28.5) | **95.0 / 82.8** (nat **97.0 / 87.5**) |
| Continuous 5%–40% paths (synth / PBMC dn / PBMC em %) | 100 / 100 / 100 | 85.4 / 11.5 / 11.2 | **100.0 / 100.0 / 100.0** |
| Downstream doublet AUROC (A70:B30 0% / 5% / sc3) | 0.9786 / 0.9682 / 0.4765 | 0.6894 / 0.6122 / 0.2727 | **0.9786 / 0.9764 / 0.4466** |
| Sorted PBMC 98.5%–99.5% 3% soup (max mult / max own loss %) | <=2.0x / <=10% | 1.65x / 3.46% (0/12 >2x) | **0.93x / 1.67%** (0/12 >2x) |
| Sorted PBMC & Heart 99%–99.5% 0% soup (lanes >1% / max loss %) | 0 / <=1% | 3/12 / 4.376% | **0/12 / 0.348%** |
| Dominated sc3 human +0 / +20 / +300 / +1000 / +3000 (%) | — | **81.2 / 80.5 / 78.5 / 79.1** / 81.0 | 77.4 / 76.6 / 47.6 / 54.1 / **87.9** |
| Dominated sc3 mouse +0 / +20 / +300 / +1000 / +3000 (%) | — | **83.6 / 82.8 / 81.4 / 80.9** / 82.4 | 82.3 / 81.3 / 51.2 / 58.5 / **87.9** |
| Native mito loss under 10% soup (1% nat, 30% share, 2 seeds) | 0.0 / 0.0 | 0.0% / 0.0% (32/96 >50% grid) | 3.90% / 3.07% (**28/96** >50% grid) |
| Empties 0.1% skew smoothness (1.337–1.349 max step) | smooth | 0.00 pp | **0.01 pp** |
| Lysed-only HBB (5% / 40% / 100% soup share) | — | 100.0% / 21.8% / 5.1% | **99.98% / 99.97%** / 0.0% |
| Stray cells clean_pbmc (+0 / +1 / +20 / +100 removed/planted) | 1.00 | 0.734 / 0.751 / 0.905 / 0.959 | **0.875 / 0.809** / 0.871 / 0.929 |

---

## Installation

```bash
pip install meniscus-sc
```

Requires Python 3.10+, PyTorch 2.1+, NumPy, and SciPy (`anndata` optional for `AnnData` workflows). Runs on NVIDIA GPUs automatically when CUDA is available and falls back cleanly to CPU.

---

## Quick Start

```python
import anndata as ad
from meniscus import Meniscus

adata = ad.read_h5ad("raw_counts.h5ad")  # raw integer UMI or read counts
model = Meniscus()                       # auto-detects CUDA or CPU; zero tuning knobs
model.fit_transform(adata, batch_key="batch", sample_key="lane")

# Cell-level outputs:
has_struct = adata.uns["meniscus"]["has_latent_structure"]  # False when K_raw == 0 (Z has shape (N, 0))
Z = adata.obsm["X_meniscus"]                       # depth-invariant rate embedding Z_rate (N, K*)
X_clean = adata.layers["meniscus_clean"]           # ambient-decontaminated count matrix
dbl_prob = adata.obs["meniscus_doublet_prob"]      # calibrated doublet probability (scored on Z_snr)
is_dbl = adata.obs["meniscus_predicted_doublet"]   # boolean doublet call
amb_frac = adata.obs["meniscus_ambient_fraction"]  # exact removed UMI fraction per cell

# Per-gene weights and components in adata.var:
w_gene = adata.var["meniscus_gene_weight"]              # composite weight sqrt(p_sig * s_bio) * f_win
w_sig  = adata.var["meniscus_gene_significance"]        # Smyth-2004 / EMG posterior significance p_sig
w_amp  = adata.var["meniscus_gene_amplitude"]           # biological variance share s_bio
w_fwin = adata.var["meniscus_gene_within_batch_share"]  # within-batch variance share V_win / V_tot
w_svd  = adata.var["meniscus_gene_svd_scale"]           # Z_rate SVD column scale w_gene / sqrt(V_tot)
```

For SciPy CSR inputs (`out = model.fit_transform(X_csr, batch_idx=batches)`), the same arrays and `has_latent_structure` flag are returned in the output dictionary. Checkpoints saved with `model.save()` store `emb_mode`, `ambient_fraction`, and row fingerprints, and load v0.8.0–v0.8.4 archives cleanly for `transform()` and `denoise()`.

---

## Benchmarks

Ambient decontamination, null classes, sorted-lane checks, and paired GPU timing in Section 1 were measured atomically on commit `b236f36e` against paired v0.8.4 (`13635af3`). Alignment and denoising modules (`_alignment.py`, `_denoising.py`) are unchanged from v0.8.4 and carry their verified measurements in Section 2; v0.10.0 updates `_doublet.py`, `_spectral.py`, and `_ambient.py` (`_blur` filter) as reported in the v0.10.0 table above.

Embedded figures show the historical v0.5.0 plates (which carry legacy "Held-out" panel labels); current v0.9.0 ambient and unchanged v0.8.4 latent, doublet, and denoising numbers appear in the tables below.

### 1. Paired Real-Cohort Ambient & Resource Benchmarks (v0.9.0 vs v0.8.4, SoupX & DecontX)

Each Meniscus row ran in an isolated OS subprocess on an NVIDIA L4 GPU (`24 GB` VRAM, `cpu=4`; v0.8.4 `sc3` ran on a 48 GB L40S, and v0.9.0 `sc3` on 22 GB L4 requires `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). SoupX 1.6.2 and DecontX 1.26.0 values use the same tissue and recipe (`hgmm_1k_v3` SoupX is an earlier v0.8.0 reference).

| Dataset | SoupX / DecontX (empty; DX dn) | v0.8.4 em / dn (Ret) | v0.9.0 em / dn (Ret) | v0.8.4 Wall / VRAM / RSS | v0.9.0 Wall / VRAM / RSS |
|---|---:|---:|---:|---:|---:|
| sc3_v3_nextgem_hgmm10k | SoupX 91.2% / DecontX 79.2% (61.5%) | 93.97% / 86.68% (L40S) | **93.03% / 95.34%** (99.1%) | 100.9s / 26.9G / 9.5G | 217.1s / **21.0G*** / 9.5G |
| hgmm_1k_v3 | SoupX 89.2%† | **85.84% / 84.98%** (99.6%) | 79.00% / 80.25% (99.7%) | 9.2s / 1.9G / 5.8G | 26.9s / 3.8G / 6.7G |
| 10x_pbmc_5p_v2 | SoupX 36.4% / DecontX 82.6% (72.2%) | 55.36% / 56.90% (99.3%) | 20.71% / 20.64% (99.9%) | 19.0s / 7.4G / 5.7G | 50.2s / 6.4G / 6.6G |
| 10x_pbmc_10k_v3 | — | 78.52% / 74.70% (96.3%) | 40.03% / 37.10% (99.7%) | 23.6s / 9.0G / 7.0G | 61.3s / 7.1G / 9.0G |
| 10x_20k_pbmc_ht_nextgem | SoupX 38.1% / DecontX 77.5% (71.0%) | 69.18% / 60.05% (96.3%) | 35.18% / 34.81% (99.8%) | 42.1s / 16.9G / 7.4G | 77.9s / **9.3G** / 8.3G |
| 10x_heart_10k_v3 | SoupX 21.0% / DecontX 60.6% (55.9%) | 49.98% / 49.31% (98.3%) | 21.92% / 24.48% (99.9%) | 22.1s / 7.5G / 5.8G | 56.0s / 7.5G / 6.7G |
| 10x_e18_mouse_brain | SoupX 37.3% / DecontX 57.4% (51.2%) | 62.00% / 56.59% (96.5%) | 2.71% / 19.70% (99.9%) | 16.9s / 6.0G / 5.5G | 53.2s / 5.7G / 6.4G |

*\*`sc3` on 22 GB L4 requires `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. †Earlier v0.8.0 README reference (SoupX version unrecorded; not in `real_r_incumbents_v090.json`).*

### 2. Unchanged Latent Integration, Doublet, Transform & Denoising Benchmarks (v0.8.4 Core)

`_alignment.py` and `_denoising.py` are unchanged from v0.8.4; v0.10.0 retains exact parity on Kang latent integration and MCV denoising while upgrading doublet calibration and GPU determinism (see v0.10.0 Highlights above).

| Open-Tier Dataset / Metric (v0.8.4 Core) | Best Incumbent | v0.8.3 (paired) | v0.8.4 / v0.9.0 Core |
|---|---:|---:|---:|
| Next GEM barnyard doublets sc3_v3_nextgem_hgmm10k_dbl (AUPRC / F1) | scDblFinder 0.9808 / Scrublet 0.9181 | 0.9798 / 0.8796 | **0.9798 / 0.8645** |
| 4-HTO cell hashing doublets gse152981_pbmc_hto_dbl (AUPRC / F1) | Solo 0.5231 / Solo 0.5569 | 0.5349 / 0.4278 | **0.5361 / 0.4343** |
| Barnyard doublets 10x_hgmm_1k_v2_dbl (AUPRC / F1) | scDblFinder/scds/DoubletFinder 1.0000 / Scrublet 0.7500 | 1.0000 / 0.4000 | **1.0000 / 0.3750** |
| Known-batch `transform()` drift: kang / pancreas / muscle_ss2 / pbmc_scvi | — | 5.13% / 6.93% / 11.04% / 2.04% | **0.15% / 0.64% / 1.01% / 0.02%** |
| Known-batch `transform()` drift: human_lung (16b) / immune_hum_mou (23b) | — | 11.25% / 11.39% | **3.18% / 4.48%** |
| MCV denoising 10x_neuron_10k_v3 matched-2k (p=0.9 / p=0.5 dev) | scVI 0.5248 (p=0.9) | 0.52186 / 0.92785 | **0.52186 / 0.92785** |
| Kang 3x structured thinning (kNN-15 same / LinProbe AUROC / unit-Z) | ideal 0.50 / 0.50 / 0.50 | 0.5809 / 0.5840 / 0.6389 | **0.5809 / 0.5840 / 0.6389** |
| Open multi-batch scIB (Clean-7 / All-9 mean, `scib-metrics` 0.6.3) | Scanpy PCA50 0.5811 / 0.5667 | 0.7274 / 0.6996 | **0.7291 / 0.7009** |
| Original 7-atlas panel (Clean-4 / All-7 mean, v0.8.1 baseline) | Harmony 0.7561 / 0.7217 | 0.7964 / 0.7620 | **0.7964 / 0.7620** |
| Xi & Li 16-dataset doublet panel (AUROC / AUPRC / auto-F1 / Brier) | Scrublet F1 0.236 | 0.8186 / 0.5902 / 0.5251 / 0.0765 | **0.8187 / 0.5902 / 0.5251 / 0.0765** |

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Historical v0.5.0 Meniscus Ambient and Doublet Benchmark Plate" width="100%">
</p>

*Historical v0.5.0 benchmark plate (pre-v0.9.0 ambient model); see Tables 1A–1B and Section 1 above for current v0.9.0 exact-truth and real-tissue ambient benchmarks.*

### 3. Blind Held-Out Baseline (v0.8.1 Evaluated; Reference Open Benchmarks (v0.8.4–v0.17.0))

Evaluated paired on v0.8.1 vs v0.8.0 on untouched held-out cohorts (26/26 runs, 0 warnings; aggregate metrics only). Neither v0.8.2–v0.8.4 nor v0.9.0 consumed a new sealed slot; v0.9.0 replaces `_ambient.py` and makes no sealed ambient claim prior to post-release blind evaluation.

| Sealed Track (v0.8.1 Baseline; Unchanged Core Only) | Best Incumbent | v0.8.0 (paired) | v0.8.1 Result |
|---|---:|---:|---:|
| Validated primary doublet (n=1): AUPRC / AUROC / F1_auto / Brier | scds 0.4885 / scDblFinder 0.5211 | 0.5265 / 0.8439 / 0.5157 / 0.0536 | **0.5242 / 0.8435 / 0.5260 / 0.0537** |
| MCV denoising (n=3, matched-2k): Poisson dev / sqrt MSE / cell r | scVI 0.2788 / MAGIC 5.1077 | 0.2736 / 5.4398 / 0.4580 | **0.2727 / 5.4274 / 0.4597** |
| Latent integration (n=3, `scib-metrics` 0.6.3): Total / Bio / Batch | scVI 0.5453 / Harmony 0.5348 | 0.5608 / 0.5125 / 0.6332 | **0.5735 / 0.5406 / 0.6228** |

### 4. Null Calibration (All 5 Mandatory Classes) & Repeatability (v0.9.0)

| Null Class / Check | v0.8.4 (same-run paired) | v0.9.0 (`b236f36e`) Result |
|---|---|---|
| Class 1 (26 depth & transform nulls without empties on `log1p`/`binary 0/1`, raw 5/8-type eq) | 0.00%–0.46% (`log1p` 0.070%) | **0.0000%** across all 26/26 runs |
| Class 1 (uneven gene-depth `Laplace` scale 0.15: dn tot/worst & em; binary PBMC + matching binary empties) | 0.97%/3.27% & 12.07%; 9.34% | **0.0000% / 0.00% & 0.0000%; 0.0000%** |
| Class 2 (real `pbmc_5p` row & column permutation) | 0.0084% / 0.0081% | **0.0037% / 0.0017%** (med diff 3e-5) |
| Class 3 (real `pbmc_5p` 5-seed stability) | std 0.0036%, 0.00114 flips | **std 0.0017%, 0.0000 flips > 0.02** |
| Class 4 (asymmetric pairs: 70:30 doublets 0% / 5% & sc3_dom H/M +3000) | 17.2/26.8% (0%), 16.0/28.5% (5%) | **100/100% (0%), 97.0/87.5% (5%), 87.9/87.9% (+3000)** |
| Class 5 (1- & 5-type NB(3) 1k/4k/16k + Synth 10/30% DE + mixed sig+noise + HEK293T) | 0.00%–24.13% | **0.0000%** across all 10/10 runs |
| Nulls WITH raw empties (mito 0%-soup / 5-type NB(3) bulk / 1-type 8 seeds) | 66.5% (1 of 3; others 0.00%) / 8.2–12.5% / 0.5–15.3% | **0.00% / 0.00% / 0.00%** across all 15/15 runs |

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

## Known Issues & Honest Limitations

- **v0.19.0 ambient tradeoffs & scope:** (1) Equal-terms soup-vs-no-soup rival settling and iterative droplet sorting increase 8-thread CPU fit time on megascale matrices (`300k_1ch` 838.83 -> 1561.35 s, `119k_8ch` 1370.01 -> 2564.71 s on `c3d-highmem-16`, 8 threads) while reducing 119k 8-ch host RSS (**7.166 -> 6.755 GiB**); (2) under Vuong gene-sampling uncertainty (`_claim`), very low soup (`~2%`) mixed with swapped molecules or small `G = 400` low-cell-count synthetic lanes (`3` or `10` types) can abstain conservatively (as does `pbmc-ch`), trading rare low-signal recall for near-zero false claims across soup-free and heavy-noise `fog` controls; (3) small-tissue GPU peak NVML rises +1.7–+3.8 GiB (`brain`/`pbmc_5p`/`hgmm_1k`) while large cohorts (`sc3`, `HMEC-orig`, `119k 8-ch`) stay flat.

- **Strictly disjoint preferential-pair doublets (v0.10.0):** In strictly disjoint multi-lineage mixtures where doublets occur exclusively between one single lineage pair, the adaptive BLS threshold `t* = max(2.0, q_25(r_post_syn))` can be dominated by unoccupied synthetic pairs (reducing recall in that edge case); real overlapping-lineage biological conjugates such as PBMC T-cell + Myeloid pairs retain high recall (95.3% at 50:50 and 76.0% at 70:30), and a unified preferential-pair & empty-contaminated doublet estimator is slated for v0.18.0.
- **Equal-depth contract (both modes):** Because v0.9.0 separates soup by depth constancy, both empty-droplet and de novo modes abstain when library depths are equalized (`Var(log L) ~ 0`), protecting housekeeping RNA.
- **Legacy test updates for v0.9.0:** `test_ambient.py` and `test_invariants_and_validation.py` fixtures were updated from constant depth to `lognormal(0, 0.35)` depth spread, and the 5x-skewed-empties threshold was set to 55% (v0.9.0 removes 60.6% without the circular bulk reading).
- **Non-raw inputs (`0/1`, `log1p`) with real empties:** Without empty droplets, `0/1` and `log1p` nulls remove 0.00%–0.07% (transformed 12-type nulls: 0.05%–0.08%); with raw real empties, soup-free `0/1` or `log1p` tissue redraws can remove 5%–16% (emitting a non-integer warning). The binary-matrix test uses matching binary 0/1 empties (`0.00%`).
- **Single-population & sorted lanes:** Without the bulk empty reading, 71/72 single-population lanes and all 12/12 98.5%–99.5% pure PBMC lanes clean cleanly (`<= 0.93x` soup, `<= 1.67%` own loss; 0/12 >1% loss at 0% soup), though strongly distorted empties recover less soup (5x skew: 60.6%) and real `brain` with empties removes 2.7% (19.7% de novo).
- **Small lanes (`ENOUGH = 20`) & subsampled tissues:** When no lineage holds at least 20 cells, Meniscus emits a `UserWarning` and judges soup on the largest cluster alone. Real-tissue de novo parity narrows at 1/2–1/4 subsampled cell counts (`20k_pbmc` 35/8/0% dn vs 35/35/1% em; `pbmc_5p` 21/0/0% dn vs 21/11/20% em).
- **Sublinear native genes & many small overlapping clusters:** De novo without empties, native genes with very low depth exponent (`0–0.5`) can lose counts (0% lost with matching empties). In simulated lanes with 8–11 highly overlapping small types (60 cells each), cleaning can abstain or vary across row permutations.
- **Dominated barnyards & `hgmm_1k_v3` vs v0.8.4:** On `sc3` subsets with +300/+1,000 minority-species cells, v0.9.0 removes 47.6%–58.5% vs 78.5%–81.4% in v0.8.4 (rising to 76.6%–82.3% at +0/+20 and 87.9% at +3,000). On `hgmm_1k_v3`, removal is 79.0% / 80.2% vs 85.8% / 85.0% in v0.8.4 (earlier v0.8.0 SoupX ref 89.2%).
- **Planted edge cases & single-gene soup:** On UNTH heart 10%–20%, v0.9.0 cuts pbL1 3x–6x vs v0.8.4 while flagging 28–64 stripped pairs (vs 289–346 em and 10–41 dn in v0.8.4); STD PBMC dn 1%–3% flags 7 pairs (vs 0). 100%-single-gene lysed HBB abstains (0% vs 99.98%–99.96% at 5%–40% share).
- **Mitochondrial scope across 96 simulated settings:** At 1% native / 10% soup / 30% share, v0.9.0 loses 3.90%–3.07% native mito RNA (v0.8.4: 0.0%). Across the 96-setting `(0.5–2% native x 5–20% soup x 10–50% share)` grid, v0.9.0 loses >50% native mito RNA in 28/96 runs vs 32/96 for v0.8.4 (median 2.32% vs 0.0%).
- **Runtime & host memory vs VRAM trade:** On L4, v0.9.0 runs 1.8x–3.0x slower than v0.8.4 (23–78 s vs 9–42 s) and uses ~850 MB more host RSS (GPU cuFFT library overhead; tied 9.5 GB on `sc3`), while cutting 20k PBMC VRAM 45% (16.88 to 9.31 GB) and fitting `sc3` inside 22 GB L4 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Unchanged v0.8.4 core notes:** Clean-molecule weighting in `denoise()` trades minor MCV variance (mean +0.000135 Poisson deviance) and leaves residual cross-species tail on `hgmm_1k_v3` (filter doublets and ambient counts before `denoise()`). Shallow 300-UMI `lupus300` still emits 149–592 seed-varying false doublets on seeds 2–4; see `CHANGELOG.md` for full v0.8.1–v0.8.4 details.

<details>
<summary>Fixed Constants Inventory (Audited across <code>src/meniscus/</code>, v0.19.0)</summary>

Meniscus exposes zero user-facing tuning knobs while keeping explicit fixed constants in `src/meniscus/`. As of v0.19.0, a complete live `0.5x / 2x` sweep across all 20 scalar/tuple constants in `_ambient.py` on genuine 2D-Poisson planted soup (`0.1445`), zero-soup null (`0.0000`), and heavy-noise `fog` (`0.0000`) shows **0 / 40 null or `fog` breaks**, **19 / 20 `HARMLESS_FLAT`**, and **1** remaining sensitive `_ambient.py` constant (`SWAP_SPREAD = 0.4`), bringing total open statistical cliffs across `src/meniscus/` from `22 -> 3` (`SWAP_SPREAD = 0.4` in `_ambient.py`, `1.08` in `_spectral.py`, and `q = 0.25` in `_doublet.py`).

- **`_ambient.py` (v0.19.0 equal-terms depth-growth model + bounded slabbed BLAS; 1 open sensitive + 19 flat constants):**
  - Open sensitive on planted soup (`0` null/`fog` breaks): `SWAP_SPREAD = 0.4` (`max |dp| = 0.3144`, `null = 0.0`, `fog = 0.0`).
  - Verified `HARMLESS_FLAT` across `0.5x / 2x` (`0 / 38` null/`fog` breaks): `ENOUGH = 10`, `FEW = 10`, `MAIN_TYPES = 12`, `LIFT = 0.2`, `SOUP_SPREAD = 0.2`, `SMOOTH = 0.6`, `WITNESS = 1.0`, `PROOF = 3.0`, `EXACT = 0.03`, `TAIL = 4.0`, `PRECISE = 0.05`, `REACH = 3.5`, `ODD_FOLD = 10.0`, `PACE_SPREAD = 0.1`, `SWAP_CENTRE = 0.006`, `SWAP_DIFFER = 0.3`, `SWAP_KNOWN = 0.2`, `EVEN = (0.05, 5.0)`.
  - Pure `INFRA/TILE` / search-grid bounds: `8_000_000`-nnz `sorted_droplets` slab, `CHUNK = 2_000_000`, `GENES = 4000`, `SEARCH_GENES = 2000`, `ROUGH_GENES = 1000`, `ABREAST = 4`, `TOGETHER = 6`, `SORTS = 2`, `ROUNDS = 5`, `FINER = 8`, `WIDE = 2`, `STEP = 0.1`, `FINE = 0.02`, `DEPTH_BINS = 8`, and search grids (`ALIKE`, `LOOSE`, `SHARED`, `MISFILED`, `STRAY`, `KAPPA`).
- **`_directmark.py` (v0.12.0–v0.14.0, 0 new open statistical constants):** Pure numerical integration / Chebyshev quadrature infrastructure (`_dm_quad_rule` tolerance derived from `sqrt(finfo(float64).eps)`, Chebyshev adaptive doubling cap `n_nodes <= 128`, exponential trapezoidal quadrature + Chebyshev cosine-node interpolation, shared-response Chebyshev-Lobatto out-of-range basis, `1 << 22` GPU/CPU scratch tile, and `1e-12`/`1e-30` numerical division guards).
- **`_occupancy.py` (v0.15.0–v0.16.0, 0 new open statistical constants):** Exact symmetric next-molecule predictability vote (`he = 0.5 * h_t`, `1e-4` floor) and two-component asymmetric Laplace quantized log-depth MLE with exact Jeffreys scale penalty, exact integer-GCD PCR scaling, `0.9999` active-split check, `50`-cell occupied foreground minimum, `block = 1 << 20` streaming tile, and standard minimum-sample guard `n >= 30`.
- **CPU megascale storage & `_doublet.py` micro-state floor (v0.18.0, 0 new open statistical constants):** All new v0.18.0 literals (`65536` / `8192` panel capacities, `48 * max_block_nnz` replay/cache bound, `1 << 53` exact-float64 mantissa guard, `149` / `24` IEEE-754 binary32 spacing bounds) are pure hardware/storage/IEEE-754 capacities verified invariant across 0.5x/1x/2x budgets; `_doublet.py`'s `m_bal = min(max(K + 2, 6), ...)` floor sits cleanly on a `[3, 9]` plateau across imbalanced panels.
- **`_flow.py` (v0.16.0–v0.17.0, 0 new open statistical constants):** Exact integer-GCD PCR scaling + Closed-form global Lyapunov acquisition-flow calibration (`G P + P G = Q`, `ln 2` midpoint, `1 - ln 2` limit gauge, `[-30, 30]` exponent overflow guard, `1 << 22` matmul tile, `4_000_000`-nnz streaming slab, `N >= 4` guard, and `1e-6`/`1e-30` numerical division guards).
- **`_spectral.py` (1 open legacy cliff):** `1.08` 3-draw parallel-analysis margin; `L_ref = median(L_eff)` in `Z_rate`; Chebyshev-SVD tolerances, `K_max = 128`, `n_null <= 15_000`, and EB dispersion hyperprior clamps.
- **`_doublet.py` (v0.10.0–v0.17.0):** 4,096-row synthetic doublet chunking, `_PASS2_MC_REPS = 8`, `n_passes = 3`, adaptive BLS quantile `q = 0.25` (smooth open constant), quadratic support scale `0.05` (flat across 0.5x/2x), `k_nn` in [15, 60], `thr >= 2.0`, `pi <= 0.45`, IVF scaling above 50k refs, 80,000-row subsampled synthetic-doublet reference cap when weighted occupancy is active, `8192`-row sparse presence tile (`INFRA/TILE`), smooth `p_hom^2` cross-state heterotypic parent mixing across `min(max(K+2, 6), n_ref//20)` micro-states, and `K == 1` RMS scaling with observed-density valley check.
- **`_alignment.py`, `_denoising.py`, `_matrix.py`, `model.py`:** Soft-assignment `sigma = 0.1`, ridge `0.2`, `k` in `[15, 50]` for `denoise()`, `max_block_nnz = 60_000_000`, packed GPU CSR headroom threshold (`48` bytes/nnz, bounded by `min(max(scratch // 2, free_mem // 4), free_mem - scratch)`), 1M/2M/4M-nnz streaming slabs and 1,024-cell 16-step `E[N_det | phi] == N_det` bisection in `transform()` (`INFRA/TILE`), `>= 5%` (`0.05`) empty-barcode `UserWarning` notification (UX only, zero statistical effect), and empty-droplet cutoff `Q05(L)`.

</details>

## Citation

```bibtex
@software{meniscus2026,
  author = {Tarashansky, Alexander},
  title = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year = {2026},
  version = {0.19.0},
  url = {https://github.com/openevidence/meniscus}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
