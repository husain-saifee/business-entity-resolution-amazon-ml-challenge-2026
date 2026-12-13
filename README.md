<div align="center">

# Business Entity Resolution — Amazon ML Challenge 2026

**Large-scale multi-source entity matching across 1.73M test entities, 10M+ candidate records, and multilingual business registries — achieving ~78% Macro $F_{0.5}$ (`0.7805` train / `0.7729` held-out).**

[![Live Project Page](https://img.shields.io/badge/GitHub%20Pages-Live%20Case%20Study-0ea5e9?style=for-the-badge&logo=github)](https://husain-saifee.github.io/business-entity-resolution-amazon-ml-challenge-2026/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20Blocking-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Pairwise%20Ranker-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![Polars](https://img.shields.io/badge/Polars-Data%20Workflows-CD792C?style=for-the-badge&logo=polars&logoColor=white)](https://pola.rs/)
[![GPU](https://img.shields.io/badge/Compute-Colab%20%7C%20Dual%20Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)

[Explore Interactive Showcase](https://husain-saifee.github.io/business-entity-resolution-amazon-ml-challenge-2026/) · [Pipeline v4 Source](src/pipeline_v4.py) · [Colab Notebook](notebooks/entity_resolution_pipeline.ipynb)

</div>

---

## Key Highlights

- **Scale:** Processed **1,732,544 test Source 1 entities** against **9,505,800 indexed Source 2/3 candidates** across `France`, `India`, and `US`, generating and scoring **11,261,869 candidate pairs**.
- **Performance Jump:** Lifted validation Macro $F_{0.5}$ from **`0.0857` (Day 1 baseline)** to **`0.7805` train / `0.7729` held-out (~78%)** and blocking recall from **`36.64%` to `65.05%`**.
- **Cross-Script Alias Mining:** Automatically mined **132,348 high-confidence native-to-English business name aliases** (Devanagari, Malayalam, Tamil, and more) directly from ground-truth co-occurrences.
- **Memory-Safe Country Waterfall:** Partitioned blocking by country (`France`, `India`, `US`) and ran a 4-key waterfall (`Exact` → `Sorted` → `First-2` → `First-1`) inside an `8 GB` DuckDB spill budget, avoiding OOM crashes on `India`'s `36.4M+` exact-key pairs.
- **Validated Competition Package:** Generated and verified `output/matching_results.tsv` (**1,314,172** non-empty match sets, **418,372** predicted singletons) and `output/candidate_pairs.tsv` (**1,665,568** non-empty candidate lists) across all **1,732,544** required rows.

> **Interactive Visual Walkthrough:** Open the [GitHub Pages Case Study](https://husain-saifee.github.io/business-entity-resolution-amazon-ml-challenge-2026/) for an interactive pipeline evolution chart, country-by-country waterfall breakdown, entity-level $F_{0.5}$ threshold simulator, and feature catalog.

---

## Problem & Evaluation Metric

Given a query registry (**Source 1**) and two noisy reference registries (**Source 2** and **Source 3**), each entity row contains `entity_id`, `country`, `business_name`, and `business_address`. For every `Source 1` record, the system must predict:

1. `candidate_pairs.tsv`: ranked top-K candidate IDs from `Source 2` / `Source 3`.
2. `matching_results.tsv`: the final set of true matching entity IDs (or empty for singletons).

Models are scored with **precision-weighted Macro $F_{0.5}$** ($\beta = 0.5$, weighting precision 4× more than recall):

$$F_{0.5} = \frac{(1 + 0.5^2) \cdot P \cdot R}{0.5^2 \cdot P + R} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$$

- **Singleton rule:** If ground truth is empty (`[]`), predicting `[]` scores `1.0`, while predicting any false positive scores `0.0`.
- **Dataset footprint:**

| Split | Table | Row Count |
|---|---|---:|
| Train | `train_source1.tsv` | `2,206,821` |
| Train | `train_source2.tsv` | `5,034,616` |
| Train | `train_source3.tsv` | `5,285,603` |
| Train | `train_ground_truth.tsv` | `2,206,821` |
| Test | `test_source1.tsv` | `1,732,544` |
| Test | `test_pool` (indexed S2 + S3) | `9,505,800` |

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw TSV Registries<br/>S1 (1.73M) + S2/S3 (9.51M)"] --> B["DuckDB SQL Normalization<br/>NFKD Ascii Folding & Suffix Stripping"]
    G["Train Ground Truth<br/>(Leak-Free Holdout Split)"] --> C["Cross-Script Alias Miner<br/>132,348 Native->EN Rules"]
    C --> B
    B --> D["Country-Partitioned 4-Key Waterfall<br/>K1 Exact -> K2 Sorted -> K3 First2 -> K4 First1"]
    D --> E["22-Signal Pairwise Feature Extractor<br/>Name/Address Overlap & Rank Signals"]
    E --> F["LightGBM Binary Classifier<br/>23 Chunks x 500k Pairs"]
    F --> H["Entity-Level 3-Threshold Optimizer<br/>empty=0.45 | match=0.45 | rel=0.70"]
    H --> I["Validated TSV Package<br/>1,732,544 Rows (Exit Code 0)"]
```

---

## Iterative Progression & Benchmarks

Evaluated on a deterministic, leak-free **50,000-entity Source 1 validation split** (`hash(entity_id) % 44 = 0`, comprising `47,147` non-singletons and `2,853` singletons; LightGBM trained on `37.5k` entities and tested on `12.5k` unseen entities):

| Iteration | Key Changes | Blocking Recall | Heuristic / Train $F_{0.5}$ | Held-Out $F_{0.5}$ | Full 50k $F_{0.5}$ |
|---|---|---:|---:|---:|---:|
| **v1 Baseline** | Exact normalized name + 5/6-digit postal match (Top 10) | `36.64%` | `0.0857` | — | `0.0857` |
| **v1 + Aliases** | Mined native-to-EN aliases (`152,457`) + sorted + phonetic keys (Top 12) | `41.61%` | `0.0902` | — | `0.0902` |
| **v2 DuckDB SQL** | Replaced Python UDFs with pure DuckDB SQL macros + `132,348` aliases | `60.70%` | `0.5140` | — | `0.5140` |
| **v3 LightGBM** | Postal-free K1–K3 + address-word overlap + 19-feature LightGBM + 3-threshold tuning | `61.05%` | `0.7281` | `0.7249` | `0.7037` |
| **v4 Production** | 4-Key blocking (added K4 first-word) + **22 features** + country waterfall + chunked inference | **`65.05%`** | **`0.7805`** | **`0.7729`** | **`0.7559`** |

---

## Four Engineering Breakthroughs

### 1. Diagnostic Error Analysis Exposed a False Postal Assumption
Auditing **100,729 missed true pairs** in [notebooks/entity_resolution_pipeline.ipynb](notebooks/entity_resolution_pipeline.ipynb) revealed why early recall stalled near `41%`:
- **`97,952` (`97.2%`) missed pairs had missing postal codes** — most 5–6 digit numbers inside `business_address` were house or street numbers, not ZIP/PIN codes.
- **`4,857` records collapsed to empty strings** after stripping non-Latin scripts (`ब्लैक इन्वेस्टमेंट्स प्राइवेट लिमिटेड`, `ഹോട്ടൽ ഐടി പ്രൈവറ്റ് ലിമിറ്റഡ്`).
- **`67,992` (`67.5%`) shared the exact first normalized word**, motivating prefix blocking (`K3` first-2 tokens and `K4` first token) gated by address-token overlap (`ao >= 1`).

### 2. Ground-Truth Native-to-English Alias Mining
Rather than invoking expensive translation models across 10M+ records, `pipeline_v4.py` mines exact cross-script mappings from non-validation training pairs where a `Source 2/3` surface string maps to a canonical English `Source 1` name at least 3 times with $\ge 70\%$ confidence (`132,348` aliases saved to `aliases.parquet` in `74s`).

### 3. Country-Partitioned Waterfall Blocking (Fixing Test-Set OOM)
Global joins across `9.51M` test candidates hit memory ceilings when `India` alone generated **36.4M exact-name (`K1`)** and **36.5M sorted-token (`K2`)** candidate pairs. Partitioning by `country` (`France`, `India`, `US`) with DuckDB disk spilling (`PRAGMA memory_limit='8GB'`, `threads=4`) and only running expensive `K3`/`K4` fallbacks for entities with `< 10` candidates cut peak memory and finished full test blocking in **434s**:

| Country | K1 (Exact) | K2 (Sorted) | Fallback Entities | K3 (First-2) | K4 (First-1) | Merge Time |
|---|---:|---:|---:|---:|---:|---:|
| **France** | `2,318,732` | `2,639,982` | `210,111` | `1,563,803` | `475,155` | `54s` |
| **India** | `36,414,147` | `36,503,144` | `512,842` | `2,612,576` | `990,854` | `270s` |
| **US** | `7,045,216` | `7,299,645` | `561,579` | `2,359,670` | `469,741` | `108s` |
| **Total Merged (Top 10)** | — | — | — | — | — | **`11,261,869` pairs (`434s`)** |

### 4. Entity-Level 3-Threshold Optimization & TSV Quote Fix
Pairwise LightGBM probabilities (`n_estimators=300`, `num_leaves=63`, `lr=0.05`) are converted into entity-level predictions via a grid-searched decision rule (`empty=0.45`, `match=0.45`, `rel=0.70`):
1. If $\max_j p_{ij} < 0.45$, predict empty (singleton).
2. Otherwise keep candidates $j$ where $p_{ij} \ge \max(0.45,\; 0.70 \cdot \max_k p_{ik})$.

During submission validation, DuckDB's default `COPY` emitted literal `""` for empty strings, causing `validate_submission.py` to count `0` empty rows. Adding `QUOTE '', NULLSTR ''` in [src/pipeline_v4.py](src/pipeline_v4.py) (and providing [src/sanitize_submission.py](src/sanitize_submission.py)) fixed the export:
- `output/matching_results.tsv`: **1,732,544 rows** (**418,372** empty, **1,314,172** non-empty matches)
- `output/candidate_pairs.tsv`: **1,732,544 rows** (**66,976** empty, **1,665,568** non-empty candidates)

---

## 22 Engineered Pairwise Signals (`pipeline_v4.py`)

| Category | Features |
|---|---|
| **Blocking & Rank Signals (5)** | `bp` (best priority key 1–4), `num_keys` (matched keys count), `ba` (max address token overlap), `rn` (candidate rank within entity), `cand_cnt` (total candidates for entity) |
| **Name Similarity (10)** | `exact_nm`, `exact_raw`, `exact_sn`, `exact_f2`, `f1_match`, `len_diff_nm`, `token_diff_nm`, `jaccard_nm`, `dice_nm`, `contain_nm` |
| **Address Overlap (5)** | `jaccard_ad`, `dice_ad`, `contain_ad`, `ad_words_s1`, `ad_words_s23` |
| **Registry Source Indicators (2)** | `is_source2` (`S2-` prefix), `is_source3` (`S3-` prefix) |

Top split-importance signals reported during LightGBM development (`pipeline_v3.py`): `cand_cnt` (`1016`), `jaccard_ad` (`844`), `dice_ad` (`814`), `ba` (`733`), `is_source2` (`523`), `len_diff_nm` (`494`), `rn` (`454`).

---

## Technologies & Compute Environment

- **Core Pipeline (`src/`):** Python, DuckDB (out-of-core SQL blocking, macros, Parquet caching), LightGBM, NumPy, Pandas.
- **Challenge Workflow & Compute Stack:** Built and iterated on Google Colab, alongside Polars data-processing workflows and multi-GPU indexing/matching acceleration (dual NVIDIA Tesla T4 GPUs) across the broader challenge workflow.

---

## Repository Structure

```text
.
├── docs/                                   # Interactive GitHub Pages showcase (HTML/CSS/JS)
├── notebooks/
│   └── entity_resolution_pipeline.ipynb    # Sanitized Colab notebook (EDA -> v1 -> v4 + validation)
├── src/
│   ├── pipeline_v4.py                      # Production 4-key blocking + 22-feature LightGBM + test submission
│   ├── pipeline_v3.py                      # Postal-free LightGBM + 3-threshold optimization iteration
│   ├── pipeline_v2.py                      # Pure DuckDB SQL baseline iteration
│   ├── metrics.py                          # Official F_0.5 and Macro F_0.5 evaluation functions
│   ├── text_utils.py                       # Unicode script router & canonical name/postal helpers
│   └── sanitize_submission.py              # TSV empty-field normalizer (strips literal "")
├── tests/
│   └── test_pipeline_utils.py              # Unit tests for F_0.5, text normalization, 22 features & TSV sanitizer
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Run the End-to-End Pipeline
Place the competition dataset under `dataset/train/` and `dataset/test/` (auto-detected by [src/pipeline_v4.py](src/pipeline_v4.py)), then execute:

```bash
# Train LightGBM, tune Macro F_0.5 thresholds, and generate validated test submission
python src/pipeline_v4.py --mode all

# Or run phases independently:
python src/pipeline_v4.py --mode train   # Produces lgbm_model.txt, thresholds.json, aliases.parquet
python src/pipeline_v4.py --mode test    # Produces output/candidate_pairs.tsv & output/matching_results.tsv
```

### 4. Validate Submission Files
```bash
python utils/validate_submission.py \
  --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv \
  --test-dir dataset/test
```

---

<div align="center">
Built by <a href="https://github.com/husain-saifee">Husain Saifee</a> · MIT License
</div>
