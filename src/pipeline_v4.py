#!/usr/bin/env python3
"""
pipeline_v4.py - Entity Resolution Pipeline: High-Recall Blocking + LightGBM + Test Submission
=============================================================================================
Upload to Google Colab, then run:
  !pip install -q duckdb lightgbm
  !python pipeline_v4.py

This script achieves:
  Phase 1 (Option A): Enhanced 4-Key Blocking (Postal-Free, Address-Aware) +
                      LightGBM Pairwise Classifier + Ultrafast Macro F_0.5 Threshold Tuning.
  Phase 2 (Option B): End-to-End Test Set Generation, Chunked Streaming Inference,
                      output/candidate_pairs.tsv & output/matching_results.tsv Export,
                      and Automated Validation with utils/validate_submission.py.

Usage modes:
  !python pipeline_v4.py               # Runs both Phase 1 (Train/Val) & Phase 2 (Test Submission)
  !python pipeline_v4.py --mode train  # Runs only Phase 1 (Model Training & Validation Benchmark)
  !python pipeline_v4.py --mode test   # Runs only Phase 2 (Test Set Inference & Submission Export)
"""
import os
import sys
import time
import json
import argparse
import subprocess
import numpy as np
import pandas as pd

DB = "pipeline_v4.duckdb"
MODEL_FILE = "lgbm_model.txt"
THRESH_FILE = "thresholds.json"

# Hyperparameters
VAL_MOD = 44
VAL_LIMIT = 50000
BLOCK_CAP = 500
F2_CAP = 200
F1_CAP = 300
TOP_K = 15

# Legal suffixes to strip
SUFFIXES = [
    'pvt', 'private', 'limited', 'ltd', 'llc', 'llp', 'inc',
    'incorporated', 'corp', 'corporation', 'company', 'plc',
]


def _strip(col):
    """SQL expression that removes legal suffixes from a normalized name."""
    e = "' '||COALESCE(" + col + ",'')||' '"
    for s in SUFFIXES:
        e = "replace(" + e + ",' " + s + " ',' ')"
    return "trim(regexp_replace(" + e + ",' +',' ','g'))"


def entity_f05(true_ids, pred_ids):
    """Computes precision-heavy F_0.5 score for a single Source 1 entity."""
    t_set = set(true_ids) if true_ids else set()
    p_set = set(pred_ids) if pred_ids else set()
    if not t_set:
        return 1.0 if not p_set else 0.0
    if not p_set:
        return 0.0
    tp = len(t_set & p_set)
    if not tp:
        return 0.0
    prec = tp / len(p_set)
    rec = tp / len(t_set)
    return (1.25 * prec * rec) / (0.25 * prec + rec)


def extract_features(df):
    """Vectorized / fast feature extraction on candidate pairs."""
    n = len(df)
    s1_nm = df['s1_nm'].fillna('').astype(str).tolist()
    s23_nm = df['s23_nm'].fillna('').astype(str).tolist()
    s1_raw = df['s1_raw_nm'].fillna('').astype(str).tolist()
    s23_raw = df['s23_raw_nm'].fillna('').astype(str).tolist()
    s1_sn = df['s1_sn'].fillna('').astype(str).tolist()
    s23_sn = df['s23_sn'].fillna('').astype(str).tolist()
    s1_f2 = df['s1_f2'].fillna('').astype(str).tolist()
    s23_f2 = df['s23_f2'].fillna('').astype(str).tolist()
    s1_ad = df['s1_ad'].fillna('').astype(str).tolist()
    s23_ad = df['s23_ad'].fillna('').astype(str).tolist()
    cid_list = df['cid'].astype(str).tolist()

    exact_nm = np.zeros(n, dtype=np.float32)
    exact_raw = np.zeros(n, dtype=np.float32)
    exact_sn = np.zeros(n, dtype=np.float32)
    exact_f2 = np.zeros(n, dtype=np.float32)
    f1_match = np.zeros(n, dtype=np.float32)
    len_diff_nm = np.zeros(n, dtype=np.float32)
    token_diff_nm = np.zeros(n, dtype=np.float32)
    jaccard_nm = np.zeros(n, dtype=np.float32)
    dice_nm = np.zeros(n, dtype=np.float32)
    contain_nm = np.zeros(n, dtype=np.float32)
    jaccard_ad = np.zeros(n, dtype=np.float32)
    dice_ad = np.zeros(n, dtype=np.float32)
    contain_ad = np.zeros(n, dtype=np.float32)
    ad_words_s1 = np.zeros(n, dtype=np.float32)
    ad_words_s23 = np.zeros(n, dtype=np.float32)
    is_source2 = np.zeros(n, dtype=np.float32)
    is_source3 = np.zeros(n, dtype=np.float32)

    for i in range(n):
        nm1, nm2 = s1_nm[i], s23_nm[i]
        exact_nm[i] = 1.0 if nm1 == nm2 and nm1 != '' else 0.0
        exact_raw[i] = 1.0 if s1_raw[i] == s23_raw[i] and s1_raw[i] != '' else 0.0
        exact_sn[i] = 1.0 if s1_sn[i] == s23_sn[i] and s1_sn[i] != '' else 0.0
        exact_f2[i] = 1.0 if s1_f2[i] == s23_f2[i] and s1_f2[i] != '' else 0.0

        t1 = nm1.split()
        t2 = nm2.split()
        if t1 and t2:
            f1_match[i] = 1.0 if t1[0] == t2[0] else 0.0
            s1_set, s2_set = set(t1), set(t2)
            inter = len(s1_set & s2_set)
            union = len(s1_set | s2_set)
            jaccard_nm[i] = inter / union if union else 0.0
            dice_nm[i] = 2.0 * inter / (len(t1) + len(t2))
            min_len = min(len(s1_set), len(s2_set))
            contain_nm[i] = inter / min_len if min_len else 0.0
            token_diff_nm[i] = abs(len(t1) - len(t2))
        len_diff_nm[i] = abs(len(nm1) - len(nm2))

        ad1 = s1_ad[i].split()
        ad2 = s23_ad[i].split()
        ad_words_s1[i] = len(ad1)
        ad_words_s23[i] = len(ad2)
        if ad1 and ad2:
            a1_set, a2_set = set(ad1), set(ad2)
            ad_inter = len(a1_set & a2_set)
            ad_union = len(a1_set | a2_set)
            jaccard_ad[i] = ad_inter / ad_union if ad_union else 0.0
            dice_ad[i] = 2.0 * ad_inter / (len(ad1) + len(ad2))
            min_ad = min(len(a1_set), len(a2_set))
            contain_ad[i] = ad_inter / min_ad if min_ad else 0.0

        cid = cid_list[i]
        if cid.startswith('S2-'):
            is_source2[i] = 1.0
        elif cid.startswith('S3-'):
            is_source3[i] = 1.0

    return pd.DataFrame({
        'bp': df['bp'].values.astype(np.float32),
        'num_keys': df['num_keys'].values.astype(np.float32),
        'ba': df['ba'].values.astype(np.float32),
        'rn': df['rn'].values.astype(np.float32),
        'cand_cnt': df['cand_cnt'].values.astype(np.float32),
        'exact_nm': exact_nm,
        'exact_raw': exact_raw,
        'exact_sn': exact_sn,
        'exact_f2': exact_f2,
        'f1_match': f1_match,
        'len_diff_nm': len_diff_nm,
        'token_diff_nm': token_diff_nm,
        'jaccard_nm': jaccard_nm,
        'dice_nm': dice_nm,
        'contain_nm': contain_nm,
        'jaccard_ad': jaccard_ad,
        'dice_ad': dice_ad,
        'contain_ad': contain_ad,
        'ad_words_s1': ad_words_s1,
        'ad_words_s23': ad_words_s23,
        'is_source2': is_source2,
        'is_source3': is_source3,
    })




def main():
    # ── Argument Parsing ─────────────────────────────────
    parser = argparse.ArgumentParser(description="Entity Resolution Pipeline v4")
    parser.add_argument(
        "--mode",
        choices=["all", "train", "test"],
        default="all",
        help="Pipeline mode: 'all' (train+test), 'train' (validation only), 'test' (test submission only)"
    )
    args, _ = parser.parse_known_args()

    import duckdb
    import lightgbm as lgb

    # ── Configuration & Auto-Detection ───────────────────
    os.makedirs("output", exist_ok=True)

    # Auto-detect train dataset path
    _TRAIN_CANDIDATES = [
        "dataset/train",
        "student_resource/student_resource_main/dataset/train",
        "student_resource_main/dataset/train",
        "student_resource/dataset/train",
        "student_resource/student_resource/dataset/train",
        "../dataset/train",
        "../student_resource_main/dataset/train",
        "../student_resource/dataset/train",
    ]
    TRAIN_DIR = None
    for _c in _TRAIN_CANDIDATES:
        if os.path.isfile(os.path.join(_c, "train_source1.tsv")):
            TRAIN_DIR = _c
            break
    if TRAIN_DIR is None:
        for root, dirs, files in os.walk("."):
            if "train_source1.tsv" in files:
                TRAIN_DIR = root
                break

    # Auto-detect test dataset path
    _TEST_CANDIDATES = [
        "dataset/test",
        "student_resource/student_resource_main/dataset/test",
        "student_resource_main/dataset/test",
        "student_resource/dataset/test",
        "student_resource/student_resource/dataset/test",
        "../dataset/test",
        "../student_resource_main/dataset/test",
        "../student_resource/dataset/test",
    ]
    TEST_DIR = None
    for _c in _TEST_CANDIDATES:
        if os.path.isfile(os.path.join(_c, "test_source1.tsv")):
            TEST_DIR = _c
            break
    if TEST_DIR is None:
        for root, dirs, files in os.walk("."):
            if "test_source1.tsv" in files:
                TEST_DIR = root
                break

    print("=" * 65)
    print("       ML CHALLENGE 2026: BUSINESS ENTITY RESOLUTION PIPELINE V4")
    print("=" * 65)
    print(f"  Mode:           {args.mode.upper()}")
    print(f"  Train Dataset:  {TRAIN_DIR}")
    print(f"  Test Dataset:   {TEST_DIR}")
    print("=" * 65)


    # ═════════════════════════════════════════════════════════════════════
    # PHASE 1: MODEL TRAINING & VALIDATION BENCHMARK (OPTION A)
    # ═════════════════════════════════════════════════════════════════════
    if args.mode in ["all", "train"]:
        if TRAIN_DIR is None:
            raise FileNotFoundError("Train directory not found.")
        S1 = os.path.join(TRAIN_DIR, "train_source1.tsv")
        S2 = os.path.join(TRAIN_DIR, "train_source2.tsv")
        S3 = os.path.join(TRAIN_DIR, "train_source3.tsv")
        GT = os.path.join(TRAIN_DIR, "train_ground_truth.tsv")

        print("\n>>> STARTING PHASE 1: ENHANCED MODEL TRAINING & VALIDATION <<<\n")
        if os.path.exists(DB):
            try:
                os.remove(DB)
            except Exception:
                pass
        con = duckdb.connect(DB)
        t0 = time.time()

        # Step 1: SQL Macros
        print("[1/8] Creating SQL macros (pure DuckDB)...")
        con.execute(r"""
        CREATE OR REPLACE MACRO norm(raw) AS
          trim(regexp_replace(
            regexp_replace(
              translate(
                lower(COALESCE(CAST(raw AS VARCHAR),'')),
                'àáâãäåæçèéêëìíîïðñòóôõöùúûüýþÿ',
                'aaaaaaaceeeeiiiidnoooooouuuuyby'),
              '[^a-z0-9 ]',' ','g'),
            ' +',' ','g'));
        """)

        # Step 2: Validation Split
        t = time.time()
        print("\n[2/8] Creating 50k validation split...")
        strip_s1 = _strip("norm(s1.business_name)")
        con.execute(f"""
        CREATE TABLE val AS
        WITH base AS (
          SELECT
            s1.entity_id AS id, s1.country,
            {strip_s1} AS nm,
            norm(s1.business_name) AS raw_nm,
            norm(s1.business_address) AS ad,
            COALESCE(gt.matched_entity_ids,'') AS truth
          FROM read_csv('{S1}',delim='\t',header=True) s1
          LEFT JOIN read_csv('{GT}',delim='\t',header=True) gt
            ON s1.entity_id=gt.source1_entity_id
          WHERE hash(s1.entity_id)%{VAL_MOD}=0
          LIMIT {VAL_LIMIT}
        )
        SELECT *,
          array_to_string(list_sort(string_split(nm,' ')),' ') AS sn,
          array_to_string(string_split(nm,' ')[1:2],' ') AS f2,
          string_split(nm,' ')[1] AS f1
        FROM base;
        """)
        val_cnt = con.execute("SELECT count(*) FROM val").fetchone()[0]
        print(f"  {val_cnt:,} validation entities created [{int(time.time() - t)}s]")

        # Step 3: Mining Aliases from Ground Truth
        t = time.time()
        print("\n[3/8] Mining aliases from ground truth...")
        con.execute(f"""
        CREATE TABLE aliases AS
        WITH pairs AS (
          SELECT source1_entity_id AS sid,
                 unnest(string_split(matched_entity_ids,',')) AS cid
          FROM read_csv('{GT}',delim='\t',header=True)
          WHERE matched_entity_ids<>''
            AND source1_entity_id NOT IN (SELECT id FROM val)
        ),
        s23 AS (
          SELECT entity_id,business_name FROM read_csv('{S2}',delim='\t',header=True)
          UNION ALL
          SELECT entity_id,business_name FROM read_csv('{S3}',delim='\t',header=True)
        ),
        agg AS (
          SELECT s23.business_name AS src, norm(s1.business_name) AS tgt, count(*) AS n
          FROM pairs p
          JOIN read_csv('{S1}',delim='\t',header=True) s1 ON p.sid=s1.entity_id
          JOIN s23 ON p.cid=s23.entity_id
          GROUP BY src,tgt HAVING count(*)>=3
        ),
        ranked AS (
          SELECT src,tgt,n,
            n*1.0/sum(n) OVER(PARTITION BY src) AS conf,
            ROW_NUMBER() OVER(PARTITION BY src ORDER BY n DESC) AS rn
          FROM agg
        )
        SELECT src,tgt FROM ranked WHERE conf>=0.7 AND rn=1;
        """)
        con.execute("COPY aliases TO 'aliases.parquet' (FORMAT PARQUET);")
        na = con.execute("SELECT count(*) FROM aliases").fetchone()[0]
        print(f"  {na:,} aliases mined [{int(time.time() - t)}s]")

        # Step 4: Building Normalized Candidate Pool
        t = time.time()
        print("\n[4/8] Building candidate pool...")
        strip_pool = _strip("COALESCE(a.tgt,norm(r.business_name))")
        con.execute(f"""
        CREATE TABLE pool AS
        WITH base AS (
          SELECT
            r.entity_id AS id, r.country,
            {strip_pool} AS nm,
            norm(r.business_name) AS raw_nm,
            norm(r.business_address) AS ad
          FROM (
            SELECT entity_id,country,business_name,business_address
            FROM read_csv('{S2}',delim='\t',header=True)
            UNION ALL
            SELECT entity_id,country,business_name,business_address
            FROM read_csv('{S3}',delim='\t',header=True)
          ) r
          LEFT JOIN aliases a ON r.business_name=a.src
        )
        SELECT *,
          array_to_string(list_sort(string_split(nm,' ')),' ') AS sn,
          array_to_string(string_split(nm,' ')[1:2],' ') AS f2,
          string_split(nm,' ')[1] AS f1
        FROM base WHERE nm<>'';
        """)
        np_ = con.execute("SELECT count(*) FROM pool").fetchone()[0]
        print(f"  {np_:,} candidates indexed [{int(time.time() - t)}s]")

        # Step 5: Multi-Key Blocking (4 Keys)
        t = time.time()
        print("\n[5/8] Multi-key blocking (4 Keys: Exact, Sorted, First-2, First-1)...")

        # K1: Exact Name
        con.execute(f"""
        CREATE TABLE bc1 AS
        SELECT country,nm,count(*) AS n FROM pool
        WHERE nm<>'' GROUP BY country,nm HAVING count(*)<={BLOCK_CAP};

        CREATE TABLE c1 AS
        SELECT v.id AS sid, p.id AS cid, 1 AS pr,
          CASE WHEN v.ad='' OR p.ad='' THEN 0
               ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
          END AS ao
        FROM val v
        JOIN bc1 b ON v.country=b.country AND v.nm=b.nm
        JOIN pool p ON v.country=p.country AND v.nm=p.nm
        WHERE v.nm<>'';
        """)

        # K2: Sorted Tokens
        con.execute(f"""
        CREATE TABLE bc2 AS
        SELECT country,sn,count(*) AS n FROM pool
        WHERE sn<>'' GROUP BY country,sn HAVING count(*)<={BLOCK_CAP};

        CREATE TABLE c2 AS
        SELECT v.id AS sid, p.id AS cid, 2 AS pr,
          CASE WHEN v.ad='' OR p.ad='' THEN 0
               ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
          END AS ao
        FROM val v
        JOIN bc2 b ON v.country=b.country AND v.sn=b.sn
        JOIN pool p ON v.country=p.country AND v.sn=p.sn
        WHERE v.sn<>'';
        """)

        # K3: First 2 Words (Requires Address Overlap >= 1)
        con.execute(f"""
        CREATE TABLE bc3 AS
        SELECT country,f2,count(*) AS n FROM pool
        WHERE length(f2)>=4 GROUP BY country,f2 HAVING count(*)<={F2_CAP};

        CREATE TABLE c3 AS
        SELECT v.id AS sid, p.id AS cid, 3 AS pr,
          CASE WHEN v.ad='' OR p.ad='' THEN 0
               ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
          END AS ao
        FROM val v
        JOIN bc3 b ON v.country=b.country AND v.f2=b.f2
        JOIN pool p ON v.country=p.country AND v.f2=p.f2
        WHERE v.f2<>''
          AND (CASE WHEN v.ad='' OR p.ad='' THEN 0
                    ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
               END) >= 1;
        """)

        # K4: First Word (Requires Address Overlap >= 1 & length >= 4)
        con.execute(f"""
        CREATE TABLE bc4 AS
        SELECT country,f1,count(*) AS n FROM pool
        WHERE length(f1)>=4 GROUP BY country,f1 HAVING count(*)<={F1_CAP};

        CREATE TABLE c4 AS
        SELECT v.id AS sid, p.id AS cid, 4 AS pr,
          CASE WHEN v.ad='' OR p.ad='' THEN 0
               ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
          END AS ao
        FROM val v
        JOIN bc4 b ON v.country=b.country AND v.f1=b.f1
        JOIN pool p ON v.country=p.country AND v.f1=p.f1
        WHERE v.f1<>'' AND length(v.f1)>=4
          AND (CASE WHEN v.ad='' OR p.ad='' THEN 0
                    ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
               END) >= 1;
        """)

        n1 = con.execute("SELECT count(*) FROM c1").fetchone()[0]
        n2 = con.execute("SELECT count(*) FROM c2").fetchone()[0]
        n3 = con.execute("SELECT count(*) FROM c3").fetchone()[0]
        n4 = con.execute("SELECT count(*) FROM c4").fetchone()[0]
        print(f"  K1 (Exact):   {n1:,} pairs")
        print(f"  K2 (Sorted):  {n2:,} pairs")
        print(f"  K3 (First 2): {n3:,} pairs")
        print(f"  K4 (First 1): {n4:,} pairs [{int(time.time() - t)}s]")

        # Step 6: Merging Candidate Streams
        t = time.time()
        print(f"\n[6/8] Ranking top {TOP_K} candidates per entity...")
        con.execute(f"""
        CREATE TABLE top AS
        WITH merged AS (
          SELECT sid, cid, MIN(pr) AS bp, COUNT(*) AS num_keys, MAX(ao) AS ba
          FROM (SELECT * FROM c1 UNION ALL SELECT * FROM c2 UNION ALL SELECT * FROM c3 UNION ALL SELECT * FROM c4)
          GROUP BY sid, cid
        ),
        ranked AS (
          SELECT sid, cid, bp, num_keys, ba,
            ROW_NUMBER() OVER(PARTITION BY sid ORDER BY bp ASC, ba DESC, cid ASC) AS rn,
            COUNT(*) OVER(PARTITION BY sid) AS cand_cnt
          FROM merged
        )
        SELECT sid, cid, bp, num_keys, ba, rn, cand_cnt
        FROM ranked
        WHERE rn <= {TOP_K};
        """)

        con.execute("""
        CREATE TABLE candidate_pairs_features AS
        SELECT
          t.sid, t.cid, t.bp, t.num_keys, t.ba, t.rn, t.cand_cnt,
          v.nm AS s1_nm, v.raw_nm AS s1_raw_nm, v.sn AS s1_sn, v.f2 AS s1_f2, v.ad AS s1_ad,
          p.nm AS s23_nm, p.raw_nm AS s23_raw_nm, p.sn AS s23_sn, p.f2 AS s23_f2, p.ad AS s23_ad
        FROM top t
        JOIN val v ON t.sid = v.id
        JOIN pool p ON t.cid = p.id;
        """)

        vdf = con.execute("SELECT id, truth FROM val").fetchdf()
        cdf = con.execute("SELECT sid, cid, bp, ba FROM top").fetchdf()

        tmap = {
            row['id']: [m.strip() for m in row['truth'].split(',') if m.strip()]
            for _, row in vdf.iterrows()
        }
        cmap = cdf.groupby('sid')['cid'].apply(list).to_dict()
        total_true = sum(len(v) for v in tmap.values())
        found = sum(len(set(v) & set(cmap.get(k, []))) for k, v in tmap.items() if v)
        blocking_recall = found / total_true if total_true else 0.0

        print(f"  Candidate pairs: {len(cdf):,} across {len(cmap):,} entities")
        print(f"  >>> Candidate Blocking Recall: {blocking_recall * 100:.2f}% <<< [{int(time.time() - t)}s]")

        # Step 7: Feature Extraction
        t = time.time()
        print("\n[7/8] Extracting pairwise ML features (22 signals)...")
        df = con.execute("SELECT * FROM candidate_pairs_features").fetchdf()
        X = extract_features(df)

        sid_arr = df['sid'].values
        cid_arr = df['cid'].values
        y = np.array([1 if cid_arr[i] in tmap.get(sid_arr[i], []) else 0 for i in range(len(df))], dtype=np.int32)
        df['label'] = y
        print(f"  Extracted {len(X):,} feature rows | Positives: {np.sum(y):,} [{int(time.time() - t)}s]")

        # Step 8: LightGBM Training & Ultrafast Threshold Optimization
        t = time.time()
        print("\n[8/8] Training LightGBM & optimizing entity decision thresholds...")

        unique_sids = np.unique(sid_arr)
        np.random.seed(42)
        np.random.shuffle(unique_sids)
        n_train = int(len(unique_sids) * 0.75)
        train_sids = set(unique_sids[:n_train])
        val_sids = set(unique_sids[n_train:])

        train_mask = np.isin(sid_arr, list(train_sids))
        val_mask = np.isin(sid_arr, list(val_sids))

        model = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(
            X[train_mask], y[train_mask],
            eval_set=[(X[val_mask], y[val_mask])],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )

        # Save model
        model.booster_.save_model(MODEL_FILE)
        print(f"  Model saved to {MODEL_FILE}")

        # Predict probabilities
        df['prob'] = model.predict_proba(X)[:, 1]

        # Pre-index candidates per entity
        cands_lookup = {}
        for sid, group in df.groupby('sid'):
            cids = group['cid'].tolist()
            probs = group['prob'].values
            cands_lookup[sid] = (cids, probs, float(probs.max()))

        train_t_sets = {sid: set(tmap[sid]) for sid in train_sids if sid in tmap}
        val_t_sets = {sid: set(tmap[sid]) for sid in val_sids if sid in tmap}
        all_t_sets = {sid: set(ids) for sid, ids in tmap.items()}

        def fast_eval_f05(cands_dict, t_sets, eth, mth, rth):
            total = len(t_sets)
            if total == 0:
                return 0.0
            f05_sum = 0.0
            for sid, t_set in t_sets.items():
                if sid not in cands_dict:
                    f05_sum += 1.0 if not t_set else 0.0
                    continue
                cids, probs, max_p = cands_dict[sid]
                if max_p < eth:
                    f05_sum += 1.0 if not t_set else 0.0
                    continue
                cutoff = mth if mth > (max_p * rth) else (max_p * rth)
                tp = 0
                pred_cnt = 0
                for k in range(len(probs)):
                    if probs[k] >= cutoff:
                        pred_cnt += 1
                        if cids[k] in t_set:
                            tp += 1
                if not t_set:
                    f05_sum += 1.0 if pred_cnt == 0 else 0.0
                elif pred_cnt == 0 or tp == 0:
                    pass
                else:
                    prec = tp / pred_cnt
                    rec = tp / len(t_set)
                    f05_sum += (1.25 * prec * rec) / (0.25 * prec + rec)
            return f05_sum / total

        # Grid search
        best_score = -1.0
        best_params = (0.65, 0.55, 0.80)
        for eth in [0.45, 0.55, 0.65, 0.70]:
            for mth in [0.45, 0.55, 0.65, 0.75]:
                for rth in [0.70, 0.80, 0.85, 0.90]:
                    sc = fast_eval_f05(cands_lookup, train_t_sets, eth, mth, rth)
                    if sc > best_score:
                        best_score = sc
                        best_params = (eth, mth, rth)

        opt_eth, opt_mth, opt_rth = best_params
        val_heldout_f05 = fast_eval_f05(cands_lookup, val_t_sets, opt_eth, opt_mth, opt_rth)
        full_f05 = fast_eval_f05(cands_lookup, all_t_sets, opt_eth, opt_mth, opt_rth)

        # Save thresholds
        thresh_data = {
            "empty_threshold": opt_eth,
            "match_threshold": opt_mth,
            "relative_ratio": opt_rth
        }
        with open(THRESH_FILE, "w") as f:
            json.dump(thresh_data, f, indent=2)

        print(f"  Optimal Thresholds: empty={opt_eth}, match={opt_mth}, rel={opt_rth}")
        print("\n" + "=" * 65)
        print("              PHASE 1 BENCHMARK EVALUATION RESULTS")
        print("=" * 65)
        print(f"  Candidate Blocking Recall:          {blocking_recall * 100:.2f}%")
        print(f"  Macro F_0.5 (Train 37.5k entities): {best_score:.4f}")
        print(f"  Macro F_0.5 (Held-out Test 12.5k):  {val_heldout_f05:.4f}")
        print(f"  Macro F_0.5 (Full 50k Val Set):     {full_f05:.4f}")
        print(f"  Phase 1 Time:                       {int(time.time() - t0)}s")
        print("=" * 65)
        con.close()


    # ═════════════════════════════════════════════════════════════════════
    # PHASE 2: TEST SET PREDICTIONS & SUBMISSION PACKAGE (OPTION B)
    # ═════════════════════════════════════════════════════════════════════
    if args.mode in ["all", "test"]:
        if TEST_DIR is None:
            raise FileNotFoundError("Test dataset directory not found.")
        if not os.path.isfile(MODEL_FILE):
            raise FileNotFoundError(f"{MODEL_FILE} not found. Run with --mode train first.")

        print("\n>>> STARTING PHASE 2: GENERATING TEST SUBMISSION PACKAGE <<<\n")
        t_test_start = time.time()

        # Load trained model & thresholds
        bst = lgb.Booster(model_file=MODEL_FILE)
        if os.path.isfile(THRESH_FILE):
            with open(THRESH_FILE, "r") as f:
                th = json.load(f)
                opt_eth = th["empty_threshold"]
                opt_mth = th["match_threshold"]
                opt_rth = th["relative_ratio"]
        else:
            opt_eth, opt_mth, opt_rth = 0.65, 0.55, 0.80

        test_s1 = os.path.join(TEST_DIR, "test_source1.tsv")
        test_s2 = os.path.join(TEST_DIR, "test_source2.tsv")
        test_s3 = os.path.join(TEST_DIR, "test_source3.tsv")

        # Connect to a fresh DuckDB instance for test processing
        TEST_DB = "pipeline_test.duckdb"
        if os.path.exists(TEST_DB):
            try:
                os.remove(TEST_DB)
            except Exception:
                pass
        import shutil
        if os.path.exists("duckdb_temp"):
            try:
                shutil.rmtree("duckdb_temp")
            except Exception:
                pass
        os.makedirs("duckdb_temp", exist_ok=True)

        tcon = duckdb.connect(TEST_DB)
        tcon.execute("PRAGMA memory_limit='8GB';")
        tcon.execute("PRAGMA threads=4;")
        tcon.execute("PRAGMA temp_directory='duckdb_temp';")

        print("[1/5] Setting up DuckDB SQL macros & tables for test set...")
        tcon.execute(r"""
        CREATE OR REPLACE MACRO norm(raw) AS
          trim(regexp_replace(
            regexp_replace(
              translate(
                lower(COALESCE(CAST(raw AS VARCHAR),'')),
                'àáâãäåæçèéêëìíîïðñòóôõöùúûüýþÿ',
                'aaaaaaaceeeeiiiidnoooooouuuuyby'),
              '[^a-z0-9 ]',' ','g'),
            ' +',' ','g'));
        """)

        # Index Test Source 1
        t = time.time()
        print("\n[2/5] Indexing ~1.7M Test Source 1 entities...")
        strip_s1 = _strip("norm(s1.business_name)")
        tcon.execute(f"""
        CREATE TABLE test_s1 AS
        WITH base AS (
          SELECT
            s1.entity_id AS id, s1.country,
            {strip_s1} AS nm,
            norm(s1.business_name) AS raw_nm,
            norm(s1.business_address) AS ad
          FROM read_csv('{test_s1}', delim='\t', header=True) s1
        )
        SELECT *,
          array_to_string(list_sort(string_split(nm,' ')),' ') AS sn,
          array_to_string(string_split(nm,' ')[1:2],' ') AS f2,
          string_split(nm,' ')[1] AS f1
        FROM base;
        """)
        s1_cnt = tcon.execute("SELECT count(*) FROM test_s1").fetchone()[0]
        print(f"  {s1_cnt:,} Test Source 1 entities indexed [{int(time.time() - t)}s]")

        # Index Test Candidate Pool
        t = time.time()
        print("\n[3/5] Indexing ~10M Test Source 2/3 candidates...")
        has_aliases = os.path.isfile("aliases.parquet")
        strip_pool = _strip("COALESCE(a.tgt, norm(r.business_name))") if has_aliases else _strip("norm(r.business_name)")
        alias_join = "LEFT JOIN read_parquet('aliases.parquet') a ON r.business_name = a.src" if has_aliases else ""
        if has_aliases:
            print("  Applying mined aliases from aliases.parquet to test candidates...")

        tcon.execute(f"""
        CREATE TABLE test_pool AS
        WITH base AS (
          SELECT
            r.entity_id AS id, r.country,
            {strip_pool} AS nm,
            norm(r.business_name) AS raw_nm,
            norm(r.business_address) AS ad
          FROM (
            SELECT entity_id, country, business_name, business_address
            FROM read_csv('{test_s2}', delim='\t', header=True)
            UNION ALL
            SELECT entity_id, country, business_name, business_address
            FROM read_csv('{test_s3}', delim='\t', header=True)
          ) r
          {alias_join}
        )
        SELECT *,
          array_to_string(list_sort(string_split(nm,' ')),' ') AS sn,
          array_to_string(string_split(nm,' ')[1:2],' ') AS f2,
          string_split(nm,' ')[1] AS f1
        FROM base WHERE nm<>'';
        """)
        pool_cnt = tcon.execute("SELECT count(*) FROM test_pool").fetchone()[0]
        print(f"  {pool_cnt:,} Test candidates indexed [{int(time.time() - t)}s]")

        # Test Multi-Key Blocking (Country-Partitioned, Waterfall, Memory-Safe)
        t = time.time()
        TEST_TOP_K = 10
        print(f"\n[4/5] Multi-key blocking on test set (Country-Partitioned Waterfall, Top {TEST_TOP_K})...")

        tcon.execute("""
        CREATE TABLE test_top (
          sid VARCHAR,
          cid VARCHAR,
          bp INT,
          num_keys INT,
          ba INT,
          rn INT,
          cand_cnt INT
        );
        """)

        countries = [r[0] for r in tcon.execute("SELECT DISTINCT country FROM test_s1 ORDER BY country").fetchall()]
        print(f"  Test countries identified: {countries}")

        for ctry in countries:
            t_ctry = time.time()
            print(f"\n  ── Processing country: {ctry} ──")

            # 1. K1: Exact Name
            tcon.execute(f"""
            CREATE TEMP TABLE ctry_bc1 AS
            SELECT nm, count(*) AS n FROM test_pool
            WHERE country = '{ctry}' AND nm <> ''
            GROUP BY nm HAVING count(*) <= 200;

            CREATE TEMP TABLE ctry_c1 AS
            SELECT v.id AS sid, p.id AS cid, 1 AS pr, 0 AS ao
            FROM test_s1 v
            JOIN ctry_bc1 b ON v.nm = b.nm
            JOIN test_pool p ON p.country = '{ctry}' AND v.nm = p.nm
            WHERE v.country = '{ctry}' AND v.nm <> '';

            DROP TABLE ctry_bc1;
            """)
            n1 = tcon.execute("SELECT count(*) FROM ctry_c1").fetchone()[0]
            print(f"    K1 (Exact): {n1:,} pairs [{int(time.time() - t_ctry)}s]")

            # 2. K2: Sorted Tokens
            t_step = time.time()
            tcon.execute(f"""
            CREATE TEMP TABLE ctry_bc2 AS
            SELECT sn, count(*) AS n FROM test_pool
            WHERE country = '{ctry}' AND sn <> ''
            GROUP BY sn HAVING count(*) <= 200;

            CREATE TEMP TABLE ctry_c2 AS
            SELECT v.id AS sid, p.id AS cid, 2 AS pr, 0 AS ao
            FROM test_s1 v
            JOIN ctry_bc2 b ON v.sn = b.sn
            JOIN test_pool p ON p.country = '{ctry}' AND v.sn = p.sn
            WHERE v.country = '{ctry}' AND v.sn <> '';

            DROP TABLE ctry_bc2;
            """)
            n2 = tcon.execute("SELECT count(*) FROM ctry_c2").fetchone()[0]
            print(f"    K2 (Sorted): {n2:,} pairs [{int(time.time() - t_step)}s]")

            # Waterfall: Identify entities that have fewer than TEST_TOP_K candidates from K1 & K2
            t_step = time.time()
            tcon.execute(f"""
            CREATE TEMP TABLE ctry_k12_counts AS
            SELECT sid, count(DISTINCT cid) AS cnt
            FROM (SELECT sid, cid FROM ctry_c1 UNION ALL SELECT sid, cid FROM ctry_c2)
            GROUP BY sid;

            CREATE TEMP TABLE ctry_s1_need_more AS
            SELECT v.id, v.f2, v.f1, v.ad
            FROM test_s1 v
            LEFT JOIN ctry_k12_counts c ON v.id = c.sid
            WHERE v.country = '{ctry}' AND COALESCE(c.cnt, 0) < {TEST_TOP_K};
            """)
            n_need = tcon.execute("SELECT count(*) FROM ctry_s1_need_more").fetchone()[0]
            print(f"    Entities needing fallback K3/K4: {n_need:,} [{int(time.time() - t_step)}s]")

            # 3. K3: First 2 Words (Requires address word overlap >= 1)
            t_step = time.time()
            tcon.execute(f"""
            CREATE TEMP TABLE ctry_bc3 AS
            SELECT f2, count(*) AS n FROM test_pool
            WHERE country = '{ctry}' AND length(f2) >= 4
            GROUP BY f2 HAVING count(*) <= {F2_CAP};

            CREATE TEMP TABLE ctry_c3 AS
            SELECT v.id AS sid, p.id AS cid, 3 AS pr,
              len(list_intersect(string_split(v.ad, ' '), string_split(p.ad, ' '))) AS ao
            FROM ctry_s1_need_more v
            JOIN ctry_bc3 b ON v.f2 = b.f2
            JOIN test_pool p ON p.country = '{ctry}' AND v.f2 = p.f2
            WHERE v.f2 <> ''
              AND len(list_intersect(string_split(v.ad, ' '), string_split(p.ad, ' '))) >= 1;

            DROP TABLE ctry_bc3;
            """)
            n3 = tcon.execute("SELECT count(*) FROM ctry_c3").fetchone()[0]
            print(f"    K3 (First 2): {n3:,} pairs [{int(time.time() - t_step)}s]")

            # Waterfall: Entities still needing candidates after K1, K2, K3
            t_step = time.time()
            tcon.execute(f"""
            CREATE TEMP TABLE ctry_k123_counts AS
            SELECT sid, count(DISTINCT cid) AS cnt
            FROM (
              SELECT sid, cid FROM ctry_c1
              UNION ALL SELECT sid, cid FROM ctry_c2
              UNION ALL SELECT sid, cid FROM ctry_c3
            )
            GROUP BY sid;

            CREATE TEMP TABLE ctry_s1_need_k4 AS
            SELECT v.id, v.f1, v.ad
            FROM ctry_s1_need_more v
            LEFT JOIN ctry_k123_counts c ON v.id = c.sid
            WHERE COALESCE(c.cnt, 0) < {TEST_TOP_K} AND length(v.f1) >= 5;

            CREATE TEMP TABLE ctry_bc4 AS
            SELECT f1, count(*) AS n FROM test_pool
            WHERE country = '{ctry}' AND length(f1) >= 5
            GROUP BY f1 HAVING count(*) <= 50;

            CREATE TEMP TABLE ctry_c4 AS
            SELECT v.id AS sid, p.id AS cid, 4 AS pr,
              len(list_intersect(string_split(v.ad, ' '), string_split(p.ad, ' '))) AS ao
            FROM ctry_s1_need_k4 v
            JOIN ctry_bc4 b ON v.f1 = b.f1
            JOIN test_pool p ON p.country = '{ctry}' AND v.f1 = p.f1
            WHERE v.f1 <> ''
              AND len(list_intersect(string_split(v.ad, ' '), string_split(p.ad, ' '))) >= 1;

            DROP TABLE ctry_bc4;
            DROP TABLE ctry_s1_need_k4;
            DROP TABLE ctry_s1_need_more;
            DROP TABLE ctry_k12_counts;
            DROP TABLE ctry_k123_counts;
            """)
            n4 = tcon.execute("SELECT count(*) FROM ctry_c4").fetchone()[0]
            print(f"    K4 (First 1): {n4:,} pairs [{int(time.time() - t_step)}s]")

            # 5. Merge and Rank Top K for this country
            t_step = time.time()
            tcon.execute(f"""
            INSERT INTO test_top
            WITH merged AS (
              SELECT sid, cid, MIN(pr) AS bp, COUNT(*) AS num_keys, MAX(ao) AS ba
              FROM (
                SELECT * FROM ctry_c1
                UNION ALL SELECT * FROM ctry_c2
                UNION ALL SELECT * FROM ctry_c3
                UNION ALL SELECT * FROM ctry_c4
              )
              GROUP BY sid, cid
            ),
            ranked AS (
              SELECT sid, cid, bp, num_keys, ba,
                ROW_NUMBER() OVER(PARTITION BY sid ORDER BY bp ASC, ba DESC, cid ASC) AS rn,
                COUNT(*) OVER(PARTITION BY sid) AS cand_cnt
              FROM merged
            )
            SELECT sid, cid, bp, num_keys, ba, rn, cand_cnt
            FROM ranked
            WHERE rn <= {TEST_TOP_K};

            DROP TABLE ctry_c1;
            DROP TABLE ctry_c2;
            DROP TABLE ctry_c3;
            DROP TABLE ctry_c4;
            """)
            print(f"    Top {TEST_TOP_K} merged for {ctry} in {int(time.time() - t_ctry)}s")

        test_cand_pairs = tcon.execute("SELECT count(*) FROM test_top").fetchone()[0]
        print(f"\n  Total candidate pairs across all countries: {test_cand_pairs:,} [{int(time.time() - t)}s]")

        # Export output/candidate_pairs.tsv directly via DuckDB
        t = time.time()
        print("\n[5/5] Exporting candidate_pairs.tsv and scoring with LightGBM...")
        os.makedirs("output", exist_ok=True)
        tcon.execute("""
        CREATE TABLE test_candidate_strings AS
        SELECT
          s1.id AS source1_entity_id,
          COALESCE(string_agg(c.cid, ',' ORDER BY c.rn ASC), '') AS candidate_entity_ids
        FROM test_s1 s1
        LEFT JOIN test_top c ON s1.id = c.sid
        GROUP BY s1.id;

        COPY test_candidate_strings TO 'output/candidate_pairs.tsv' (HEADER TRUE, DELIMITER '\t', QUOTE '', NULLSTR '');
        DROP TABLE test_candidate_strings;
        """)
        print(f"  Wrote output/candidate_pairs.tsv [{int(time.time() - t)}s]")

        # Create indexed table with deterministic pair_id for chunked inference
        tcon.execute("""
        CREATE TABLE test_top_indexed AS
        SELECT row_number() OVER () AS pair_id, sid, cid, bp, num_keys, ba, rn, cand_cnt
        FROM test_top;

        DROP TABLE test_top;
        """)

        # Chunked Inference
        tcon.execute("CREATE TABLE test_scored (sid VARCHAR, cid VARCHAR, prob FLOAT);")
        CHUNK_SIZE = 500000
        n_chunks = (test_cand_pairs + CHUNK_SIZE - 1) // CHUNK_SIZE

        print(f"  Running LightGBM inference across {n_chunks} chunks ({CHUNK_SIZE:,} pairs/chunk)...")
        for chunk_idx in range(n_chunks):
            t_chk = time.time()
            start_id = chunk_idx * CHUNK_SIZE + 1
            end_id = (chunk_idx + 1) * CHUNK_SIZE
            chunk_df = tcon.execute(f"""
            SELECT
              t.pair_id, t.sid, t.cid, t.bp, t.num_keys, t.ba, t.rn, t.cand_cnt,
              v.nm AS s1_nm, v.raw_nm AS s1_raw_nm, v.sn AS s1_sn, v.f2 AS s1_f2, v.ad AS s1_ad,
              p.nm AS s23_nm, p.raw_nm AS s23_raw_nm, p.sn AS s23_sn, p.f2 AS s23_f2, p.ad AS s23_ad
            FROM test_top_indexed t
            JOIN test_s1 v ON t.sid = v.id
            JOIN test_pool p ON t.cid = p.id
            WHERE t.pair_id BETWEEN {start_id} AND {end_id}
            """).fetchdf()

            if len(chunk_df) == 0:
                continue

            X_chunk = extract_features(chunk_df)
            probs = bst.predict(X_chunk)
            scored_chunk = pd.DataFrame({
                'sid': chunk_df['sid'].values,
                'cid': chunk_df['cid'].values,
                'prob': probs.astype(np.float32)
            })
            tcon.register('chunk_scored_view', scored_chunk)
            tcon.execute("INSERT INTO test_scored SELECT * FROM chunk_scored_view")
            tcon.unregister('chunk_scored_view')
            print(f"    Chunk {chunk_idx + 1}/{n_chunks} scored ({len(chunk_df):,} pairs in {int(time.time() - t_chk)}s).")

        tcon.execute("DROP TABLE test_top_indexed;")

        # Apply Entity-Level Threshold Decision Rule
        print("  Applying optimal entity-level decision thresholds in DuckDB...")
        tcon.execute(f"""
        CREATE TABLE test_matches AS
        WITH entity_max AS (
          SELECT sid, MAX(prob) AS max_p
          FROM test_scored
          GROUP BY sid
        )
        SELECT s.sid, s.cid, s.prob
        FROM test_scored s
        JOIN entity_max m ON s.sid = m.sid
        WHERE m.max_p >= {opt_eth}
          AND s.prob >= {opt_mth}
          AND s.prob >= m.max_p * {opt_rth};

        CREATE TABLE test_matching_strings AS
        SELECT
          s1.id AS source1_entity_id,
          COALESCE(string_agg(m.cid, ',' ORDER BY m.prob DESC), '') AS matched_entity_ids
        FROM test_s1 s1
        LEFT JOIN test_matches m ON s1.id = m.sid
        GROUP BY s1.id;

        COPY test_matching_strings TO 'output/matching_results.tsv' (HEADER TRUE, DELIMITER '\t', QUOTE '', NULLSTR '');
        DROP TABLE test_matches;
        """)

        n_matched_rows = tcon.execute("SELECT count(*) FROM test_matching_strings WHERE matched_entity_ids <> ''").fetchone()[0]
        total_test_rows = tcon.execute("SELECT count(*) FROM test_matching_strings").fetchone()[0]
        print(f"  Wrote output/matching_results.tsv: {total_test_rows:,} total rows ({n_matched_rows:,} non-empty matches).")
        tcon.close()

        # Automatic Validation with utils/validate_submission.py
        print("\n" + "=" * 65)
        print("           VALIDATING SUBMISSION PACKAGE WITH VALIDATOR")
        print("=" * 65)
        validator_path = "utils/validate_submission.py"
        if os.path.isfile(validator_path):
            val_cmd = [
                sys.executable,
                validator_path,
                "--matching", "output/matching_results.tsv",
                "--candidate", "output/candidate_pairs.tsv",
                "--test-dir", TEST_DIR
            ]
            res = subprocess.run(val_cmd, capture_output=True, text=True)
            print(res.stdout)
            if res.stderr:
                print(res.stderr)
            if res.returncode == 0:
                print(">>> VERIFICATION COMPLETE: ALL SUBMISSION CHECKS PASSED (EXIT CODE 0)! <<<")
            else:
                print(f">>> VALIDATOR REPORTED ISSUES (EXIT CODE {res.returncode}) <<<")
        else:
            print(f"Validator script not found at {validator_path}. Skipping validator check.")

        print(f"\nTotal Test Phase Time: {int(time.time() - t_test_start)}s")
        print("=" * 65)


if __name__ == "__main__":
    main()
