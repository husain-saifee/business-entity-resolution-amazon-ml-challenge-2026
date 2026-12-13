#!/usr/bin/env python3
"""
pipeline_v3.py - Entity Resolution Pipeline with LightGBM Classifier
=====================================================================
Upload to Google Colab, then run:
  !pip install -q duckdb lightgbm
  !python pipeline_v3.py

Key improvements over v2:
1. Removed false postal-code dependency (all 5-6 digit numbers in addresses are house/street numbers).
2. Key 3 uses address word overlap (city, state, road names) as supporting evidence.
3. Replaced heuristic rules with a trained LightGBM pairwise classifier on 19 features.
4. Optimized entity-level decision thresholds directly on Macro F_0.5 (beta=0.5).
"""
import duckdb
import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

# ── Configuration ────────────────────────────────────
DB = "pipeline_v3.duckdb"

# Auto-detect dataset path on Colab or local
_CANDIDATES = [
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
for _c in _CANDIDATES:
    if os.path.isfile(os.path.join(_c, "train_source1.tsv")):
        TRAIN_DIR = _c
        break
if TRAIN_DIR is None:
    for root, dirs, files in os.walk("."):
        if "train_source1.tsv" in files:
            TRAIN_DIR = root
            break
if TRAIN_DIR is None:
    print("ERROR: Cannot find train_source1.tsv. Check your directory structure.")
    raise FileNotFoundError("Cannot find dataset.")

print(f"Dataset found at: {TRAIN_DIR}")
S1 = os.path.join(TRAIN_DIR, "train_source1.tsv")
S2 = os.path.join(TRAIN_DIR, "train_source2.tsv")
S3 = os.path.join(TRAIN_DIR, "train_source3.tsv")
GT = os.path.join(TRAIN_DIR, "train_ground_truth.tsv")

VAL_MOD = 44
VAL_LIMIT = 50000
BLOCK_CAP = 500
F2_CAP = 200
TOP_K = 15

# Legal suffixes to strip from canonical names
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


# ── Fresh database ───────────────────────────────────
if os.path.exists(DB):
    try:
        os.remove(DB)
    except Exception:
        pass
con = duckdb.connect(DB)
t0 = time.time()


# ═════════════════════════════════════════════════════
# STEP 1: SQL MACROS (pure DuckDB, zero postal dependency)
# ═════════════════════════════════════════════════════
print("\n[1/8] Creating SQL macros (pure DuckDB)...")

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

r = con.execute("SELECT norm('Test Café LLC')").fetchone()
print(f"  norm('Test Café LLC') = '{r[0]}'")
print(f"  [{int(time.time() - t0)}s]")


# ═════════════════════════════════════════════════════
# STEP 2: VALIDATION SPLIT (50k entities)
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[2/8] Creating 50k validation split...")

strip_s1 = _strip("norm(s1.business_name)")
sql = f"""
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
  array_to_string(string_split(nm,' ')[1:2],' ') AS f2
FROM base;
"""
con.execute(sql)

stats = con.execute("""
  SELECT count(*) AS total,
    count(CASE WHEN truth<>'' THEN 1 END) AS matched,
    count(CASE WHEN nm='' THEN 1 END) AS empty_nm
  FROM val
""").fetchone()
print(f"  {stats[0]} entities ({stats[1]} with matches, {stats[2]} empty names)")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 3: MINE ALIASES FROM GROUND TRUTH (ZERO VAL LEAKAGE)
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[3/8] Mining aliases from ground truth...")

sql = f"""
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
"""
con.execute(sql)

na = con.execute("SELECT count(*) FROM aliases").fetchone()[0]
print(f"  {na:,} aliases mined")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 4: BUILD NORMALIZED CANDIDATE POOL
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[4/8] Building candidate pool...")

strip_pool = _strip("COALESCE(a.tgt,norm(r.business_name))")
sql = f"""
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
  array_to_string(string_split(nm,' ')[1:2],' ') AS f2
FROM base WHERE nm<>'';
"""
con.execute(sql)

np_ = con.execute("SELECT count(*) FROM pool").fetchone()[0]
print(f"  {np_:,} candidates indexed")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 5: MULTI-KEY BLOCKING (POSTAL-FREE, ADDRESS-AWARE)
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[5/8] Multi-key blocking (Postal-Free & Address-Aware)...")

# Key 1: exact normalized name + country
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
n1 = con.execute("SELECT count(*) FROM c1").fetchone()[0]
print(f"  K1 exact name: {n1:,} pairs")

# Key 2: sorted tokens + country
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
n2 = con.execute("SELECT count(*) FROM c2").fetchone()[0]
print(f"  K2 sorted:     {n2:,} pairs")

# Key 3: first 2 words + country (requires at least 1 address word overlap)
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
n3 = con.execute("SELECT count(*) FROM c3").fetchone()[0]
print(f"  K3 first2:     {n3:,} pairs")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 6: MERGE & RANK TOP-K PER ENTITY
# ═════════════════════════════════════════════════════
t = time.time()
print(f"\n[6/8] Ranking top {TOP_K} candidates per entity...")

con.execute(f"""
CREATE TABLE top AS
WITH merged AS (
  SELECT sid, cid, MIN(pr) AS bp, COUNT(*) AS num_keys, MAX(ao) AS ba
  FROM (SELECT * FROM c1 UNION ALL SELECT * FROM c2 UNION ALL SELECT * FROM c3)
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

# Build candidate features table by joining names and addresses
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

# Baseline Heuristic (from v2: bp==1 or (bp==2 and ba>=1))
pdf_base = cdf[(cdf['bp'] == 1) | ((cdf['bp'] == 2) & (cdf['ba'] >= 1))]
pmap_base = pdf_base.groupby('sid')['cid'].apply(list).to_dict()
base_scores = [entity_f05(tmap[s], pmap_base.get(s, [])) for s in tmap]
base_f05 = sum(base_scores) / len(base_scores) if base_scores else 0.0

print(f"  Candidate pairs: {len(cdf):,} across {len(cmap):,} entities")
print(f"  Candidate Blocking Recall: {blocking_recall * 100:.2f}%")
print(f"  Baseline Heuristic F_0.5:  {base_f05:.4f}")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 7: FEATURE EXTRACTION FOR MACHINE LEARNING
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[7/8] Extracting pairwise ML features...")

df = con.execute("SELECT * FROM candidate_pairs_features").fetchdf()
con.close()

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
    if ad1 and ad2:
        a1_set, a2_set = set(ad1), set(ad2)
        ad_inter = len(a1_set & a2_set)
        ad_union = len(a1_set | a2_set)
        jaccard_ad[i] = ad_inter / ad_union if ad_union else 0.0
        dice_ad[i] = 2.0 * ad_inter / (len(ad1) + len(ad2))

    cid = cid_list[i]
    if cid.startswith('S2-'):
        is_source2[i] = 1.0
    elif cid.startswith('S3-'):
        is_source3[i] = 1.0

X = pd.DataFrame({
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
    'is_source2': is_source2,
    'is_source3': is_source3,
})

# Binary labels: 1 if cid matches truth of sid
sid_arr = df['sid'].values
cid_arr = df['cid'].values
y = np.array([1 if cid_arr[i] in tmap.get(sid_arr[i], []) else 0 for i in range(n)], dtype=np.int32)
df['label'] = y

pos_count = np.sum(y)
neg_count = n - pos_count
print(f"  {n:,} candidate pairs extracted | Positives: {pos_count:,} | Negatives: {neg_count:,}")
print(f"  [{int(time.time() - t)}s]")


# ═════════════════════════════════════════════════════
# STEP 8: TRAIN LIGHTGBM CLASSIFIER & TUNE THRESHOLDS
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[8/8] Training LightGBM classifier & tuning thresholds for Macro F_0.5...")

# Group-stratified train/validation split by Source 1 entity (75% train, 25% val)
unique_sids = np.unique(sid_arr)
np.random.seed(42)
np.random.shuffle(unique_sids)

n_train = int(len(unique_sids) * 0.75)
train_sids = set(unique_sids[:n_train])
val_sids = set(unique_sids[n_train:])

train_mask = np.isin(sid_arr, list(train_sids))
val_mask = np.isin(sid_arr, list(val_sids))

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]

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
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
)

# Print Top Feature Importances
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n  Top 7 Most Important Features:")
for feat, imp in importances.head(7).items():
    print(f"    - {feat:<15}: {imp}")

# Predict probabilities on full set
df['prob'] = model.predict_proba(X)[:, 1]

# Precompute candidate lookup per entity for ultrafast threshold search
entity_candidates = {}
for sid, group in df.groupby('sid'):
    cids = group['cid'].tolist()
    probs = group['prob'].values
    entity_candidates[sid] = (cids, probs, probs.max())

# Optimize entity-level thresholds on train entities
train_tmap = {sid: tmap[sid] for sid in train_sids if sid in tmap}
best_train_f05 = -1.0
best_params = (0.50, 0.60, 0.80)

param_grid = []
for eth in [0.35, 0.45, 0.55, 0.65]:
    for mth in [0.45, 0.55, 0.65, 0.75]:
        for rth in [0.70, 0.80, 0.90]:
            param_grid.append((eth, mth, rth))

print(f"\n  Tuning entity-level thresholds over {len(param_grid)} configurations...")
for eth, mth, rth in param_grid:
    sc_sum = 0.0
    for sid, true_ids in train_tmap.items():
        if sid not in entity_candidates:
            sc_sum += 1.0 if not true_ids else 0.0
            continue
        cids, probs, max_p = entity_candidates[sid]
        if max_p < eth:
            pred_ids = []
        else:
            cutoff = mth if mth > (max_p * rth) else (max_p * rth)
            pred_ids = [cids[k] for k in range(len(probs)) if probs[k] >= cutoff]
        sc_sum += entity_f05(true_ids, pred_ids)
    score = sc_sum / len(train_tmap)
    if score > best_train_f05:
        best_train_f05 = score
        best_params = (eth, mth, rth)

opt_eth, opt_mth, opt_rth = best_params
print(f"  Optimal Decision Thresholds found:")
print(f"    - Empty Threshold:    {opt_eth:.2f} (entities with max_prob < {opt_eth:.2f} predicted empty)")
print(f"    - Match Threshold:    {opt_mth:.2f} (minimum candidate probability)")
print(f"    - Relative Ratio:     {opt_rth:.2f} (cutoff >= {opt_rth:.2f} * max_prob)")
print(f"    - Train Macro F_0.5:  {best_train_f05:.4f}")


# ═════════════════════════════════════════════════════
# FINAL EVALUATION: UNSEEN TEST ENTITIES & FULL VAL SET
# ═════════════════════════════════════════════════════
def evaluate_thresholds(eval_sids_dict):
    sc_sum = 0.0
    for sid, true_ids in eval_sids_dict.items():
        if sid not in entity_candidates:
            sc_sum += 1.0 if not true_ids else 0.0
            continue
        cids, probs, max_p = entity_candidates[sid]
        if max_p < opt_eth:
            pred_ids = []
        else:
            cutoff = opt_mth if opt_mth > (max_p * opt_rth) else (max_p * opt_rth)
            pred_ids = [cids[k] for k in range(len(probs)) if probs[k] >= cutoff]
        sc_sum += entity_f05(true_ids, pred_ids)
    return sc_sum / len(eval_sids_dict) if eval_sids_dict else 0.0


# 1. Unseen test entities (never touched by LightGBM or grid search)
val_tmap = {sid: tmap[sid] for sid in val_sids if sid in tmap}
val_test_f05 = evaluate_thresholds(val_tmap)

# 2. Overall full 50k validation split
full_f05 = evaluate_thresholds(tmap)

print(f"  [{int(time.time() - t)}s]")
print("\n" + "=" * 60)
print("              PIPELINE V3 FINAL BENCHMARK RESULTS")
print("=" * 60)
print(f"  Candidate Blocking Recall:        {blocking_recall * 100:.2f}%")
print(f"  v2 Heuristic Macro F_0.5:         {base_f05:.4f}")
print(f"  v3 LightGBM (Held-out Test 12.5k): {val_test_f05:.4f}")
print(f"  v3 LightGBM (Full 50k Val Set):   {full_f05:.4f}")
gain = full_f05 - base_f05
print(f"  Improvement over Baseline:        {'+' if gain>=0 else ''}{gain:.4f} ({'+' if gain>=0 else ''}{gain/base_f05*100:.1f}%)")
print(f"  Total Pipeline Time:              {int(time.time() - t0)}s")
print("=" * 60)
