#!/usr/bin/env python3
"""
pipeline_v2.py - Entity Resolution Pipeline (Validation Baseline)
Upload to Google Colab, then run:  !python pipeline_v2.py
Requires: pip install duckdb
"""
import duckdb
import os
import time

# ── Configuration ────────────────────────────────────
DB = "pipeline_v2.duckdb"

# Auto-detect dataset path
_CANDIDATES = [
    "dataset/train",
    "student_resource/student_resource_main/dataset/train",
    "student_resource_main/dataset/train",
    "student_resource/dataset/train",
    "student_resource/student_resource/dataset/train",
    "../dataset/train",
    "../student_resource_main/dataset/train",
]
TRAIN_DIR = None
for _c in _CANDIDATES:
    if os.path.isfile(os.path.join(_c, "train_source1.tsv")):
        TRAIN_DIR = _c
        break
if TRAIN_DIR is None:
    # Last resort: search recursively
    for root, dirs, files in os.walk("."):
        if "train_source1.tsv" in files:
            TRAIN_DIR = root
            break
if TRAIN_DIR is None:
    print("ERROR: Cannot find train_source1.tsv. Contents of current dir:")
    os.system("find . -name '*.tsv' | head -20")
    raise FileNotFoundError("Cannot find dataset. Check your directory structure.")

print(f"Dataset found at: {TRAIN_DIR}")
S1 = os.path.join(TRAIN_DIR, "train_source1.tsv")
S2 = os.path.join(TRAIN_DIR, "train_source2.tsv")
S3 = os.path.join(TRAIN_DIR, "train_source3.tsv")
GT = os.path.join(TRAIN_DIR, "train_ground_truth.tsv")
VAL_MOD = 44
VAL_LIMIT = 50000
BLOCK_CAP = 500
F2_CAP = 200
TOP_K = 12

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


# ── Fresh database ───────────────────────────────────
if os.path.exists(DB):
    os.remove(DB)
con = duckdb.connect(DB)
t0 = time.time()


# ═════════════════════════════════════════════════════
# STEP 1: SQL MACROS (pure DuckDB, zero Python UDFs)
# ═════════════════════════════════════════════════════
print("[1/7] Creating SQL macros...")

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

CREATE OR REPLACE MACRO postal(raw) AS
  COALESCE(regexp_extract(
    COALESCE(CAST(raw AS VARCHAR),''),
    '([0-9]{5,6})',1),'');
""")

r = con.execute("SELECT norm('Test Cafe LLC'), postal('Addr 560001 City')").fetchone()
print("  norm('Test Cafe LLC')       = '" + str(r[0]) + "'")
print("  postal('Addr 560001 City')  = '" + str(r[1]) + "'")
print("  [" + str(int(time.time() - t0)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 2: VALIDATION SPLIT
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[2/7] Creating 50k validation split...")

strip_s1 = _strip("norm(s1.business_name)")
sql = """
CREATE TABLE val AS
WITH base AS (
  SELECT
    s1.entity_id AS id, s1.country,
    """ + strip_s1 + """ AS nm,
    postal(s1.business_address) AS pc,
    norm(s1.business_address) AS ad,
    COALESCE(gt.matched_entity_ids,'') AS truth
  FROM read_csv('""" + S1 + """',delim='\t',header=True) s1
  LEFT JOIN read_csv('""" + GT + """',delim='\t',header=True) gt
    ON s1.entity_id=gt.source1_entity_id
  WHERE hash(s1.entity_id)%""" + str(VAL_MOD) + """=0
  LIMIT """ + str(VAL_LIMIT) + """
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
print("  " + str(stats[0]) + " entities (" + str(stats[1]) + " with matches, " + str(stats[2]) + " empty names)")
print("  [" + str(int(time.time() - t)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 3: MINE ALIASES FROM GROUND TRUTH
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[3/7] Mining aliases...")

sql = """
CREATE TABLE aliases AS
WITH pairs AS (
  SELECT source1_entity_id AS sid,
         unnest(string_split(matched_entity_ids,',')) AS cid
  FROM read_csv('""" + GT + """',delim='\t',header=True)
  WHERE matched_entity_ids<>''
    AND source1_entity_id NOT IN (SELECT id FROM val)
),
s23 AS (
  SELECT entity_id,business_name FROM read_csv('""" + S2 + """',delim='\t',header=True)
  UNION ALL
  SELECT entity_id,business_name FROM read_csv('""" + S3 + """',delim='\t',header=True)
),
agg AS (
  SELECT s23.business_name AS src, norm(s1.business_name) AS tgt, count(*) AS n
  FROM pairs p
  JOIN read_csv('""" + S1 + """',delim='\t',header=True) s1 ON p.sid=s1.entity_id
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
print("  " + str(na) + " aliases mined")
print("  [" + str(int(time.time() - t)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 4: BUILD NORMALIZED CANDIDATE POOL
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[4/7] Building candidate pool (this may take a few minutes)...")

strip_pool = _strip("COALESCE(a.tgt,norm(r.business_name))")
sql = """
CREATE TABLE pool AS
WITH base AS (
  SELECT
    r.entity_id AS id, r.country,
    """ + strip_pool + """ AS nm,
    postal(r.business_address) AS pc,
    norm(r.business_address) AS ad
  FROM (
    SELECT entity_id,country,business_name,business_address
    FROM read_csv('""" + S2 + """',delim='\t',header=True)
    UNION ALL
    SELECT entity_id,country,business_name,business_address
    FROM read_csv('""" + S3 + """',delim='\t',header=True)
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
print("  " + str(np_) + " candidates indexed")
print("  [" + str(int(time.time() - t)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 5: MULTI-KEY BLOCKING
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[5/7] Multi-key blocking...")

# Key 1: exact normalized name + country
con.execute("""
CREATE TABLE bc1 AS
SELECT country,nm,count(*) AS n FROM pool
WHERE nm<>'' GROUP BY country,nm HAVING count(*)<=""" + str(BLOCK_CAP) + """;

CREATE TABLE c1 AS
SELECT v.id AS sid, p.id AS cid,
  CASE WHEN v.pc<>'' AND v.pc=p.pc THEN 1 ELSE 2 END AS pr,
  CASE WHEN v.ad='' OR p.ad='' THEN 0
       ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
  END AS ao
FROM val v
JOIN bc1 b ON v.country=b.country AND v.nm=b.nm
JOIN pool p ON v.country=p.country AND v.nm=p.nm
WHERE v.nm<>'';
""")
n1 = con.execute("SELECT count(*) FROM c1").fetchone()[0]
print("  K1 exact name: " + "{:,}".format(n1) + " pairs")

# Key 2: sorted tokens + country
con.execute("""
CREATE TABLE bc2 AS
SELECT country,sn,count(*) AS n FROM pool
WHERE sn<>'' GROUP BY country,sn HAVING count(*)<=""" + str(BLOCK_CAP) + """;

CREATE TABLE c2 AS
SELECT v.id AS sid, p.id AS cid, 3 AS pr,
  CASE WHEN v.ad='' OR p.ad='' THEN 0
       ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
  END AS ao
FROM val v
JOIN bc2 b ON v.country=b.country AND v.sn=b.sn
JOIN pool p ON v.country=p.country AND v.sn=p.sn
WHERE v.sn<>'';
""")
n2 = con.execute("SELECT count(*) FROM c2").fetchone()[0]
print("  K2 sorted:     " + "{:,}".format(n2) + " pairs")

# Key 3: first 2 words + country (needs postal or address overlap)
con.execute("""
CREATE TABLE bc3 AS
SELECT country,f2,count(*) AS n FROM pool
WHERE length(f2)>=4 GROUP BY country,f2 HAVING count(*)<=""" + str(F2_CAP) + """;

CREATE TABLE c3 AS
SELECT v.id AS sid, p.id AS cid, 4 AS pr,
  CASE WHEN v.ad='' OR p.ad='' THEN 0
       ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
  END AS ao
FROM val v
JOIN bc3 b ON v.country=b.country AND v.f2=b.f2
JOIN pool p ON v.country=p.country AND v.f2=p.f2
WHERE v.f2<>''
  AND ((v.pc<>'' AND v.pc=p.pc)
    OR (CASE WHEN v.ad='' OR p.ad='' THEN 0
             ELSE len(list_intersect(string_split(v.ad,' '),string_split(p.ad,' ')))
        END)>=1);
""")
n3 = con.execute("SELECT count(*) FROM c3").fetchone()[0]
print("  K3 first2:     " + "{:,}".format(n3) + " pairs")
print("  [" + str(int(time.time() - t)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 6: MERGE & RANK TOP-K
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[6/7] Ranking top " + str(TOP_K) + " per entity...")

con.execute("""
CREATE TABLE top AS
WITH merged AS (
  SELECT sid,cid,MIN(pr) AS bp,MAX(ao) AS ba
  FROM (SELECT * FROM c1 UNION ALL SELECT * FROM c2 UNION ALL SELECT * FROM c3)
  GROUP BY sid,cid
)
SELECT sid,cid,bp,ba FROM (
  SELECT *,ROW_NUMBER() OVER(PARTITION BY sid ORDER BY bp,ba DESC,cid) AS rn
  FROM merged
) WHERE rn<=""" + str(TOP_K) + """;
""")

nt = con.execute("SELECT count(*) FROM top").fetchone()[0]
ns1 = con.execute("SELECT count(DISTINCT sid) FROM top").fetchone()[0]
print("  " + "{:,}".format(nt) + " pairs across " + "{:,}".format(ns1) + " entities")
print("  [" + str(int(time.time() - t)) + "s]")


# ═════════════════════════════════════════════════════
# STEP 7: EVALUATE
# ═════════════════════════════════════════════════════
t = time.time()
print("\n[7/7] Evaluating...")

vdf = con.execute("SELECT id,truth FROM val").fetchdf()
cdf = con.execute("SELECT sid,cid,bp,ba FROM top").fetchdf()

# Build truth map
tmap = {}
for _, row in vdf.iterrows():
    tmap[row['id']] = [m.strip() for m in row['truth'].split(',') if m.strip()]

# Candidate recall
cmap = cdf.groupby('sid')['cid'].apply(list).to_dict()
total_true = sum(len(v) for v in tmap.values())
found = sum(len(set(v) & set(cmap.get(k, []))) for k, v in tmap.items() if v)
recall = found / total_true if total_true else 0

# Predictions: priority 1 OR (priority 2 with address overlap >= 1)
pdf = cdf[(cdf['bp'] == 1) | ((cdf['bp'] == 2) & (cdf['ba'] >= 1))]
pmap = pdf.groupby('sid')['cid'].apply(list).to_dict()


def f05(t_ids, p_ids):
    t_set = set(t_ids) if t_ids else set()
    p_set = set(p_ids) if p_ids else set()
    if not t_set:
        return 1.0 if not p_set else 0.0
    if not p_set:
        return 0.0
    tp = len(t_set & p_set)
    if not tp:
        return 0.0
    prec = tp / len(p_set)
    rec = tp / len(t_set)
    return 1.25 * prec * rec / (0.25 * prec + rec)


scores = [f05(tmap[s], pmap.get(s, [])) for s in tmap]
macro = sum(scores) / len(scores) if scores else 0

print("")
print("=" * 55)
print("  Candidate Blocking Recall:  " + "{:.2f}".format(recall * 100) + "%")
print("  Macro F_0.5 (heuristic):    " + "{:.4f}".format(macro))
print("  Total Time:                 " + str(int(time.time() - t0)) + "s")
print("=" * 55)
print("  (Previous: recall 36.64%, F0.5 0.0857)")

con.close()
