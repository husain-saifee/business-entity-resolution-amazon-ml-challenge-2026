const STAGES = [
  {
    id: "v1",
    label: "v1",
    title: "Day 1 Baseline: Exact Normalized Name + Postal Regex",
    recall: 36.64,
    f05: 0.0857,
    heldout: "—",
    runtime: "Exploratory",
    summary:
      "Evaluated on 50,000 Source 1 validation entities. Candidates were blocked by exact normalized name + country (block cap 50) and promoted to match only when 5–6 digit postal regexes agreed.",
    bullets: [
      "Top-10 candidate cap yielded 36.64% blocking recall ceiling.",
      "Heuristic postal matching severely under-predicted: Macro F0.5 = 0.0857.",
      "Exposed major recall holes for non-Latin scripts and missing ZIP codes."
    ]
  },
  {
    id: "v1a",
    label: "v1.5",
    title: "Alias Mining + Sorted Tokens + Phonetic Fallback",
    recall: 41.61,
    f05: 0.0902,
    heldout: "—",
    runtime: "Exploratory",
    summary:
      "Mined 152,457 native-to-English aliases from non-validation ground truth and added sorted-token and consonant-phonetic keys (Top-12 cap).",
    bullets: [
      "Blocking recall rose from 36.64% to 41.61% (+4.97 pts).",
      "Still gated final decisions on Priority-1 postal matches, capping F0.5 at 0.0902.",
      "Triggered the 100,729 missed-pair diagnostic audit that uncovered the postal bug."
    ]
  },
  {
    id: "v2",
    label: "v2",
    title: "Pure DuckDB SQL Macros & Multi-Key Blocking",
    recall: 60.70,
    f05: 0.5140,
    heldout: "—",
    runtime: "521s",
    summary:
      "Eliminated slow Python UDFs in favor of vectorized DuckDB SQL normalization macros, mining 132,348 aliases across 10,048,085 indexed candidates.",
    bullets: [
      "Generated 1.69M exact, 1.68M sorted, and 521k first-2 token pairs in 76s.",
      "327,697 merged Top-12 candidates raised blocking recall to 60.70%.",
      "Heuristic Macro F0.5 jumped nearly 6x from 0.0857 to 0.5140."
    ]
  },
  {
    id: "v3",
    label: "v3",
    title: "Postal-Free Address-Aware LightGBM Classifier",
    recall: 61.05,
    f05: 0.7281,
    heldout: "0.7249",
    runtime: "1,242s",
    summary:
      "Replaced brittle postal rules with address-word overlap, increased candidate cap to Top-15 (370,273 pairs), and trained a LightGBM binary classifier on 19 signals.",
    bullets: [
      "105,332 positives vs. 264,941 negatives across 47,855 matched validation entities.",
      "Added 3-threshold entity optimizer (empty=0.65, match=0.55, rel=0.80).",
      "Held-out 12.5k Macro F0.5 hit 0.7249 and full 50k hit 0.7037 (+50.4% over heuristic)."
    ]
  },
  {
    id: "v4",
    label: "v4",
    title: "4-Key Waterfall + 22-Signal LightGBM + Full Test Submission",
    recall: 65.05,
    f05: 0.7805,
    heldout: "0.7729",
    runtime: "1,270s val · 1,664s test",
    summary:
      "Added Key-4 first-word blocking (481,982 val pairs, 112,236 positives), expanded to 22 pairwise signals, and built a country-partitioned waterfall for 1,732,544 test entities.",
    bullets: [
      "Achieved 65.05% blocking recall, 0.7805 train / 0.7729 held-out (~78%), and 0.7559 full 50k Macro F0.5.",
      "Scored 11,261,869 test pairs in 23 streaming chunks using tuned thresholds (0.45 / 0.45 / 0.70).",
      "Exported and validated 1,732,544 submission rows via validate_submission.py."
    ]
  }
];

const WATERFALL_DATA = [
  {
    country: "France",
    k1: "2,318,732",
    k2: "2,639,982",
    fallback: "210,111",
    k3: "1,563,803",
    k4: "475,155",
    time: "54s",
    note: "Moderate exact-name density; 210k entities fell through to K3/K4 prefix matching."
  },
  {
    country: "India",
    k1: "36,414,147",
    k2: "36,503,144",
    fallback: "512,842",
    k3: "2,612,576",
    k4: "990,854",
    time: "270s",
    note: "Highest collision density (36.4M+ K1 pairs); country isolation + 8 GB DuckDB disk spill prevented OOM."
  },
  {
    country: "US",
    k1: "7,045,216",
    k2: "7,299,645",
    fallback: "561,579",
    k3: "2,359,670",
    k4: "469,741",
    time: "108s",
    note: "Highest fallback entity count (561k) due to varied LLC/Corp naming variations and DBAs."
  }
];

const SCENARIOS = [
  {
    name: "Multi-Source Retail Chain (Source 2 + Source 3 Matches)",
    note: "True matches typically cluster near top probability; relative ratio filters weak tail noise.",
    candidates: [
      { id: "S2-84102", label: "Exact norm + 3 addr tokens", prob: 0.88 },
      { id: "S3-19044", label: "Alias norm + 2 addr tokens", prob: 0.67 },
      { id: "S2-55109", label: "First-2 prefix only", prob: 0.48 },
      { id: "S3-77210", label: "First-1 fallback", prob: 0.21 }
    ]
  },
  {
    name: "True Singleton Entity (No Registry Match)",
    note: "Macro F0.5 scores 1.0 for empty prediction on true singletons and 0.0 for any false positive.",
    candidates: [
      { id: "S2-31004", label: "Shared first word, 0 addr overlap", prob: 0.41 },
      { id: "S3-90211", label: "Weak token overlap", prob: 0.28 }
    ]
  },
  {
    name: "Ambiguous Branch Candidate Pair",
    note: "Relative cutoff (max_prob * rel) protects precision when one candidate clearly dominates.",
    candidates: [
      { id: "S2-66120", label: "Exact name + city match", prob: 0.78 },
      { id: "S2-66121", label: "Same name, different branch road", prob: 0.50 }
    ]
  }
];

const FEATURES = [
  { name: "bp", cat: "blocking", desc: "Best (lowest) blocking key priority rank (1=Exact, 2=Sorted, 3=First-2, 4=First-1)." },
  { name: "num_keys", cat: "blocking", desc: "Number of independent blocking keys (1–4) that retrieved this pair." },
  { name: "ba", cat: "blocking", desc: "Maximum shared address token count observed during blocking." },
  { name: "rn", cat: "blocking", desc: "Deterministic candidate rank within the Source 1 entity's block." },
  { name: "cand_cnt", cat: "blocking", desc: "Total candidate count retrieved for the Source 1 entity before capping." },
  { name: "exact_nm", cat: "name", desc: "1.0 if normalized, suffix-stripped business names match exactly." },
  { name: "exact_raw", cat: "name", desc: "1.0 if pre-suffix normalized business names match verbatim." },
  { name: "exact_sn", cat: "name", desc: "1.0 if alphabetically sorted token strings match (word-order invariance)." },
  { name: "exact_f2", cat: "name", desc: "1.0 if the first two normalized tokens match identically." },
  { name: "f1_match", cat: "name", desc: "1.0 if the leading normalized token matches across records." },
  { name: "len_diff_nm", cat: "name", desc: "Absolute character-length difference between normalized business names." },
  { name: "token_diff_nm", cat: "name", desc: "Absolute token-count difference between normalized business names." },
  { name: "jaccard_nm", cat: "name", desc: "Token-set Jaccard similarity |A ∩ B| / |A ∪ B| on business names." },
  { name: "dice_nm", cat: "name", desc: "Sørensen–Dice token similarity 2|A ∩ B| / (|A| + |B|) on business names." },
  { name: "contain_nm", cat: "name", desc: "Token containment |A ∩ B| / min(|A|, |B|) catching truncated DBA names." },
  { name: "jaccard_ad", cat: "address", desc: "Token-set Jaccard similarity across normalized business addresses." },
  { name: "dice_ad", cat: "address", desc: "Sørensen–Dice token similarity across normalized business addresses." },
  { name: "contain_ad", cat: "address", desc: "Address token containment against the shorter address string." },
  { name: "ad_words_s1", cat: "address", desc: "Normalized token count in Source 1 business address." },
  { name: "ad_words_s23", cat: "address", desc: "Normalized token count in Source 2/3 candidate business address." },
  { name: "is_source2", cat: "source", desc: "1.0 when candidate entity originates from Source 2 (S2- prefix)." },
  { name: "is_source3", cat: "source", desc: "1.0 when candidate entity originates from Source 3 (S3- prefix)." }
];

const IMPORTANCES = [
  { name: "cand_cnt", splits: 1016 },
  { name: "jaccard_ad", splits: 844 },
  { name: "dice_ad", splits: 814 },
  { name: "ba", splits: 733 },
  { name: "is_source2", splits: 523 },
  { name: "len_diff_nm", splits: 494 },
  { name: "rn", splits: 454 }
];

function renderStage(stageId) {
  const stage = STAGES.find((s) => s.id === stageId) || STAGES[STAGES.length - 1];
  const panel = document.getElementById("stage-panel");
  panel.setAttribute("aria-labelledby", `tab-${stage.id}`);
  panel.innerHTML = `
    <h3>${stage.title}</h3>
    <p>${stage.summary}</p>
    <div class="stage-metrics-row">
      <div class="stage-stat">
        <span>Blocking Recall</span>
        <strong class="highlight-amber">${stage.recall.toFixed(2)}%</strong>
      </div>
      <div class="stage-stat">
        <span>Train / Eval F<sub>0.5</sub></span>
        <strong class="highlight-teal">${stage.f05.toFixed(4)}</strong>
      </div>
      <div class="stage-stat">
        <span>${stage.heldout === "—" ? "Runtime" : "Held-Out 12.5k"}</span>
        <strong>${stage.heldout === "—" ? stage.runtime : stage.heldout}</strong>
      </div>
    </div>
    <ul class="stage-bullets">
      ${stage.bullets.map((b) => `<li>${b}</li>`).join("")}
    </ul>
  `;

  document.querySelectorAll(".stage-tab").forEach((btn) => {
    const active = btn.dataset.stage === stage.id;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  renderProgressionChart(stage.id);
}

function renderProgressionChart(activeId) {
  const container = document.getElementById("progression-chart");
  const w = 520;
  const h = 300;
  const padL = 44;
  const padR = 20;
  const padT = 20;
  const padB = 42;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;
  const groupW = chartW / STAGES.length;

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const y = padT + chartH * (1 - t);
    return `
      <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(226,232,240,0.09)" stroke-dasharray="3,3" />
      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#9fb0c3" font-size="10" font-family="IBM Plex Mono, monospace">${t.toFixed(2)}</text>
    `;
  }).join("");

  const bars = STAGES.map((s, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const fH = s.f05 * chartH;
    const rH = (s.recall / 100) * chartH;
    const isActive = s.id === activeId;
    const opacity = isActive ? "1" : "0.62";
    const barW = 20;
    return `
      <g opacity="${opacity}">
        ${isActive ? `<rect x="${cx - 28}" y="${padT - 4}" width="56" height="${chartH + 8}" rx="6" fill="rgba(45,212,191,0.06)" stroke="rgba(45,212,191,0.3)" />` : ""}
        <rect x="${cx - barW - 2}" y="${padT + chartH - fH}" width="${barW}" height="${fH}" rx="4" fill="#2dd4bf" />
        <rect x="${cx + 2}" y="${padT + chartH - rH}" width="${barW}" height="${rH}" rx="4" fill="#f59e0b" />
        <text x="${cx - barW / 2 - 2}" y="${padT + chartH - fH - 6}" text-anchor="middle" fill="#2dd4bf" font-size="10" font-family="IBM Plex Mono, monospace">${s.f05.toFixed(2)}</text>
        <text x="${cx + barW / 2 + 2}" y="${padT + chartH - rH - 6}" text-anchor="middle" fill="#f59e0b" font-size="10" font-family="IBM Plex Mono, monospace">${Math.round(s.recall)}%</text>
        <text x="${cx}" y="${h - 14}" text-anchor="middle" fill="${isActive ? "#edf2f7" : "#9fb0c3"}" font-size="12" font-weight="${isActive ? "600" : "400"}" font-family="IBM Plex Mono, monospace">${s.label}</text>
      </g>
    `;
  }).join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Grouped bar chart comparing Blocking Recall and Macro F0.5 from v1 to v4">
      ${gridLines}
      ${bars}
    </svg>
  `;
}

function renderWaterfall(filterCountry) {
  const target = document.getElementById("waterfall-output");
  const items = filterCountry === "all"
    ? WATERFALL_DATA
    : WATERFALL_DATA.filter((d) => d.country === filterCountry);

  target.classList.toggle("single-country", items.length === 1);
  target.innerHTML = items.map((d) => `
    <article class="country-card">
      <div class="country-card-head">
        <h3>${d.country}</h3>
        <span class="country-time">Merge: ${d.time}</span>
      </div>
      <dl class="key-list">
        <div class="key-row"><dt>K1 Exact Name</dt><dd>${d.k1}</dd></div>
        <div class="key-row"><dt>K2 Sorted Tokens</dt><dd>${d.k2}</dd></div>
        <div class="key-row"><dt>Entities Needing Fallback</dt><dd class="highlight-amber">${d.fallback}</dd></div>
        <div class="key-row"><dt>K3 First-2 + Addr</dt><dd>${d.k3}</dd></div>
        <div class="key-row"><dt>K4 First-1 + Addr</dt><dd>${d.k4}</dd></div>
      </dl>
      <p class="country-note">${d.note}</p>
    </article>
  `).join("");
}

function updateThresholdLab() {
  const eth = parseFloat(document.getElementById("slider-eth").value);
  const mth = parseFloat(document.getElementById("slider-mth").value);
  const rth = parseFloat(document.getElementById("slider-rth").value);

  document.getElementById("val-eth").textContent = eth.toFixed(2);
  document.getElementById("val-mth").textContent = mth.toFixed(2);
  document.getElementById("val-rth").textContent = rth.toFixed(2);

  const out = document.getElementById("lab-scenarios");
  out.innerHTML = SCENARIOS.map((sc) => {
    const maxP = Math.max(...sc.candidates.map((c) => c.prob));
    const cutoff = Math.max(mth, maxP * rth);
    const isSingleton = maxP < eth;
    const kept = isSingleton ? [] : sc.candidates.filter((c) => c.prob >= cutoff);

    return `
      <article class="scenario-card">
        <div class="scenario-head">
          <h3>${sc.name}</h3>
          <span class="scenario-outcome ${kept.length ? "outcome-match" : "outcome-empty"}">
            ${isSingleton ? `Singleton (max ${maxP.toFixed(2)} < ${eth.toFixed(2)})` : `${kept.length} kept (cutoff ${cutoff.toFixed(2)})`}
          </span>
        </div>
        <p class="slider-hint">${sc.note}</p>
        <div class="cand-chips">
          ${sc.candidates.map((c) => {
            const pass = !isSingleton && c.prob >= cutoff;
            return `<span class="cand-chip ${pass ? "kept" : "dropped"}">${c.id}: ${c.prob.toFixed(2)} (${c.label})</span>`;
          }).join("")}
        </div>
      </article>
    `;
  }).join("");
}

function renderFeatures(category, query) {
  const q = query.trim().toLowerCase();
  const rows = FEATURES.filter((f) => {
    const catOk = category === "all" || f.cat === category;
    const qOk = !q || f.name.toLowerCase().includes(q) || f.desc.toLowerCase().includes(q) || f.cat.includes(q);
    return catOk && qOk;
  });

  const tbody = document.getElementById("feature-tbody");
  if (!rows.length) {
    tbody.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 3;
    td.textContent = `No signals match "${q}".`;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  tbody.innerHTML = rows.map((f) => `
    <tr>
      <td><code>${f.name}</code></td>
      <td class="mono">${f.cat}</td>
      <td>${f.desc}</td>
    </tr>
  `).join("");
}

function renderImportances() {
  const maxSplits = IMPORTANCES[0].splits;
  document.getElementById("importance-bars").innerHTML = IMPORTANCES.map((item) => {
    const pct = (item.splits / maxSplits) * 100;
    return `
      <div class="imp-row">
        <code>${item.name}</code>
        <div class="bar-track"><div class="bar-fill teal" style="width: ${pct.toFixed(1)}%"></div></div>
        <span class="imp-val">${item.splits}</span>
      </div>
    `;
  }).join("");
}

document.addEventListener("DOMContentLoaded", () => {
  renderStage("v4");
  renderWaterfall("all");
  updateThresholdLab();
  renderFeatures("all", "");
  renderImportances();

  // Stage tabs click + keyboard Left/Right navigation
  const tabEls = Array.from(document.querySelectorAll(".stage-tab"));
  tabEls.forEach((btn, idx) => {
    btn.addEventListener("click", () => renderStage(btn.dataset.stage));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = tabEls[(idx + 1) % tabEls.length];
        next.focus();
        renderStage(next.dataset.stage);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = tabEls[(idx - 1 + tabEls.length) % tabEls.length];
        prev.focus();
        renderStage(prev.dataset.stage);
      }
    });
  });

  // Country filter buttons
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderWaterfall(btn.dataset.country);
    });
  });

  // Threshold sliders & presets
  ["slider-eth", "slider-mth", "slider-rth"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      updateThresholdLab();
    });
  });

  const PRESETS = {
    optimal: [0.45, 0.45, 0.70],
    v3: [0.65, 0.55, 0.80],
    strict: [0.60, 0.60, 0.85]
  };
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const [e, m, r] = PRESETS[btn.dataset.preset];
      document.getElementById("slider-eth").value = e;
      document.getElementById("slider-mth").value = m;
      document.getElementById("slider-rth").value = r;
      updateThresholdLab();
    });
  });

  // Feature catalog filter & search
  let activeCat = "all";
  const searchEl = document.getElementById("feature-search");
  document.querySelectorAll(".cat-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".cat-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeCat = btn.dataset.cat;
      renderFeatures(activeCat, searchEl.value);
    });
  });
  searchEl.addEventListener("input", () => renderFeatures(activeCat, searchEl.value));
});
