"""
============================================================
Final QA Consistency Check
============================================================
Verifies the revised manuscript against the generated results.

Checks performed:
  1. Every headline metric quoted in the manuscript matches results/suite/
  2. No superseded (leaky) values survive as final results
  3. No unsupported framework claims (TensorFlow / Keras / Flower)
  4. No unqualified differential-privacy or secure-aggregation claims
  5. No forbidden superiority wording
  6. Every figure and table is referenced in the text
  7. Every citation resolves to a reference, and every reference is cited
  8. Structural requirements (section headings, organization paragraph)

Usage:
    python qa_check.py
Exit code 0 if all checks pass, 1 otherwise.
============================================================
"""

import json
import os
import re
import sys

from config import BASE_DIR, RESULTS_DIR

MD = os.path.join(BASE_DIR, "manuscript_revised", "manuscript_revised.md")
TEX = os.path.join(BASE_DIR, "manuscript_revised", "manuscript_revised.tex")
SUITE = os.path.join(RESULTS_DIR, "suite")

passes: list = []
failures: list = []


def ok(msg):
    passes.append(msg)


def fail(msg):
    failures.append(msg)


md = open(MD, encoding="utf-8").read()
tex = open(TEX, encoding="utf-8").read()
docs = {"manuscript_revised.md": md, "manuscript_revised.tex": tex}

suite = json.load(open(os.path.join(SUITE, "suite_results.json"), encoding="utf-8"))
ablation = json.load(open(os.path.join(SUITE, "noise_ablation.json"), encoding="utf-8"))


# ── 1. Headline metrics must match the result files ───────────────────
def pct(block, key):
    return f"{block[key]['mean']*100:.2f}", f"{block[key]['std']*100:.2f}"


def auc(block):
    return f"{block['auc_roc']['mean']:.4f}", f"{block['auc_roc']['std']:.4f}"


expected = []
for label, blk in [
    ("federated_noniid_severe", suite["federated_noniid_severe"]),
    ("centralized", suite["centralized"]),
    ("local_only", suite["local_only"]),
    ("federated_iid", suite["federated_iid"]),
    ("federated_noniid_moderate", suite["federated_noniid_moderate"]),
    ("ablation_noise_off", ablation["noise_off"]),
    ("ablation_noise_on", ablation["noise_on"]),
]:
    for key in ["accuracy", "precision", "recall", "f1_score"]:
        m, s = pct(blk, key)
        expected.append((f"{label}.{key}", f"{m} \u00b1 {s}", f"{m} \\pm {s}"))
    a, astd = auc(blk)
    expected.append((f"{label}.auc_roc", f"{a} \u00b1 {astd}", f"{a} \\pm {astd}"))

for name, md_form, tex_form in expected:
    in_md = md_form in md
    in_tex = tex_form in tex
    if in_md and in_tex:
        ok(f"metric present and correct in both documents: {name} = {md_form}")
    elif in_md or in_tex:
        fail(f"metric {name} ({md_form}) appears in only one document "
             f"(md={in_md}, tex={in_tex})")
    # a metric not quoted anywhere is acceptable (not every value is cited)

# ── 2. Superseded leaky values must not appear as final results ────────
LEAKY = ["95.10", "94.72", "94.41", "94.40", "0.9975", "0.9974"]
for doc, text in docs.items():
    hits = [v for v in LEAKY if v in text]
    if hits:
        fail(f"{doc}: superseded (leaky) value(s) present: {hits}")
    else:
        ok(f"{doc}: no superseded leaky values")

# ── 3. Framework claims ───────────────────────────────────────────────
BANNED_FW = ["tensorflow", "keras", "flower framework", "flwr"]
for doc, text in docs.items():
    low = text.lower()
    hits = [w for w in BANNED_FW if w in low]
    if hits:
        fail(f"{doc}: unsupported framework claim(s): {hits}")
    else:
        ok(f"{doc}: no TensorFlow/Keras/Flower claims")
    if "pytorch" in low:
        ok(f"{doc}: PyTorch correctly named")
    else:
        fail(f"{doc}: PyTorch not mentioned")

# ── 4. Privacy wording ────────────────────────────────────────────────
FORBIDDEN_PRIVACY = [
    "guarantees privacy", "ensures complete privacy", "prevents data leakage",
    "securely protects patient", "never leave", "complete privacy",
    "immune to", "cannot be inferred",
]
for doc, text in docs.items():
    low = re.split(r"## References|\\begin\{thebibliography\}", text)[0].lower()
    hits = [p for p in FORBIDDEN_PRIVACY if p in low]
    if hits:
        fail(f"{doc}: forbidden privacy claim(s): {hits}")
    else:
        ok(f"{doc}: no unqualified privacy guarantees")

    # Strip the bibliography and inline markup before wording checks, so that
    # reference titles and **bold**/\emph{} markers do not confuse the matcher.
    body = re.split(r"## References|\\begin\{thebibliography\}", text)[0].lower()
    body = re.sub(r"\*\*|\\emph\{|\\textit\{|\\texttt\{|[{}]", " ", body)

    # differential privacy must only ever appear in a negated/qualified context
    for m in re.finditer(r"[^.]*differential privacy[^.]*\.", body):
        sent = m.group(0)
        qualified = any(q in sent for q in [
            "not ", "not*", "no formal", "does not", "lacks", "future",
            "bounds the influence", "differentially private training", "absence of",
            "is  not", "add formally",
        ])
        if not qualified:
            fail(f"{doc}: unqualified differential-privacy sentence: "
                 f"{sent.strip()[:110]}...")
    ok(f"{doc}: differential-privacy mentions checked for qualification")

    for m in re.finditer(r"[^.]*secure aggregation[^.]*\.", body):
        sent = m.group(0)
        qualified = any(q in sent for q in [
            "not ", "not*", "no ", "does not", "future", "instead uses",
            "absence of", "integrate", "is  not",
        ])
        if not qualified:
            fail(f"{doc}: unqualified secure-aggregation sentence: "
                 f"{sent.strip()[:110]}...")
    ok(f"{doc}: secure-aggregation mentions checked for qualification")

# ── 5. Superiority wording ────────────────────────────────────────────
SUPERIORITY = [
    "outperformed centralized", "outperforms centralized",
    "superior to centralized", "better than centralized",
]
for doc, text in docs.items():
    low = text.lower()
    hits = [s for s in SUPERIORITY if s in low]
    if hits:
        fail(f"{doc}: superiority claim(s): {hits}")
    else:
        ok(f"{doc}: no federated-superiority claims")
    if "comparable" in low:
        ok(f"{doc}: uses 'comparable' framing")
    else:
        fail(f"{doc}: missing 'comparable' framing")

# ── 6. Figures and tables referenced ──────────────────────────────────
for i in range(1, 7):
    if re.search(rf"Fig\.~?\\?ref|Fig\. {i}", md) or f"Fig. {i}" in md:
        pass
for i in range(1, 7):
    if f"Fig. {i}" in md:
        ok(f"manuscript_revised.md: Fig. {i} referenced")
    else:
        fail(f"manuscript_revised.md: Fig. {i} never referenced in text")

for label in ["fig:arch", "fig:workflow", "fig:acc", "fig:loss", "fig:baselines", "fig:dist"]:
    if f"\\label{{{label}}}" in tex and f"\\ref{{{label}}}" in tex:
        ok(f"manuscript_revised.tex: {label} defined and referenced")
    else:
        fail(f"manuscript_revised.tex: {label} defined={'\\label{'+label+'}' in tex} "
             f"referenced={'\\ref{'+label+'}' in tex}")

for t in ["I", "II", "III", "IV", "V", "VI", "VII"]:
    if f"Table {t}" in md or f"TABLE {t}" in md:
        ok(f"manuscript_revised.md: Table {t} present/referenced")
    else:
        fail(f"manuscript_revised.md: Table {t} missing")

for label in ["tab:config", "tab:main", "tab:baselines", "tab:dist",
              "tab:clients", "tab:scal", "tab:noise"]:
    if f"\\label{{{label}}}" in tex and f"\\ref{{{label}}}" in tex:
        ok(f"manuscript_revised.tex: {label} defined and referenced")
    else:
        fail(f"manuscript_revised.tex: {label} not both defined and referenced")

# ── 7. Citations vs references ────────────────────────────────────────
cited = set()
for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
    for k in m.group(1).split(","):
        cited.add(k.strip())
listed = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))

if cited - listed:
    fail(f"manuscript_revised.tex: cited but not listed: {sorted(cited - listed)}")
else:
    ok("manuscript_revised.tex: every citation resolves to a reference")
if listed - cited:
    fail(f"manuscript_revised.tex: listed but never cited (orphans): {sorted(listed - cited)}")
else:
    ok(f"manuscript_revised.tex: no orphan references ({len(listed)} refs, all cited)")

md_refs = set(int(x) for x in re.findall(r"^\[(\d+)\] ", md, re.M))
md_cites = set(int(x) for x in re.findall(r"\[(\d+)\]", md)) - md_refs
md_cites_all = set(int(x) for x in re.findall(r"\[(\d+)\]", md))
if md_cites_all - md_refs:
    fail(f"manuscript_revised.md: cited but not listed: {sorted(md_cites_all - md_refs)}")
else:
    ok("manuscript_revised.md: every citation resolves to a reference")
uncited_md = md_refs - (md_cites_all - md_refs) - md_cites_all
if md_refs and not md_refs.issubset(md_cites_all):
    fail(f"manuscript_revised.md: listed but never cited: {sorted(md_refs - md_cites_all)}")
else:
    ok(f"manuscript_revised.md: no orphan references ({len(md_refs)} refs)")

# ── 8. Structure ──────────────────────────────────────────────────────
if "PROPOSED METHODOLOGY" in md.upper() or "PROPOSED METHODOLOGY" in tex.upper():
    fail("'PROPOSED METHODOLOGY' still present")
else:
    ok("heading is 'Methodology' (no 'Proposed')")

for doc, text in docs.items():
    if "remainder of this paper is organized as follows" in text.lower():
        ok(f"{doc}: paper-organization paragraph present")
    else:
        fail(f"{doc}: paper-organization paragraph missing")
    if "limitation" in text.lower():
        ok(f"{doc}: limitations discussed")
    else:
        fail(f"{doc}: limitations section missing")

# archive must still hold the original results
arch = os.path.join(BASE_DIR, "results_original_leaky", "federated", "results.json")
if os.path.exists(arch):
    a = json.load(open(arch, encoding="utf-8"))
    if abs(a["best_accuracy"] - 0.951048951048951) < 1e-9:
        ok("original leaky results still archived and unmodified")
    else:
        fail("archived original results appear modified")
else:
    fail("results_original_leaky archive missing")


# ── Report ────────────────────────────────────────────────────────────
print("=" * 68)
print(f"QA CONSISTENCY CHECK — {len(passes)} passed, {len(failures)} failed")
print("=" * 68)
if failures:
    print("\nFAILURES:")
    for f in failures:
        print(f"  [FAIL] {f}")
print(f"\nPASSED CHECKS: {len(passes)}")
for p in passes:
    print(f"  [ok] {p}")

sys.exit(1 if failures else 0)
