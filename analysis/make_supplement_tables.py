#!/usr/bin/env python3
"""gen_tables.py --- generated tables and derived counts for Additional file 1.

    python3 make_supplement_tables.py [--work <repo root>] [--out <folder>]

Reads only stored outputs of the analysis (no detector, no GPU):
  results_reviewer/{species_recall,centre,reconstruction,sweep_distinct}.csv,
  results_reviewer/confusion_*.csv, results_reviewer/{scores,zoom_scores}/
  {auroc,delong_R4_vs_R0}.csv, results_reviewer/caparm/summary.json,
  results/factorial.csv, results/predictions.csv,
  results_source/predictions.csv, data/patients.csv, data/manifest_*.json,
  baseline/baseline_comparison.json.

Writes (into --out):
  supp_generated.tex  \\defresult macros (prefix sg) for counts quoted in prose
  s3_tables.tex       per-species and per-centre tables (exact intervals) and
                      7x7 cross-tabulations (RT-DETR, R0/R4, test images)
  s13_tables.tex      cache provenance table
  s16_tables.tex      per-species reconstruction and 7x7 cross-tabulations
  s17_tables.tex      exploratory AUROC and paired DeLong tables

No number in these files is typed: every value is read from the files above.
Intervals: Clopper--Pearson exact 95%, as stored in the reviewer CSVs or
computed here with the same definition (scipy.stats.beta) where a CSV stores
counts only. Cells with n < 5 are printed as counts without an interval,
except in the per-species recall table, where every species (including the
three-patient classes) carries its exact interval (revision, minor comment 3).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from scipy.stats import beta

WORK = Path(__file__).resolve().parents[1]           # repository root
HERE = Path(__file__).resolve().parent

SPECIES = ["P_falciparum", "P_malariae", "P_ovale", "P_vivax",
           "Babesia_divergens", "T_brucei"]
TEX_CLASS = {
    "P_falciparum": r"\emph{P.\,falciparum}",
    "P_malariae": r"\emph{P.\,malariae}",
    "P_ovale": r"\emph{P.\,ovale}",
    "P_vivax": r"\emph{P.\,vivax}",
    "Babesia_divergens": r"\emph{B.\,divergens}",
    "T_brucei": r"\emph{T.\,brucei}",
    "uninfected": "uninfected",
}
SHORT_CLASS = {
    "P_falciparum": r"\emph{Pf}", "P_malariae": r"\emph{Pm}",
    "P_ovale": r"\emph{Po}", "P_vivax": r"\emph{Pv}",
    "Babesia_divergens": r"\emph{Bd}", "T_brucei": r"\emph{Tb}",
    "uninfected": "unf.",
}
CKPT = {"rtdetr": "RT-DETR", "yolov5x": "YOLOv5x", "yolov8x": "YOLOv8x"}
CKPTS = ["rtdetr", "yolov5x", "yolov8x"]
FIXED = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R6b", "R7", "R8"]
SMALL_N = 5


def fmt_int(n) -> str:
    return f"{int(n):,}"


def exact(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def cell(k: int, n: int, lo: float | None = None, hi: float | None = None,
         small_ok: bool = False) -> str:
    """k/n, then per cent with exact 95% interval; counts only when n < 5,
    unless `small_ok` (the per-species table, revision: every species gets its
    exact interval, however few patients it has)."""
    k, n = int(k), int(n)
    if n == 0:
        return "--"
    if n < SMALL_N and not small_ok:
        return f"{k}/{n}$^{{\\dagger}}$"
    if lo is None or hi is None:
        lo, hi = exact(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}; {100 * lo:.1f}--{100 * hi:.1f})"


def auc_txt(a: float, lo: float, hi: float) -> str:
    return f"{a:.3f} ({lo:.3f}--{hi:.3f})"


def p_txt(p: float) -> str:
    if p < 0.0001:
        return "$<$0.0001"
    return f"{p:.4f}"


def defresult(name: str, body) -> str:
    return f"\\defresult{{{name}}}{{{body}}}\n"


# --------------------------------------------------------------------------- #
def generated_macros(w: Path, rr: Path) -> str:
    out = ["% supp_generated.tex --- written by gen_tables.py. Do not edit.\n",
           "% Counts quoted in the prose of Additional file 1 that no macro\n",
           "% layer defined; each is derived from the stored outputs named.\n"]

    # field counts per smear (data/patients.csv)
    pat = pd.read_csv(w / "data/patients.csv")
    nimg = pat["n_images"]
    out.append("% data/patients.csv, column n_images\n")
    out.append(defresult("sgFieldsMin", fmt_int(nimg.min())))
    out.append(defresult("sgFieldsMax", fmt_int(nimg.max())))
    out.append(defresult("sgFieldsMedian", f"{nimg.median():g}"))
    out.append(defresult("sgFieldsTotal", fmt_int(nimg.sum())))
    out.append(defresult("sgFieldsUnderTwenty", fmt_int((nimg < 20).sum())))
    out.append(defresult("sgFieldsOverThirty", fmt_int((nimg > 30).sum())))

    # stress test: infected smears that keep none of their own fields
    rates = [1.0, 0.5, 0.25, 0.1]
    inf = pat[pat["truth"] != "uninfected"]
    parts = []
    for n in sorted(inf["n_images"].unique()):
        lost = [r for r in rates if int(round(r * n)) == 0]
        if lost:
            m = int((inf["n_images"] == n).sum())
            who = f"the {n}-field smear" if m == 1 else f"the {m} smears with {n} fields"
            parts.append(f"{who} at $\\pi = " + "$ and $\\pi = ".join(f"{r:g}" for r in lost) + "$")
    out.append("% data/patients.csv; stress.py keeps int(round(pi*n)) own fields\n")
    out.append(defresult("sgStressZeroOwn", "; ".join(parts)))
    out.append(defresult("sgStressZeroOwnN", str(len(parts))))
    st = pd.read_csv(w / "results/stress.csv")
    reps = st.loc[st["positive_field_rate"] < 1.0, "reps"].unique()
    assert len(reps) == 1
    out.append("% results/stress.csv, column reps (rates below 1)\n")
    out.append(defresult("sgStressReps", fmt_int(reps[0])))

    # R7 argmax ties (results/factorial.csv, matched)
    fac = pd.read_csv(w / "results/factorial.csv")
    r7 = fac[fac["rule"] == "R7"].set_index("checkpoint")["argmax_ties"]
    out.append("% results/factorial.csv, rule R7, column argmax_ties (matched)\n")
    for ck, nm in (("rtdetr", "Rtdetr"), ("yolov5x", "Yvfive"), ("yolov8x", "Yveight")):
        out.append(defresult(f"sgRsevenTies{nm}", fmt_int(r7[ck])))
    # fixed-rule cells (best-cell family) vs null family
    fixed = fac[(~fac["fitted"].astype(bool)) & (fac["family"] != "bound")]
    out.append("% results/factorial.csv: non-fitted, non-bound cells\n")
    out.append(defresult("sgFixedCells", fmt_int(len(fixed))))

    # Montpellier subset sizes (ROC)
    au = pd.read_csv(rr / "scores/auroc.csv")
    m = au[au["subset"] == "Montpellier"].iloc[0]
    out.append("% results_reviewer/scores/auroc.csv, subset Montpellier\n")
    out.append(defresult("sgMtpInfected", fmt_int(m["n_infected"])))
    out.append(defresult("sgMtpUninfected", fmt_int(m["n_uninfected"])))
    out.append(defresult("sgRocRuleCount", fmt_int(au["rule"].nunique())))

    # sweep de-duplication
    sw = pd.read_csv(rr / "sweep_distinct.csv")
    onto = (w / "manuscript/ontology.tex").read_text()
    target = int(re.search(r"\\defresult\{sweepTargetSix\}\{(\d+)\}", onto).group(1))
    tol = int(re.search(r"\\defresult\{reconToleranceN\}\{(\d+)\}", onto).group(1))
    ex = sw[sw["n_correct"] == target]
    out.append("% results_reviewer/sweep_distinct.csv (one row per distinct call set)\n")
    out.append(defresult("sgSweepNearRows", fmt_int(sw["rows"].sum())))
    out.append(defresult("sgSweepNearDistinct", fmt_int(len(sw))))
    out.append(defresult("sgSweepExactRows", fmt_int(ex["rows"].sum())))
    out.append(defresult("sgSweepExactDistinct", fmt_int(len(ex))))

    # exact intervals quoted in the S3 prose for the three-patient classes
    # (revision, minor comment 3): read from species_recall.csv, matched
    sp = pd.read_csv(rr / "species_recall.csv")
    rare = sp[(sp["condition"] == "matched")
              & sp["class"].isin(["Babesia_divergens", "T_brucei"])]
    nrare = sorted(rare["n"].unique())
    assert len(nrare) == 1
    out.append("% results_reviewer/species_recall.csv, B. divergens and "
               "T. brucei, matched (exact_lo, exact_hi)\n")
    out.append(defresult("sgRareN", fmt_int(nrare[0])))
    for k, nm in ((1, "One"), (nrare[0], "All")):
        r = rare[rare["k"] == k].iloc[0]
        out.append(defresult(f"sgRare{nm}K", f"{int(r['k'])}/{int(r['n'])}"))
        out.append(defresult(f"sgRare{nm}CI",
                             f"{100 * r['exact_lo']:.1f}--{100 * r['exact_hi']:.1f}\\%"))
    assert int((abs(sw["n_correct"] - target) <= tol).sum()) == len(sw)

    # R0 species call: matched vs source, infected patients, RT-DETR
    pm = pd.read_csv(w / "results/predictions.csv").set_index("patient_id")
    ps = pd.read_csv(w / "results_source/predictions.csv").set_index("patient_id")
    ids = pat.loc[pat["truth"] != "uninfected", "patient_id"]
    a = pm.loc[ids, "rtdetr:R0"].to_numpy()
    b = ps.loc[ids, "rtdetr:R0"].to_numpy()
    both_pos = (a != "uninfected") & (b != "uninfected")
    out.append("% results{,_source}/predictions.csv, rtdetr:R0, infected patients\n")
    out.append(defresult("sgRzeroSpeciesAgree", fmt_int(((a == b) & both_pos).sum())))
    out.append(defresult("sgRzeroSpeciesInfected", fmt_int(len(ids))))
    out.append(defresult("sgRzeroSpeciesChanged", fmt_int(((a != b) & both_pos).sum())))
    out.append(defresult("sgRzeroSpeciesToUninfected",
                         fmt_int(((a != "uninfected") & (b == "uninfected")).sum())))

    # frozen-baseline comparison
    bc = json.loads((w / "baseline/baseline_comparison.json").read_text())
    out.append("% baseline/baseline_comparison.json\n")
    out.append(defresult("sgBaselineIdentical", fmt_int(bc["identical"])))
    out.append(defresult("sgBaselineConsequential", fmt_int(len(bc["CONSEQUENTIAL"]))))

    # cap arm: detections per arm (YOLOv5x)
    cap = json.loads((rr / "caparm/summary.json").read_text())
    y5 = cap["checkpoints"]["yolov5x"]
    out.append("% results_reviewer/caparm/summary.json\n")
    out.append(defresult("sgCapDetA", fmt_int(y5["detections_a"])))
    out.append(defresult("sgCapDetB", fmt_int(y5["detections_b"])))
    out.append(defresult("sgCapIdentical", ", ".join(
        CKPT[c] for c in CKPTS if cap["checkpoints"][c]["identical_content"])))

    # reviewer_tables.py macros (exact intervals), loaded here because the
    # shared macro loader does not read results_reviewer/reviewer.tex
    out.append("% --- results_reviewer/reviewer.tex (reviewer_tables.py), verbatim ---\n")
    out.append((rr / "reviewer.tex").read_text())
    return "".join(out)


# --------------------------------------------------------------------------- #
#: what each parameter is, in words (no number); the value is read from the
#: rule registry of the engine build that produced the results
PARAM_ROLE = {
    "theta": "threshold on the patient-level statistic $g_i$",
    "tau": "per-detection confidence a box must reach to be counted",
    "m": "minimum per-class count",
    "k": "number of strongest detections averaged",
    "vote_tau": "per-field confidence a field's strongest parasite box must reach to vote",
    "rho": "threshold on the detector box ratio",
    "beta": "log-sum-exp sharpness",
}


def s2_tables(w: Path) -> str:
    import sys
    sys.path.insert(0, str(w / "vendor/mag3.0.0-reference/src"))
    from mag import rules as mrules  # the engine build that produced the results
    o = ["% s2_tables.tex --- written by gen_tables.py from the rule registry\n",
         "% (mag 3.0.0, rules.RULES[...].defaults). Do not edit.\n"]
    o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{4pt}" "\n")
    o.append(r"\begin{longtable}{@{}lllL{8.2cm}@{}}" "\n")
    o.append(r"\caption{Parameter values of the fixed rules, read from the rule "
             r"registry of the engine build that produced the results. Every "
             r"value was fixed in the analysis plan and none was fitted to these "
             r"data. R0's threshold is a positive constant below any confidence "
             r"the cache can hold, so R0 calls a patient infected on any positive "
             r"summed evidence.}\label{tab:s2params}\\" "\n")
    hdr = r"\toprule rule & parameter & value & role \\ \midrule"
    o.append(hdr + r"\endfirsthead" "\n" + hdr + r"\endhead" "\n")
    for rid in FIXED:
        rule = mrules.RULES[rid]
        for key, val in rule.defaults.items():
            name = {"theta": r"$\theta$", "tau": r"$\tau$", "m": "$m$", "k": "$k$",
                    "vote_tau": r"$\tau_{\mathrm{vote}}$", "rho": r"$\rho$",
                    "beta": r"$\beta$"}[key]
            if key == "theta" and rid == "R5":
                name = r"$\theta_{\mathrm{vote}}$"
                role = "share of fields that must vote"
            else:
                role = PARAM_ROLE[key]
            v = float(val)
            vt = (f"10^{{{int(round(__import__('math').log10(v)))}}}"
                  if 0 < v < 1e-3 else f"{v:g}")
            o.append(f"{rid} & {name} & ${vt}$ & {role}" r" \\" "\n")
    o.append(r"\bottomrule\end{longtable}\end{center}" "\n")
    return "".join(o)


# --------------------------------------------------------------------------- #
def s3_tables(rr: Path) -> str:
    sp = pd.read_csv(rr / "species_recall.csv")
    ce = pd.read_csv(rr / "centre.csv")
    o = ["% s3_tables.tex --- written by gen_tables.py. Do not edit.\n"]

    # per-species recall, matched, test images, R0 and R4, three checkpoints
    o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}" "\n")
    o.append(r"\begin{longtable}{@{}llll@{}}" "\n")
    o.append(r"\caption{Per-class recall under matched post-processing on the "
             r"test images: patients given the correct class, $k/n$ (per cent; "
             r"exact 95\% interval). The uninfected row is binary specificity. "
             r"\emph{B.\,divergens} and \emph{T.\,brucei} have three patients "
             r"each: their exact intervals are shown and span most of the unit "
             r"interval, so no per-class claim is made for them.}"
             r"\label{tab:s3species}\\" "\n")
    o.append(r"\toprule class & checkpoint & R0 & R4 \\ \midrule\endfirsthead" "\n")
    o.append(r"\toprule class & checkpoint & R0 & R4 \\ \midrule\endhead" "\n")
    sub = sp[sp["condition"] == "matched"]
    for cls in SPECIES + ["uninfected"]:
        for i, ck in enumerate(CKPTS):
            row = [TEX_CLASS[cls] if i == 0 else "", CKPT[ck]]
            for rule in ("R0", "R4"):
                r = sub[(sub["checkpoint"] == ck) & (sub["rule"] == rule)
                        & (sub["class"] == cls)].iloc[0]
                # the stored Clopper--Pearson bounds must equal a fresh
                # scipy.stats.beta computation before they are printed
                elo, ehi = exact(r["k"], r["n"])
                assert abs(elo - r["exact_lo"]) < 1e-9 and abs(ehi - r["exact_hi"]) < 1e-9, \
                    (cls, ck, rule)
                row.append(cell(r["k"], r["n"], r["exact_lo"], r["exact_hi"],
                                small_ok=True))
            o.append(" & ".join(row) + r" \\" "\n")
        o.append(r"\addlinespace[2pt]" "\n")
    o.append(r"\bottomrule\end{longtable}\end{center}" "\n\n")

    # per-centre binary sensitivity and six-class accuracy, matched
    o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}" "\n")
    o.append(r"\begin{longtable}{@{}lllll@{}}" "\n")
    o.append(r"\caption{Per-centre results under matched post-processing on the "
             r"test images, $k/n$ (per cent; exact 95\% interval). Binary "
             r"sensitivity is over the centre's infected patients; six-class "
             r"accuracy is over all of the centre's patients, so only the "
             r"Montpellier row includes uninfected patients. Binary specificity "
             r"is estimable only at Montpellier and equals the uninfected row "
             r"of Table~\ref{tab:s3species}. $^{\dagger}$Fewer than five "
             r"patients: counts only.}\label{tab:s3centre}\\" "\n")
    hdr = (r"\toprule centre & checkpoint & binary sens., R0 & binary sens., R4 "
           r"& six-class acc., R4 \\ \midrule")
    o.append(hdr + r"\endfirsthead" "\n" + hdr + r"\endhead" "\n")
    sub = ce[ce["condition"] == "matched"]
    for centre in ["Montpellier", "Rouen", "Toulouse", "Saint-Louis", "Lille", "Nantes"]:
        for i, ck in enumerate(CKPTS):
            row = [centre if i == 0 else "", CKPT[ck]]
            r0 = sub[(sub["checkpoint"] == ck) & (sub["rule"] == "R0") & (sub["centre"] == centre)].iloc[0]
            r4 = sub[(sub["checkpoint"] == ck) & (sub["rule"] == "R4") & (sub["centre"] == centre)].iloc[0]
            row += [cell(r0["sens_k"], r0["sens_n"]), cell(r4["sens_k"], r4["sens_n"]),
                    cell(r4["acc6_k"], r4["acc6_n"])]
            o.append(" & ".join(row) + r" \\" "\n")
        o.append(r"\addlinespace[2pt]" "\n")
    o.append(r"\bottomrule\end{longtable}\end{center}" "\n\n")

    # 7x7 cross-tabulations, RT-DETR, R0 and R4, matched and source, test
    # images; one non-floating row per condition (R0 left, R4 right), so the
    # tables stay in S3.
    for cond, cname in (("matched", "matched post-processing"),
                        ("source", "source settings")):
        o.append(r"\par\noindent" "\n")
        for j, rule in enumerate(("R0", "R4")):
            o.append(r"\begin{minipage}[t]{0.49\linewidth}\centering" "\n")
            o.append(confusion_table(
                rr / f"confusion_{cond}_rtdetr_{rule}.csv",
                r"Reference class (rows) against the " + rule + r" call "
                r"(columns), RT-DETR, " + cname + r", test images.",
                "tab:s3cm" + cond + rule.lower()))
            o.append(r"\end{minipage}" + (r"\hfill" if j == 0 else "") + "\n")
        o.append(r"\par\vspace{6pt}" "\n")
    o.append(r"\noindent{\footnotesize Pf, Pm, Po, Pv: \emph{P.\,falciparum}, "
             r"\emph{malariae}, \emph{ovale}, \emph{vivax}; Bd: "
             r"\emph{B.\,divergens}; Tb: \emph{T.\,brucei}; unf.: "
             r"uninfected. The diagonal gives the patients called correctly.}"
             "\n")
    return "".join(o)


def confusion_table(path: Path, caption: str, label: str) -> str:
    cm = pd.read_csv(path).set_index("reference")
    cols = list(cm.columns)
    o = [r"\captionof{table}{" + caption + r"}\label{" + label + "}\n",
         r"{\footnotesize\setlength{\tabcolsep}{2.5pt}" "\n",
         r"\begin{tabular}{@{}l" + "r" * len(cols) + r"r@{}}\toprule" "\n",
         "ref. & " + " & ".join(SHORT_CLASS[c] for c in cols)
         + r" & total \\ \midrule" "\n"]
    for ref in cm.index:
        vals = [str(int(v)) for v in cm.loc[ref, cols]]
        o.append(SHORT_CLASS[ref] + " & " + " & ".join(vals)
                 + f" & {int(cm.loc[ref, cols].sum())}" r" \\" "\n")
    o.append(r"\bottomrule\end{tabular}}" "\n")
    return "".join(o)


# --------------------------------------------------------------------------- #
def s13_tables(w: Path) -> str:
    o = ["% s13_tables.tex --- written by gen_tables.py. Do not edit.\n"]
    o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}" "\n")
    o.append(r"\begin{tabular}{@{}llllrrrr@{}}\toprule" "\n")
    o.append(r"checkpoint & checkpoint SHA-256 & cache content SHA-256 "
             r"& floor & imgsz & seed & fields$^{a}$ & detections \\ "
             r"\midrule" "\n")
    for ck in CKPTS:
        m = json.loads((w / f"data/manifest_{ck}.json").read_text())
        o.append(" & ".join([
            CKPT[ck], r"\texttt{" + m["checkpoint_sha256"][:12] + "}",
            r"\texttt{" + m["content_sha256"][:12] + "}",
            f"{m['conf_floor']:g}", str(m["imgsz"]), str(m["seed"]),
            fmt_int(m["n_images"]), fmt_int(m["n_detections"])]) + r" \\" "\n")
    o.append(r"\bottomrule\multicolumn{8}{@{}p{0.95\linewidth}@{}}{\footnotesize "
             r"Test images; hashes truncated to their first 12 hexadecimal "
             r"characters (full values in the manifests). $^{a}$Fields with at "
             r"least one detection.}\end{tabular}\end{center}" "\n")
    return "".join(o)


# --------------------------------------------------------------------------- #
def s16_tables(rr: Path) -> str:
    rc = pd.read_csv(rr / "reconstruction.csv")
    o = ["% s16_tables.tex --- written by gen_tables.py. Do not edit.\n"]
    o.append(r"\begin{table}[ht]\centering\footnotesize" "\n")
    o.append(r"\caption{Reconstruction by reference class: RT-DETR, rule R0 "
             r"(summed confidence, then argmax), source settings (0.25 floor, "
             r"class-agnostic suppression at IoU 0.45). Patients given the "
             r"correct class over the archive manifest's denominator, against "
             r"the patient-level counts published in Table~3 of the source "
             r"study, whose denominators are its own.}\label{tab:s16species}" "\n")
    o.append(r"\begin{tabular}{@{}lccc@{}}\toprule" "\n")
    o.append(r"reference class & test images & test-zoom images & published (Table~3) \\ \midrule" "\n")
    for cls in SPECIES + ["uninfected", "TOTAL"]:
        t = rc[(rc["condition"] == "source") & (rc["class"] == cls)].iloc[0]
        z = rc[(rc["condition"] == "zoom_source") & (rc["class"] == cls)].iloc[0]
        name = "six-class total" if cls == "TOTAL" else TEX_CLASS[cls]
        if cls == "TOTAL":
            o.append(r"\midrule" "\n")
        o.append(f"{name} & {t['reconstructed']}/{t['manifest_n']} & "
                 f"{z['reconstructed']}/{z['manifest_n']} & "
                 f"{t['published']}/{t['published_n']}" r" \\" "\n")
    o.append(r"\bottomrule\end{tabular}\end{table}" "\n\n")

    # 7x7 cross-tabulations, R0 RT-DETR source settings, both image sets
    for cond, label in (("zoom_source", "test-zoom"), ("source", "test")):
        cm = pd.read_csv(rr / f"confusion_{cond}_rtdetr_R0.csv").set_index("reference")
        o.append(r"\begin{table}[ht]\centering\footnotesize\setlength{\tabcolsep}{4pt}" "\n")
        o.append(r"\caption{Cross-tabulation of reference class (rows) against "
                 r"the R0 call (columns), RT-DETR, source settings, " + label +
                 r" images; the diagonal is Table~\ref{tab:s16species}. Pf, Pm, "
                 r"Po, Pv: \emph{P.\,falciparum}, \emph{malariae}, \emph{ovale}, "
                 r"\emph{vivax}; Bd: \emph{B.\,divergens}; Tb: \emph{T.\,brucei}; "
                 r"unf.: uninfected.}\label{tab:s16cm" + cond.replace("_", "") + "}\n")
        cols = list(cm.columns)
        o.append(r"\begin{tabular}{@{}l" + "r" * len(cols) + r"r@{}}\toprule" "\n")
        o.append("reference & " + " & ".join(SHORT_CLASS[c] for c in cols)
                 + r" & total \\ \midrule" "\n")
        for ref in cm.index:
            vals = [str(int(v)) for v in cm.loc[ref, cols]]
            o.append(SHORT_CLASS[ref] + " & " + " & ".join(vals)
                     + f" & {int(cm.loc[ref, cols].sum())}" r" \\" "\n")
        o.append(r"\bottomrule\end{tabular}\end{table}" "\n\n")
    return "".join(o)


# --------------------------------------------------------------------------- #
def s17_tables(rr: Path) -> str:
    o = ["% s17_tables.tex --- written by gen_tables.py. Do not edit.\n"]
    sets = (("scores", "test", FIXED, "tab:s17test"),
            ("zoom_scores", "test-zoom", ["R0", "R1", "R4", "R5"], "tab:s17zoom"))
    for folder, label, rules, tag in sets:
        au = pd.read_csv(rr / folder / "auroc.csv")
        o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}" "\n")
        o.append(r"\begin{longtable}{@{}llllll@{}}" "\n")
        o.append(r"\caption{Exploratory patient-level AUROC (DeLong 95\% interval, "
                 r"logit-transformed), " + label + r" images: each rule's own "
                 r"continuous statistic, infected against uninfected. ``All'': "
                 r"every patient; ``Montpellier'': the one centre holding both "
                 r"infected and uninfected patients. No threshold is selected "
                 r"from these values.}\label{" + tag + r"}\\" "\n")
        hdr = (r"\toprule rule & checkpoint & matched, all & matched, Montpellier "
               r"& source, all & source, Montpellier \\ \midrule")
        o.append(hdr + r"\endfirsthead" "\n" + hdr + r"\endhead" "\n")
        for rule in rules:
            for i, ck in enumerate(CKPTS):
                row = [rule if i == 0 else "", CKPT[ck]]
                for cond in ("matched", "source"):
                    for subset in ("all", "Montpellier"):
                        r = au[(au["rule"] == rule) & (au["checkpoint"] == ck)
                               & (au["condition"] == cond) & (au["subset"] == subset)].iloc[0]
                        row.append(auc_txt(r["auroc"], r["lo95"], r["hi95"]))
                o.append(" & ".join(row) + r" \\" "\n")
            o.append(r"\addlinespace[2pt]" "\n")
        o.append(r"\bottomrule\end{longtable}\end{center}" "\n\n")

    # paired DeLong, R4 vs R0
    o.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{4pt}" "\n")
    o.append(r"\begin{longtable}{@{}lllllrrr@{}}" "\n")
    o.append(r"\caption{Paired DeLong comparison of R4 against R0 on the same "
             r"patients (two-sided; exploratory, no multiplicity adjustment).}"
             r"\label{tab:s17delong}\\" "\n")
    hdr = (r"\toprule images & condition & checkpoint & subset & & AUROC R4 & "
           r"AUROC R0 & $p$ \\ \midrule")
    o.append(hdr + r"\endfirsthead" "\n" + hdr + r"\endhead" "\n")
    for folder, label, _, _ in sets:
        dl = pd.read_csv(rr / folder / "delong_R4_vs_R0.csv")
        first = True
        for cond in ("matched", "source"):
            for ck in CKPTS:
                for subset in ("all", "Montpellier"):
                    r = dl[(dl["condition"] == cond) & (dl["checkpoint"] == ck)
                           & (dl["subset"] == subset)].iloc[0]
                    o.append(" & ".join([label if first else "", cond, CKPT[ck], subset, "",
                                         f"{r['auroc_R4']:.3f}", f"{r['auroc_R0']:.3f}",
                                         p_txt(r["p_two_sided"])]) + r" \\" "\n")
                    first = False
        o.append(r"\addlinespace[2pt]" "\n")
    o.append(r"\bottomrule\end{longtable}\end{center}" "\n")
    return "".join(o)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--out", type=Path, default=WORK / "manuscript")
    a = ap.parse_args()
    rr = a.work / "results_reviewer"
    files = {
        "supp_generated.tex": generated_macros(a.work, rr),
        "s2_tables.tex": s2_tables(a.work),
        "s3_tables.tex": s3_tables(rr),
        "s13_tables.tex": s13_tables(a.work),
        "s16_tables.tex": s16_tables(rr),
        "s17_tables.tex": s17_tables(rr),
    }
    for name, text in files.items():
        (a.out / name).write_text(text)
        print(f"wrote {a.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
