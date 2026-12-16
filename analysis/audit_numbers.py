#!/usr/bin/env python3
"""Independent numerical audit: recompute every headline quantity from the
run's raw artefacts (results.json, factorial.csv, errors.csv, predictions.csv)
and compare against the value the manuscript renders (the macro layers).
Nothing is taken on trust from the .tex; each number is rebuilt from source."""
import json, csv, math, re
from pathlib import Path

R = Path("/root/work/run_review/results_pkg/results")
TEX = Path("/root/work/run_review/assembled/manuscript")

results = json.load(open(R / "results.json"))
truth = {r["patient_id"]: r["truth"] for r in csv.DictReader(open(R / "errors.csv"))}
fac = list(csv.DictReader(open(R / "factorial.csv")))
preds = list(csv.DictReader(open(R / "predictions.csv")))

# macro values as the manuscript will render them
macros = {}
for layer in ("archive.tex", "results.tex", "tables.tex", "revision.tex"):
    p = TEX / layer
    if p.is_file():
        for m in re.finditer(r"\\defresult\{([^}]+)\}\{(.*)\}", p.read_text()):
            macros[m.group(1)] = m.group(2)

ok, bad = [], []
def check(label, recomputed, macro_name, transform=lambda x: x):
    shown = macros.get(macro_name, "<absent>")
    exp = transform(recomputed)
    match = str(exp).replace("\\%", "%").strip() == str(shown).replace("\\%", "%").strip()
    (ok if match else bad).append((label, macro_name, exp, shown, match))

NEG = lambda t: t.strip().lower() == "uninfected"

# 1. cohort
n_inf = sum(1 for v in truth.values() if not NEG(v))
n_neg = sum(1 for v in truth.values() if NEG(v))
check("n infected", n_inf, "arcNInfected")
check("n uninfected", n_neg, "arcNUninfected")
check("n patients", len(truth), "arcNPatients")

# 2. reconstruction (rtdetr:B2 confusion in factorial)
b2 = next(r for r in fac if r["checkpoint"] == "rtdetr" and r["rule"] == "B2")
tn, fp, tp, fn = int(b2["tn"]), int(b2["fp"]), int(b2["tp"]), int(b2["fn"])
check("recon neg split (tn of n_neg)", f"{tn} of {tn+fp}", "reconNegSplit")
check("recon pos split (tp of n_pos)", f"{tp} of {tp+fn}", "reconPosSplit")
check("recon spec %", round(100*tn/(tn+fp),1), "reconWhere",
      lambda v: f"sensitivity {round(100*tp/(tp+fn),1)}\\%; specificity {v}\\%")
rec = results["reconstruction"]
check("recon n_correct", rec["n_correct"], "reconN")
check("recon published", rec["published"], "reconPublished")
check("recon total", rec["n_total"], "reconTotal")

# 3. confirmatory 2x2 (matched, rtdetr, R4 vs R0) recomputed from predictions
def cell(ckpt, cand, comp):
    bcand=ccomp=0
    ids_pos=[p for p in preds if not NEG(truth[p["patient_id"]])]
    ids_neg=[p for p in preds if NEG(truth[p["patient_id"]])]
    # specificity discordance over negatives
    b=c=0
    for p in ids_neg:
        a4 = NEG(p[f"{ckpt}:{cand}"]); a0 = NEG(p[f"{ckpt}:{comp}"])  # correct = called uninfected
        if a4 and not a0: b+=1
        elif a0 and not a4: c+=1
    return b,c,len(ids_neg)
b,c,n = cell("rtdetr","R4","R0")
check("primary b (spec discordance)", b, "primaryB")
check("primary c", c, "primaryC")
# engine's own confirmatory
mc = results["confirmatory"]["mcnemar"]
audit_engine = (mc["b"]==b and mc["c"]==c)

# 4. spec/sens deltas
conf = results["confirmatory"]
check("spec base %", round(100*conf["spec_base"],1), "specConfBase", lambda v: f"{v}\\%")
check("spec new %", round(100*conf["spec_new"],1), "specConfNew", lambda v: f"{v}\\%")
check("sens base %", round(100*conf["sens_base"],1), "sensConfBase", lambda v: f"{v}\\%")
check("sens new %", round(100*conf["sens_new"],1), "sensConfNew", lambda v: f"{v}\\%")

# 5. box counts (raw per field) from results.json meta join? use transform block or provenance
# apportionment spans
ap = results["apportionment"]
check("spread rule %", round(100*ap["spread_rule"],1), "spreadRule", lambda v: f"{v}\\%")
check("spread checkpoint %", round(100*ap["spread_checkpoint"],1), "attrCkptSpread", lambda v: f"{v}\\%")

# 6. interaction
inter = results["attribution"]["interaction"]
check("interaction chi2", round(inter["wald_chi2"],2), "attrInteractionChi2")

# 7. cap arm
cap = json.load(open(R / "cap_sensitivity.json"))
def deepfind(o, key):
    if isinstance(o,dict):
        for k,v in o.items():
            if k==key and not isinstance(v,(dict,list)): return v
            r=deepfind(v,key)
            if r is not None: return r
    return None
cells_changed = deepfind(cap,"n_changed") or deepfind(cap,"cells_changed")
cells_compared = deepfind(cap,"n_compared") or deepfind(cap,"cells_compared")
check("cap cells changed", cells_changed, "capCellsChanged")
check("cap cells compared", cells_compared, "capCellsCompared")

# 8. calibration
cal = results["calibration"]
check("brier raw", round(cal["raw"]["brier"],4), "brierRaw")
check("no-skill brier", round(cal["raw"]["null_reference"],4), "brierNoSkill")

print("=== NUMERICAL AUDIT: recomputed-from-source vs manuscript macro ===\n")
for label,name,exp,shown,m in ok+bad:
    flag = "OK " if m else "XX "
    print(f"  {flag}{label:34} [{name}]  source={exp!r}  macro={shown!r}")
print(f"\nengine confirmatory 2x2 reproduced by hand: {audit_engine} (b={b},c={c},n={n})")
print(f"\n{len(ok)} matched, {len(bad)} mismatched")
