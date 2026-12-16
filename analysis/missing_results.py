#!/usr/bin/env python3
r"""missing_results.py --- what the manuscript still has no number for.

    python missing_results.py --manuscript main.tex

Reads every `\R{name}` the manuscript calls, checks it against the macro files
that exist, and writes two things:

    MISSING_RESULTS.md   a register, for the chat and the repository
    outstanding.tex      the same register as an appendix of the PDF

Why it exists. The manuscript is written so that every number is a macro and
an unresolved macro renders red. That makes a gap VISIBLE, but not
COUNTABLE --- a reader cannot tell from a red box whether one analysis is
missing or nine, or which stage of the pipeline would fill it. The register
makes the gap an inventory: how many quantities are outstanding, which stage
produces each, and what has to run.

It also catches the failure mag's own audit exists to catch, one step
earlier: a macro the manuscript calls that `mag report` will NEVER define. In
the v2 build those rendered as `[armsAnalysed]` and three reviewers read them
as data. Here they are named as UNKNOWN, before a build.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

R_CALL = re.compile(r"\\R\{([A-Za-z0-9]+)\}")
DEFINITION = re.compile(r"\\defresult\{([^}]*)\}\{(.*)\}")
FILL = re.compile(r"\[FILL:[^\]]*\]")

EXIT_OK, EXIT_INCOMPLETE = 0, 1

#: Names `mag report` builds by TEMPLATE, one per checkpoint, so the fixed
#: list in results_keys.txt carries only whichever checkpoints the run that
#: produced it happened to have. Matching the shape rather than the name
#: avoids calling a real macro undefined because a demo run had two arms.
TEMPLATED = (
    re.compile(r"^box(Raw|Matched)[A-Za-z0-9]+$"),
    re.compile(r"^(acc|sens|spec)R0[A-Za-z0-9]+$"),
)


def is_known(name: str, known: set) -> bool:
    return (name in known or name.startswith("arc")
            or any(p.match(name) for p in TEMPLATED))

#: Which stage of the pipeline produces which family of macro. Ordered, first
#: match wins; the fallback is mag's analyse stage, since `mag report` writes
#: everything that descends from a built Study.
STAGES = (
    ("arc", "eda + verify",
     "eda_dataset.py and verify_models.py, via make_archive_macros.py"),
    ("cap", "experiment: sensitivity",
     "the cap sensitivity arm (run_experiment.py --stages sensitivity)"),
    ("stress", "analyse: stress",
     "the field-sampling stress test (mag all --depth full)"),
)

#: What each outstanding quantity IS, in one line, for the register. Only the
#: ones whose name does not say it. Anything absent here gets a fallback
#: derived from its family.
MEANS = {
    "reconN": "patients the reconstructed published rule scores correctly",
    "reconTotal": "patients in the comparison",
    "reconPublished": "the accuracy the source publication reports",
    "reconWhere": "where the reconstruction differs: the sensitivity and "
                  "specificity split behind the total",
    "reconVerdict": "the reconstruction gate's verdict",
    "reconOK": "whether the reconstruction landed within tolerance",
    "reconstructionShortfall": "the signed gap to the published total",
    "primaryVerdict": "the generated co-primary verdict sentence, each clause "
                      "reading its own component",
    "primaryB": "discordant pairs favouring the candidate on specificity",
    "primaryC": "discordant pairs favouring the comparator on specificity",
    "primaryP": "the one-sided exact McNemar p-value",
    "primaryFailed": "whether the specificity component rejected",
    "iuReject": "whether the intersection-union test rejected",
    "niDiff": "the sensitivity difference, candidate minus comparator",
    "niLower": "Tango's one-sided 95% lower bound on that difference",
    "niMargin": "the pre-registered non-inferiority margin",
    "niMet": "whether the bound cleared the margin",
    "niStatement": "the generated non-inferiority sentence",
    "specConfBase": "comparator specificity on the declared checkpoint",
    "specConfNew": "candidate specificity on the declared checkpoint",
    "specDelta": "the specificity difference",
    "specDeltaCi": "its interval",
    "sensConfBase": "comparator sensitivity on the declared checkpoint",
    "sensConfNew": "candidate sensitivity on the declared checkpoint",
    "confCheckpoint": "the checkpoint named in the registration",
    "headroomList": "baseline headroom per arm, descriptive only",
    "attributionSentence": "the generated attribution sentence in the "
                           "protocol's required marginal-effects form",
    "attributionCaveat": "the caveat that the ranges are not variance "
                         "components",
    "attrNPatients": "patients contributing an outcome to every cell",
    "attrCkptSpread": "the descriptive accuracy range across checkpoints",
    "attrExcludesZero": "whether the contrast's interval excludes zero",
    "apportionmentSentence": "the generated sentence for the descriptive "
                             "ranges",
    "spreadDiff": "the difference between the two spreads",
    "spreadDiffCi": "its patient-level bootstrap interval",
    "permNullNote": "why no permutation null is reported for the rule factor",
    "jackknifeRange": "how far the contrast moves when each checkpoint is "
                      "left out in turn",
    "jackknifeStable": "whether the rule ordering held",
    "ruleExceedsNull": "whether the marginal rule effect cleared its null",
    "boxSentence": "the generated box-census sentence, with the "
                   "fixed-query-budget flag",
    "armsAnalysed": "the checkpoints that entered the factorial",
    "armsExcluded": "the checkpoints the yield gate refused",
    "armsExcludedWhy": "why each was refused",
    "calibrationSentence": "the generated infection-calibration sentence",
    "calibrationCaveat": "the statement that a monotone map cannot reorder "
                         "species",
    "brierRaw": "Brier score before calibration, four decimals",
    "brierIso": "Brier score after isotonic calibration",
    "eceRaw": "expected calibration error before calibration",
    "eceNull": "its finite-sample null",
    "calFolds": "cross-fitting folds",
    "foldsDegenerateIso": "folds that were degenerate",
    "specCalSentence": "the generated speciation-calibration sentence",
    "specBrier": "the multiclass Brier score",
    "specBrierFormula": "the formula it was computed by",
    "specCalN": "truly infected patients it was computed over",
    "specUninfectedMass": "how the uninfected probability mass is handled",
    "specCalNote": "the speciation-calibration caveat",
    "selectiveSentence": "the generated selective-prediction sentence",
    "selectiveCaveat": "the abstention caveat",
    "referred9R0": "patients referred at 90% coverage, comparator",
    "referred9R4": "patients referred at 90% coverage, candidate",
    "risk9R0": "performance among those still answered, comparator",
    "risk9R4": "performance among those still answered, candidate",
    "aurcR0": "risk-coverage area, comparator",
    "aurcR4": "risk-coverage area, candidate",
    "aurcConf": "risk-coverage area of the confirmatory rule (keyed by rule id; v5.0 corrects the earlier gloss)",
    "errSentence": "the generated error-taxonomy sentence",
    "errN": "patient-level errors",
    "errTopCategory": "the commonest error pathway",
    "errTopCategoryShare": "its share",
    "errOvaleVivaxShare": "the share of species errors that are the "
                          "P. ovale / P. vivax confusion",
    "errMedianFragility": "detections that would have to be removed to change "
                          "the median erroneous call",
    "errFlippedByTwo": "calls that flip on the removal of two detections",
    "stressSentence": "the generated field-sampling stress-test sentence: "
                      "whether the rule ordering survives dilution",
    "capMaxDet": "the detection limit the confirmatory pass ran at",
    "capBinding": "how many patient-level calls differ between the two limits",
    "capDensityBias": "the shift the limit induces in the density rules",
    "capDiscarded": "boxes the original limit discards",
    "ddSentence": "the generated internal-versus-external sentence",
    "locoNCentres": "centres with enough infected patients to estimate on",
    "locoOverall": "the leave-one-centre-out result",
    "locoMaxSwing": "the largest swing across left-out centres",
    "locoSentence": "the generated leave-one-centre-out sentence",
    "ppvp001": "positive predictive value at 1% prevalence",
    "ppvp001Ci": "its interval",
    "npvp001": "negative predictive value at 1% prevalence",
    "ppvp005": "positive predictive value at 5% prevalence",
    "npvp005": "negative predictive value at 5% prevalence",
    "ppvp02": "positive predictive value at 20% prevalence",
    "npvp02": "negative predictive value at 20% prevalence",
    "ppvCohort": "positive predictive value at the cohort's own prevalence",
    "npvCohort": "negative predictive value at the cohort's own prevalence",
    "pvSentence": "the generated predictive-value sentence",
    "pvCohortPrevalence": "the cohort prevalence, labelled as referral-centre",
    "pvScope": "the scope clause every predictive value carries",
    "fittedSentence": "the generated sentence for the fitted rule family",
    "powerSpecSentence": "the detectable effect on the specificity endpoint",
    "powerSensSentence": "the detectable effect on the sensitivity endpoint",
    "powerCaveat": "why observed power is not reported",
    "powerMinDiscordant": "the discordance below which no split reaches a "
                          "one-sided 0.05",
    "scopeStillHolds": "the generated statement of what survives whichever "
                       "way the endpoint falls",
    "identifiabilityNote": "the identifiability gate's own note",
    "provenance": "the build's provenance line: cache, checkpoint hashes, "
                  "patient-table hash, seed, versions",
}

FAMILY_FALLBACK = (
    ("recon", "the reconstruction of the published pipeline"),
    ("primary", "the confirmatory co-primary comparison"),
    ("ni", "the non-inferiority component"),
    ("spec", "the specificity endpoint"),
    ("sens", "the sensitivity endpoint"),
    ("attr", "the patient-clustered attribution model"),
    ("apportionment", "the descriptive ranges beside the model"),
    ("spread", "the descriptive ranges beside the model"),
    ("perm", "the permutation null for the checkpoint factor"),
    ("brier", "calibration"),
    ("ece", "calibration"),
    ("slope", "calibration"),
    ("intercept", "calibration"),
    ("ici", "calibration"),
    ("cal", "calibration"),
    ("fold", "calibration cross-fitting"),
    ("sel", "selective prediction"),
    ("referred", "selective prediction as workload"),
    ("risk", "selective prediction as workload"),
    ("aurc", "selective prediction"),
    ("err", "the error taxonomy"),
    ("box", "the box census"),
    ("arms", "the yield gate"),
    ("power", "the detectable-effect calculation"),
    ("loco", "the leave-one-centre-out analysis"),
    ("dd", "the internal-versus-external contrast"),
    ("ppv", "prevalence-standardised predictive values"),
    ("npv", "prevalence-standardised predictive values"),
    ("pv", "prevalence-standardised predictive values"),
    ("fitted", "the fitted rule family"),
    ("cap", "the detection-limit sensitivity arm"),
    ("stress", "the field-sampling stress test"),
    ("jackknife", "the leave-one-checkpoint-out refits"),
    ("oracle", "the oracle ceiling"),
    ("trivial", "the majority-class baseline"),
)


def stage_of(name: str) -> tuple:
    for prefix, stage, how in STAGES:
        if name.startswith(prefix) or name == prefix:
            return stage, how
    return ("analyse", "mag all --depth full, then `mag report` "
                       "(run_experiment.py --stages analyse)")


def means(name: str) -> str:
    if name in MEANS:
        return MEANS[name]
    low = name.lower()
    for prefix, what in FAMILY_FALLBACK:
        if low.startswith(prefix):
            return what
    return "produced by the analysis stage"


#: Characters that are hazardous in a macro body OUTSIDE math mode, and what
#: happens. `mag report` escapes % & # and _ but not the rest, and a bare
#: caret in one of its two speciation macros produced `! Missing $ inserted.`
#: plus a 1451pt overfull line in the first build with a real results.tex.
#: The manuscript neutralises the caret by reading results.tex with ^ made an
#: ordinary character; everything else here would still break a build, so it
#: is reported the moment it appears rather than found in a log.
HAZARDS = (
    ("^", "superscript in text mode: `! Missing $ inserted.`, and the rest "
          "of the sentence is dragged into maths",
     "neutralised by main.tex, which reads results.tex with ^ made ordinary"),
    ("~", "a non-breaking space rather than a tilde", None),
    ("%", "comments out the rest of the line and swallows the closing brace",
     None),
    ("&", "an alignment tab outside a table", None),
    ("#", "a parameter token", None),
)


#: Macros whose body is tabular markup, placed inside a `tabular` by the
#: manuscript. Their ampersands are the point of them, not a hazard. The
#: naming convention is the contract: a body of table rows ends in `Table`,
#: a single header row ends in `Row`, and nothing else may use either suffix.
TABULAR_SUFFIXES = ("Table", "Row")


#: A generated body long enough to be prose rather than a value. Below this a
#: macro is a number or a short phrase and the manuscript is expected to
#: punctuate around it.
PROSE_MIN = 25

#: What a sentence has to end with.
TERMINAL = (".", "!", "?")

#: Where a sentence starts, as it looks in LaTeX source just before a call.
#: A closing brace alone is NOT one of these. `\paragraph{Field subsampling.}`
#: opens a sentence and `\textbf{No log-odds contrast:}` does not, and the
#: only thing that separates them is the punctuation inside the brace.
OPENS_SENTENCE = re.compile(
    r"(?:"
    r"[.!?][)\]'\"]?\s+"          # a finished sentence, then space
    r"|[.!?]\s*\}\s*"             # a braced lead-in that ended in a stop
    r"|\n[ \t]*\n\s*"             # a paragraph break
    r"|\\item\s+"                 # the first thing in a list item
    r")\s*$")


def sentence_shape(defined: dict, body_text: str) -> list:
    r"""Generated clauses the manuscript uses as if they were sentences.

    `mag report` writes most of its prose macros as lowercase clause
    fragments with no full stop --- "across 276 configurations ... landed
    within 5" --- because they are designed to be placed inside a sentence
    the manuscript supplies. Place one after a full stop and the paper prints
    a sentence beginning in lower case; place one before a capital and two
    sentences run together with no stop between them. Both survive every
    other check in this pipeline: the macro resolved, the number is right,
    the build is clean, and the page is wrong.

    The v3.0 draft had both faults in more than twenty places. They are
    invisible in a diff of the macro layer, because nothing about the macro
    layer changed; they are only visible where the two meet.

    A tabular body is skipped: a cell is not a sentence, and its neighbouring
    `\\' is not a capital letter.
    """
    out = []
    for m in R_CALL.finditer(body_text):
        name = m.group(1)
        val = defined.get(name)
        # `defined_macros` maps a name to (body, source file); a caller with a
        # plain {name: body} dict is accepted too. Getting this wrong is not a
        # crash: len(("body", "file.tex")) is 2, every macro looks too short to
        # be prose, and the check passes everything in silence. It did exactly
        # that on its first outing.
        if isinstance(val, (tuple, list)):
            val = val[0] if val else None
        if val is None or len(val) < PROSE_MIN or name.endswith(TABULAR_SUFFIXES):
            continue
        before = body_text[max(0, m.start() - 70):m.start()]
        after = body_text[m.end():m.end() + 40]
        # A cell of a table, not prose: the call is preceded or followed by an
        # alignment tab or a row break.
        if re.search(r"&\s*$", before) or re.match(r"\s*(&|\\\\)", after):
            continue
        opens_sentence = bool(OPENS_SENTENCE.search(before))
        if opens_sentence and val[:1].islower():
            out.append((name, "begins a sentence but its body starts in lower "
                        "case", val[:48]))
        if not val.rstrip().endswith(TERMINAL) and re.match(r"\s+[A-Z]", after):
            out.append((name, "has no terminal stop and a new sentence follows",
                        val[-48:]))
    seen, uniq = set(), []
    for row in out:
        if row[:2] in seen:
            continue
        seen.add(row[:2])
        uniq.append(row)
    return uniq


def latex_hazards(defined: dict) -> list:
    r"""Macro bodies carrying a character that breaks a LaTeX build.

    Math regions are skipped: `$\hat\Delta_{\mathrm{sens}}$` is deliberate,
    and flagging its subscript would train everyone to ignore this check.
    """
    out = []
    for name, (body, src) in sorted(defined.items()):
        outside = re.sub(r"\$[^$]*\$", "", str(body))
        tabular = name.endswith(TABULAR_SUFFIXES)
        for ch, why, handled in HAZARDS:
            if tabular and ch == "&":
                continue
            bare = re.findall(r"(?<!\\)" + re.escape(ch), outside)
            if bare:
                out.append((name, src, ch, len(bare), why, handled))
        if str(body).count("{") != str(body).count("}"):
            out.append((name, src, "{}", 1, "unbalanced braces: the macro "
                        "body runs away past its own closing brace", None))
    return out


def defined_macros(paths) -> dict:
    out = {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        for m in DEFINITION.finditer(p.read_text(encoding="utf-8")):
            out[m.group(1)] = (m.group(2), str(p))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="missing_results.py",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--manuscript", default="main.tex")
    p.add_argument("--macros", nargs="*",
                   default=["archive.tex", "results/results.tex",
                            "results.tex"],
                   help="macro files, in the order the manuscript inputs them")
    p.add_argument("--known", default="results_keys.txt",
                   help="every macro `mag report` can define; a call outside "
                        "this list and outside the macro files is a mistake "
                        "in the manuscript, not a missing analysis")
    p.add_argument("--md", default="MISSING_RESULTS.md")
    p.add_argument("--tex", default="outstanding.tex")
    a = p.parse_args(argv)

    src = Path(a.manuscript)
    if not src.is_file():
        print(f"no manuscript at {src}", file=sys.stderr)
        return 2
    text = src.read_text(encoding="utf-8")
    # Strip LaTeX comments first. The file documents its own machinery in
    # comments, and a `\R{name}` written there is prose about a macro, not a
    # call to one; counting it would put a phantom in the register.
    body = re.sub(r"(?<!\\)%.*", "", text)
    called = sorted(set(R_CALL.findall(body)))

    have = defined_macros(a.macros)
    known = set()
    kp = HERE / a.known if not Path(a.known).is_file() else Path(a.known)
    if kp.is_file():
        known = {ln.strip() for ln in kp.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")}

    resolved = [k for k in called if k in have]
    missing = [k for k in called if k not in have]
    unknown = [k for k in missing if known and not is_known(k, known)]
    outstanding = [k for k in missing if k not in unknown]

    # author-supplied slots, which no pipeline may fill
    fills = sorted(set(FILL.findall(body)))
    # v5.0: the hazard scan covers EVERY defined macro, not only the ones the
    # manuscript currently calls. A hazardous body in an uncalled macro is a
    # latent build-breaker for the next document that calls it (the talk, the
    # poster, a revision) --- cropModelGap carried a bare `%` for two
    # versions this way (panel finding m18). Hazards in uncalled macros are
    # reported with a "(not currently called)" marker by the caller.
    hazards = latex_hazards(dict(have))
    shape = sentence_shape(have, body)

    by_stage: dict = {}
    for k in outstanding:
        stage, how = stage_of(k)
        by_stage.setdefault((stage, how), []).append(k)

    # ---------------------------------------------------------------- MD --- #
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    L = [f"# Outstanding results", "",
         f"Generated {now} from `{src.name}`.", "",
         f"The manuscript calls **{len(called)}** result macros.",
         f"**{len(resolved)}** are resolved from a completed run; "
         f"**{len(outstanding)}** are not yet produced.", ""]
    if unknown:
        L += ["## Called but never produced by any stage", "",
              "These are a mistake in the manuscript rather than a missing",
              "analysis: no stage of the pipeline defines them, so they would",
              "render red in every build. Fix the call or add the macro.", ""]
        L += [f"- `{k}`" for k in unknown] + [""]

    L += ["## Resolved", ""]
    srcs: dict = {}
    for k in resolved:
        srcs.setdefault(have[k][1], []).append(k)
    for f, ks in sorted(srcs.items()):
        L.append(f"**{f}** --- {len(ks)} macro(s)")
        L.append("")
        for k in sorted(ks):
            v = have[k][0]
            v = (v[:110] + " ...") if len(v) > 110 else v
            L.append(f"- `{k}` = {v}")
        L.append("")

    L += ["## Outstanding, by the stage that produces them", ""]
    for (stage, how), ks in sorted(by_stage.items()):
        L.append(f"### {stage} --- {len(ks)} macro(s)")
        L.append("")
        L.append(f"Produced by: {how}")
        L.append("")
        for k in sorted(ks):
            L.append(f"- `{k}` --- {means(k)}")
        L.append("")

    if hazards:
        L += ["## LaTeX hazards in generated macro bodies", "",
              "Characters that break a build, found outside math mode. "
              "`mag report`", "escapes `%` `&` `#` and `_` and nothing else.",
              ""]
        for name, where, ch, n, why, handled in hazards:
            uncalled = " (not currently called by this manuscript)" \
                if name not in called else ""
            L.append(f"- `{name}` ({where}){uncalled} --- {n} bare `{ch}`: "
                     f"{why}."
                     + (f" **{handled}**" if handled else
                        " **This would break the build of any document that "
                        "calls it.**"))
        L.append("")

    if fills:
        L += ["## Author-supplied, which no pipeline may fill", "",
              "These are `[FILL: ...]` slots in the manuscript. The build "
              "audit fails on them by design.", ""]
        L += [f"- {f}" for f in fills] + [""]

    Path(a.md).write_text("\n".join(L) + "\n", encoding="utf-8")

    # --------------------------------------------------------------- TEX --- #
    T = ["% outstanding.tex --- generated by missing_results.py. Do not edit.",
         f"% generated {now}", "",
         r"\begin{center}\small",
         r"\begin{tabular}{lr}",
         r"\toprule",
         r"result macros called by this manuscript & %d \\" % len(called),
         r"resolved from a completed run & %d \\" % len(resolved),
         r"awaiting an analysis stage & %d \\" % len(outstanding),
         (r"called but defined by no stage & %d \\" % len(unknown))
         if unknown else "",
         r"\bottomrule",
         r"\end{tabular}",
         r"\end{center}", ""]
    if not outstanding:
        T += [r"\noindent Every result macro this manuscript calls was "
              r"resolved from the build recorded above."]
    for (stage, how), ks in sorted(by_stage.items()):
        T += [r"\subsection*{Awaiting: %s}" % _tex(stage),
              r"\noindent\textit{Produced by %s.}" % _tex(how), "",
              r"\begin{longtable}{p{4.2cm}p{9.5cm}}",
              r"\toprule macro & quantity \\ \midrule", r"\endhead"]
        for k in sorted(ks):
            T.append(r"\texttt{%s} & %s \\" % (_tex(k), _tex(means(k))))
        T += [r"\bottomrule", r"\end{longtable}", ""]
    if unknown:
        T += [r"\subsection*{Called but produced by no stage}",
              r"\noindent These render red in every build and are a defect in "
              r"the manuscript, not a missing analysis: " +
              ", ".join(r"\texttt{%s}" % _tex(k) for k in unknown) + ".", ""]
    if hazards:
        T += [r"\subsection*{LaTeX hazards in generated macro bodies}",
              r"\noindent " + _tex(
                  "%d macro body(ies) carry a character that is hazardous "
                  "outside math mode: " % len(hazards)
                  + ", ".join("%s (%d bare %s%s)"
                              % (n, c, ch, "" if h is None else ", handled")
                              for n, _s, ch, c, _w, h in hazards[:12])) + ".",
              ""]
    if shape:
        T += [r"\subsection*{Generated clauses used as sentences}",
              r"\noindent " + _tex(
                  "%d place(s) where a generated clause meets the "
                  "manuscript's own punctuation badly: " % len(shape)
                  + "; ".join("%s %s" % (n, why) for n, why, _e in shape[:8]))
              + ".", ""]
    if fills:
        T += [r"\subsection*{Author-supplied}",
              r"\noindent The build audit fails on these by design until a "
              r"person writes them: " +
              ", ".join(_tex(f) for f in fills) + ".", ""]
    Path(a.tex).write_text("\n".join(t for t in T if t is not None) + "\n",
                           encoding="utf-8")

    # ------------------------------------------------------------ console -- #
    print(f"  manuscript   {src}")
    print(f"  macros called {len(called)}")
    print(f"    resolved    {len(resolved)}")
    print(f"    outstanding {len(outstanding)}")
    if unknown:
        print(f"    ! {len(unknown)} called but produced by NO stage: "
              f"{', '.join(unknown[:8])}")
    for (stage, _), ks in sorted(by_stage.items()):
        print(f"      {stage:<22} {len(ks)}")
    unhandled = [h for h in hazards if h[5] is None]
    if hazards:
        print(f"  LaTeX hazards         {len(hazards)} "
              f"({len(unhandled)} unhandled)")
        for name, _s, ch, n, _w, handled in hazards[:6]:
            print(f"    {'handled  ' if handled else 'UNHANDLED'} "
                  f"{name}: {n} bare {ch!r}")
    if shape:
        print(f"  clause/sentence joins  {len(shape)}")
        for name, why, example in shape[:6]:
            print(f"    {name}: {why}")
            print(f"      {example!r}")
    if fills:
        print(f"  author-supplied slots {len(fills)}")
    print(f"  wrote {a.md} and {a.tex}")
    return EXIT_OK if not (outstanding or unknown or unhandled) \
        else EXIT_INCOMPLETE


#: One pass over the characters, not a chain of replaces: a chain cannot be
#: ordered so that the backslash rule's own output escapes the braces the
#: later rules add. The caret and tilde belong here for a reason this file
#: reports on --- the appendix names the hazardous characters it found, so it
#: is the one place guaranteed to contain them.
_TEX_MAP = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def _tex(s: str) -> str:
    return "".join(_TEX_MAP.get(ch, ch) for ch in str(s))


if __name__ == "__main__":
    raise SystemExit(main())
