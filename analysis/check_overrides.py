#!/usr/bin/env python3
"""Assert that no override in overrides.tex changes a numeral.

overrides.tex exists so that a prose defect in an engine-written macro body can
be corrected without editing the byte-frozen layer it came from. The one thing
it must never do is change a number. This script extracts every overridden
macro, finds the body the earlier layers defined, and compares the two digit
sequences character for character. A mismatch is a refusal.

    python3 analysis/check_overrides.py --dir manuscript
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path

LAYERS = ["archive.tex", "results.tex", "tables.tex", "revision.tex",
          "ontology.tex", "confusion.tex", "environment.tex"]
DEF = re.compile(r"\\defresult\{(\w+)\}\{(.*)\}\s*$")


def bodies(path: Path) -> dict[str, str]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        m = DEF.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


# A run label such as R0, R13staged, B1, S4 or YOLOv5x carries a digit that is
# part of a name, not a measured quantity. Strip those before comparing, or a
# legitimate prose deletion that happens to remove the phrase "rule R0" reads
# as a changed number.
IDENT = re.compile(r"(?<![0-9.])[A-Za-z]+\d+[A-Za-z]*")


def digits(s: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", IDENT.sub(" ", s))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    a = ap.parse_args()
    d = Path(a.dir)

    earlier: dict[str, tuple[str, str]] = {}
    for layer in LAYERS:
        for k, v in bodies(d / layer).items():
            earlier[k] = (layer, v)

    over = bodies(d / "overrides.tex")
    if not over:
        print("REFUSED  no overrides.tex found")
        return 2

    bad = 0
    for name, new in over.items():
        if name not in earlier:
            print(f"  {name:<22} defines a macro no earlier layer defines  (not an override)")
            continue
        layer, old = earlier[name]
        do, dn = digits(old), digits(new)
        if do == dn:
            tag = "ok" if do else "ok (no numerals)"
            print(f"  {name:<22} {tag:<16} from {layer}")
        else:
            bad += 1
            print(f"  {name:<22} NUMERAL CHANGED   from {layer}")
            print(f"      was: {do}")
            print(f"      now: {dn}")

    print(f"\n{len(over)} overrides checked, {bad} changing a numeral")
    if bad:
        print("REFUSED: an override changed a number. overrides.tex is prose only.")
        return 1
    print("VERDICT: no override changes a number.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
