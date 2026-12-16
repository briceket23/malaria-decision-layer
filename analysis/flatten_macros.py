#!/usr/bin/env python3
r"""flatten_macros.py --- inline resolved \R/\Rrows values into a .tex file.

Reads the generated macro layers (archive.tex, tables.tex, results.tex,
revision.tex) exactly as resultmacros.tex loads them --- archive, then
results, then tables, then revision, later definitions winning --- and
replaces every \R{name} / \Rrows{name} in a source document with the literal
value the completed run produced.

Rules honoured:
  * NOTHING is invented. A macro the run did not produce is left as the
    original \R{name}/\Rrows{name} call, so it still renders red through
    resultmacros.tex. The script reports every one it left.
  * A bare '^' in a macro body (mag report does not escape it; results.tex is
    read under \catcode`^=12) is converted to \textasciicircum{} so the
    inlined text is safe in normal catcode. No other character is touched.
  * Nested \R inside a resolved body is resolved too (fixed point).
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

LAYER_ORDER = ("archive.tex", "results.tex", "tables.tex", "revision.tex",
                "ontology.tex", "confusion.tex", "overrides.tex")


def _find_layer(base: Path, name: str) -> Path | None:
    for c in (base / name, base / "results" / name):
        if c.is_file():
            return c
    return None


def _parse_defresults(text: str) -> dict:
    """name -> body, with balanced-brace body extraction."""
    out = {}
    i = 0
    tok = r"\defresult{"
    while True:
        j = text.find(tok, i)
        if j < 0:
            break
        k = j + len(tok)
        # read name up to '}'
        e = text.find("}", k)
        name = text[k:e]
        # body starts at the next '{'
        b = text.find("{", e)
        depth = 0
        p = b
        while p < len(text):
            ch = text[p]
            if ch == "\\":            # skip escaped char
                p += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        out[name] = text[b + 1:p]
        i = p + 1
    return out


def _fix_caret(body: str) -> str:
    # bare ^ (not \^) -> \textasciicircum{}
    return re.sub(r"(?<!\\)\^", r"\\textasciicircum{}", body)


def load_macros(base: Path) -> dict:
    macros = {}
    for name in LAYER_ORDER:
        p = _find_layer(base, name)
        if p is None:
            print(f"  layer absent (skipped): {name}", file=sys.stderr)
            continue
        d = _parse_defresults(p.read_text(encoding="utf-8"))
        macros.update(d)
        print(f"  layer {name}: {len(d)} macros", file=sys.stderr)
    return {k: _fix_caret(v) for k, v in macros.items()}


CALL = re.compile(r"\\R(rows)?\{([A-Za-z][A-Za-z0-9]*)\}")


def flatten(src: str, macros: dict, missing: set) -> str:
    def repl(m):
        rows, name = m.group(1), m.group(2)
        if name in macros:
            return macros[name]
        missing.add(name)
        return m.group(0)          # leave the call -> renders red, never faked
    prev = None
    out = src
    for _ in range(8):             # resolve nested \R to a fixed point
        out = CALL.sub(repl, out)
        if out == prev:
            break
        prev = out
    return out


def main(argv):
    if len(argv) < 3:
        print("usage: flatten_macros.py <macros-dir> <in.tex> <out.tex>")
        return 2
    base, infile, outfile = Path(argv[0]), Path(argv[1]), Path(argv[2])
    macros = load_macros(base)
    missing: set = set()
    text = infile.read_text(encoding="utf-8")
    n_calls = len(CALL.findall(text))
    out = flatten(text, macros, missing)
    outfile.write_text(out, encoding="utf-8")
    resolved = n_calls - len(CALL.findall(out))
    print(f"{infile.name}: {n_calls} \\R calls, {resolved} inlined, "
          f"{len(missing)} left as red placeholders (no completed value)")
    if missing:
        print("  left red: " + ", ".join(sorted(missing)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
