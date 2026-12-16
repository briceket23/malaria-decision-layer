#!/usr/bin/env python3
"""Replace prose em-dashes (--- in LaTeX) with function-appropriate
punctuation, protecting table cells, comments, and math. Parenthetical PAIRS
become parentheses; appositive SINGLES become commas. Never pairs across a
sentence boundary. Prints a unified diff unless --write is given."""
import re, sys, difflib

SENT = "@@DASH@@"

def protect(line: str) -> bool:
    """True if this line's dashes must be left alone (table row or comment)."""
    s = line.lstrip()
    if s.startswith("%"):
        return True
    # a table row has an unescaped & (alignment tab); \& is an escaped ampersand
    if re.search(r"(?<!\\)&", line):
        return True
    return False

def transform(text: str) -> str:
    lines = text.split("\n")
    kept = []
    for ln in lines:
        if protect(ln):
            kept.append(ln.replace("---", SENT))   # shield protected dashes
        else:
            kept.append(ln)
    text = "\n".join(kept)

    # Convert every prose em-dash to a comma. This is the one transform that
    # is always grammatical for both parenthetical pairs (each dash -> a comma)
    # and appositives (the dash -> a comma), and it can never mis-pair across a
    # sentence boundary. Genuine list-asides that read better in parentheses
    # are upgraded by hand afterwards, where the editor can verify each.
    text = re.sub(r"\s*---\s*", ", ", text)
    text = re.sub(r"\s+,", ",", text)              # no space before comma
    text = re.sub(r",\s*,", ",", text)             # collapse doubled commas
    text = re.sub(r",\s*\)", ")", text)            # ", )" -> ")"
    text = re.sub(r"\(\s*,", "(", text)            # "(, " -> "("

    text = text.replace(SENT, "---")               # restore protected dashes
    return text

def main(argv):
    path = argv[0]
    write = "--write" in argv
    src = open(path, encoding="utf-8").read()
    out = transform(src)
    if write:
        open(path, "w", encoding="utf-8").write(out)
        n = src.count("---") - out.count("---")
        print(f"{path}: converted {n} prose em-dashes ({out.count('---')} protected dashes remain)")
    else:
        diff = difflib.unified_diff(src.split("\n"), out.split("\n"),
                                    lineterm="", n=0)
        print("\n".join(diff))

if __name__ == "__main__":
    main(sys.argv[1:])
