r"""make_zenodo_bundle.py --- build the files for the Zenodo deposit of the
derived materials (cached detector outputs + analysis archive).

Run it on the computer that holds the detection caches, from the repository
root, with the project's virtual environment active:

    python analysis/make_zenodo_bundle.py --scan --caches D:/a D:/b      # which caches?
    python analysis/make_zenodo_bundle.py --caches data --manifests-only
    git add data/manifests && git commit -m "cache manifests"
    python analysis/make_zenodo_bundle.py --caches data --out zenodo_bundle

What it does, in order, and what it refuses:

1. Finds every detection cache under --caches: a directory holding
   `manifest_<checkpoint>.json` beside `detections_<checkpoint>.parquet`
   (or `.csv`). Shard directories (`_shards/`) are never packed.
2. Verifies every table against its manifest with the analysis engine's own
   loader (`mag.cache.load(..., verify=True)`). A table whose content no
   longer matches its manifest stops the script: a cache that cannot be
   verified must not be published.
3. Writes one ZIP per cache set (named after its directory, e.g.
   `detection_cache_test-zoom.zip`) holding the tables, their manifests and
   any small JSON/CSV provenance file found beside them.
4. Copies the manifests of every cache set into `data/manifests/<set>/` of
   the repository, so the cache-level hashes (including the test-zoom ones,
   which v3.2 does not yet publish) can be committed with the code.
5. Writes the analysis archive (`git archive HEAD`, the same file as
   Additional file 2) as `malaria-decision-layer_v3.2.zip`.
6. Writes `SHA256SUMS.txt` for every file in the bundle, `README_zenodo.md`
   and `zenodo_metadata.json` (fields for the Zenodo upload form).

Nothing is uploaded: the upload, the DOI reservation and the publication on
Zenodo are done by the authors in the Zenodo web interface.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "vendor" / "mag3.0.1" / "src"))

SOURCE_DOI = "10.5281/zenodo.8358829"
REPO_URL = "https://github.com/briceket23/malaria-decision-layer"
VERSION = "3.2"
SMALL_SUFFIXES = {".json", ".csv", ".txt", ".log"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cache_sets(root: Path) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    for man in sorted(root.rglob("manifest_*.json")):
        if "_shards" in man.parts:
            continue
        ck = man.stem[len("manifest_"):]
        d = man.parent
        if any((d / f"detections_{ck}{s}").exists() for s in (".parquet", ".csv")):
            sets.setdefault(str(d), []).append(ck)
    return sets


def verify_set(cache_dir: Path, checkpoints: list[str]) -> list[dict]:
    from mag import cache  # the engine's own integrity check
    out = []
    for ck in checkpoints:
        det, man = cache.load(cache_dir, ck, verify=True)
        out.append({"checkpoint": ck, "n_detections": int(len(det)),
                    "n_images": int(det["image_id"].nunique()),
                    "content_sha256": man.content_sha256,
                    "checkpoint_sha256": man.checkpoint_sha256,
                    "conf_floor": man.conf_floor, "nms": man.nms,
                    "imgsz": man.imgsz})
    return out


def pack_set(cache_dir: Path, label: str, out: Path) -> Path:
    target = out / f"detection_cache_{label}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:  # parquet is compressed
        for p in sorted(cache_dir.iterdir()):
            if p.is_file() and (p.name.startswith(("detections_", "manifest_"))
                                or (p.suffix in SMALL_SUFFIXES and p.stat().st_size < 5_000_000)):
                z.write(p, f"{label}/{p.name}")
    return target


def git_archive(out: Path) -> Path | None:
    target = out / f"malaria-decision-layer_v{VERSION}.zip"
    try:
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(["git", "archive", "--format=zip",
                        f"--prefix=malaria-decision-layer_v{VERSION}/", "-o", str(target), "HEAD"],
                       cwd=REPO, check=True)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            print("  WARNING: the working tree has uncommitted changes; the archive "
                  "holds the last commit only. Commit first if they belong in it.")
        print(f"  analysis archive: git archive of {commit}")
        return target
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"  analysis archive NOT written (git unavailable: {exc}); add "
              "Additional file 2 to the deposit by hand.")
        return None


def reference_hashes() -> dict[str, dict[str, str]]:
    """Content hashes of the caches that produced the reported results, as
    recorded in this release: data/manifest_*.json (test images) and
    results_cap3000/provenance.json (detection-limit arm). The test-zoom
    caches have no recorded content hash in v3.2."""
    ref: dict[str, dict[str, str]] = {"test": {}, "test_cap3000": {}}
    for m in sorted((REPO / "data").glob("manifest_*.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        ref["test"][d["checkpoint"]] = d["content_sha256"]
    prov = REPO / "results_cap3000" / "provenance.json"
    if prov.exists():
        for ck, o in json.loads(prov.read_text(encoding="utf-8")).get("origins", {}).items():
            ref["test_cap3000"][ck] = o["content_sha256"]
    return ref


def match_status(label: str, ck: str, content: str, ref: dict) -> str:
    """MATCH: same content as the cache behind the reported results.
    DIFFERENT: a reference exists for this set and checkpoint and differs.
    NO-REFERENCE: nothing recorded to compare with (e.g. test-zoom)."""
    known = {k: v for r in ref.values() for k, v in r.items()}
    for setname, r in ref.items():
        if label.endswith(setname) and ck in r:
            return "MATCH" if r[ck] == content else "DIFFERENT"
    if content in {v for r in ref.values() for v in r.values()}:
        return "MATCH"
    return "NO-REFERENCE"


def scan(roots: list[Path]) -> int:
    """List every cache under the given roots with its manifest's content hash
    and whether it is the cache behind the reported results. Reads manifests
    only (fast); the full verification happens when the bundle is built."""
    ref = reference_hashes()
    found = 0
    for root in roots:
        for d, cks in find_cache_sets(root).items():
            d = Path(d)
            for ck in cks:
                m = json.loads((d / f"manifest_{ck}.json").read_text(encoding="utf-8"))
                st = match_status(d.name, ck, m.get("content_sha256", ""), ref)
                found += 1
                print(f"{st:13s} {d}  [{ck}]  n={m.get('n_detections', '?'):>9}  "
                      f"content={m.get('content_sha256', '')[:12]}  created={m.get('created_utc', '?')}")
    if not found:
        print("no cache found under: " + ", ".join(map(str, roots)))
    print("\nMATCH = the cache that produced the reported results. Use the directory whose "
          "test/ and test_cap3000/ caches all show MATCH (its test-zoom/ shows NO-REFERENCE).")
    return 0


def metadata(sets_info: dict) -> dict:
    lines = ["Derived materials for the article 'From Detector Checkpoints to Patient-Level "
             "Calls: Inference Configuration and Reproducibility in Automated Malaria "
             "Microscopy' (BMC Medical Informatics and Decision Making, under revision).",
             "", "Contents:",
             f"- malaria-decision-layer_v{VERSION}.zip: analysis code (MIT), per-patient calls, "
             "frozen results, verification logs and SHA-256 manifest (identical to Additional "
             "file 2 of the article).",
             "- detection_cache_<set>.zip: the cached outputs of the three detectors released "
             f"with Plasmodium-v1 (doi:{SOURCE_DOI}), cached once at a 0.001 confidence floor "
             "with suppression disabled, each with its manifest (checkpoint SHA-256, settings, "
             "content hash) verified by the analysis engine before packing:"]
    for label, rows in sets_info.items():
        for r in rows:
            lines.append(f"  {label} / {r['checkpoint']}: {r['n_detections']:,} detections on "
                         f"{r['n_images']:,} fields; content_sha256 {r['content_sha256']}")
    lines += ["", f"Source images, annotations and checkpoints are NOT redistributed; obtain "
              f"them from doi:{SOURCE_DOI} (CC BY 4.0).",
              "Verify file integrity with SHA256SUMS.txt (sha256sum -c SHA256SUMS.txt)."]
    return {
        "upload_type": "dataset",
        "title": "Cached detector outputs and analysis archive for 'From Detector Checkpoints "
                 "to Patient-Level Calls' (release v3.2)",
        "version": VERSION,
        "description": "\n".join(lines),
        "creators": [
            {"name": "Fomazou Tchinda, Cyrille Brice", "orcid": "0009-0005-5176-3934",
             "affiliation": "Laboratory of Methods, National Higher Polytechnic School of "
                            "Douala, University of Douala, Cameroon"},
            {"name": "Offole, Florence",
             "affiliation": "Laboratory of Mechanics and Materials (LaMM), National Higher "
                            "Polytechnic School of Douala, University of Douala, Cameroon"},
            {"name": "Essola, Dieudonné",
             "affiliation": "Laboratory of Mechanics and Materials (LaMM), National Higher "
                            "Polytechnic School of Douala, University of Douala, Cameroon"},
            {"name": "Onana Akoa, François Anicet",
             "affiliation": "Faculty of Health Sciences, Catholic University of Central "
                            "Africa, Yaoundé, Cameroon"}],
        "license": "cc-by-4.0",
        "keywords": ["malaria microscopy", "object detection", "patient-level aggregation",
                     "reproducibility", "RT-DETR", "YOLO", "Plasmodium-v1"],
        "related_identifiers": [
            {"identifier": SOURCE_DOI, "relation": "isDerivedFrom", "scheme": "doi"},
            {"identifier": REPO_URL, "relation": "isSupplementTo", "scheme": "url"}],
        "notes": "Code inside the analysis archive is MIT-licensed; derived data CC BY 4.0. "
                 "Check the creators' names, affiliations and ORCIDs before publishing.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--caches", default="data", nargs="+",
                    help="directory searched for caches (several allowed with --scan)")
    ap.add_argument("--scan", action="store_true",
                    help="only list the caches found and whether they match the reported ones")
    ap.add_argument("--allow-unmatched", action="store_true",
                    help="pack a test or test_cap3000 cache even if its content differs from the "
                         "release manifests (not recommended)")
    ap.add_argument("--out", default="zenodo_bundle", help="output directory (created)")
    ap.add_argument("--no-archive", action="store_true", help="skip git archive")
    ap.add_argument("--manifests-only", action="store_true",
                    help="only verify the caches and copy their manifests to data/manifests/ "
                         "(run this first, commit the manifests, then build the bundle)")
    a = ap.parse_args(argv)

    if a.scan:
        return scan([Path(c).resolve() for c in a.caches])
    if len(a.caches) != 1:
        print("REFUSED: give one --caches directory when building (several only with --scan)")
        return 2
    root, out = Path(a.caches[0]).resolve(), Path(a.out).resolve()
    sets = find_cache_sets(root)
    ref = reference_hashes()
    for d, cks in sets.items():
        for ck in cks:
            m = json.loads((Path(d) / f"manifest_{ck}.json").read_text(encoding="utf-8"))
            st = match_status(Path(d).name, ck, m.get("content_sha256", ""), ref)
            print(f"  {st:13s} {Path(d).name}/{ck}")
            if st == "DIFFERENT" and not a.allow_unmatched:
                print(f"REFUSED: {d} holds a '{ck}' cache whose content differs from the one "
                      "behind the reported results (release manifests). Point --caches at the "
                      "directory used for the reported run (find it with --scan).")
                return 4
    if not sets:
        print(f"REFUSED: no detection cache (manifest_*.json beside detections_*) under {root}")
        return 2
    if a.manifests_only:
        for d, cks in sets.items():
            d = Path(d)
            label = d.relative_to(root).as_posix().replace("/", "_") or d.name
            try:
                rows = verify_set(d, cks)
            except Exception as exc:
                print(f"REFUSED: cache {d} failed verification: {exc}")
                return 3
            mdir = REPO / "data" / "manifests" / label
            mdir.mkdir(parents=True, exist_ok=True)
            for r in rows:
                shutil.copy2(d / f"manifest_{r['checkpoint']}.json",
                             mdir / f"manifest_{r['checkpoint']}.json")
                print(f"  {label}/{r['checkpoint']}: {r['n_detections']:,} detections, "
                      f"content_sha256 {r['content_sha256']}")
        print("Manifests copied to data/manifests/; commit them, then rerun without "
              "--manifests-only to build the bundle.")
        return 0
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} is not empty; remove it or choose another --out")
        return 2
    out.mkdir(parents=True, exist_ok=True)

    info: dict[str, list[dict]] = {}
    for d, cks in sets.items():
        d = Path(d)
        label = d.relative_to(root).as_posix().replace("/", "_") or d.name
        print(f"-- {label}: {', '.join(cks)}")
        try:
            rows = verify_set(d, cks)
        except Exception as exc:  # the engine's IntegrityError and friends
            print(f"REFUSED: cache {d} failed verification: {exc}")
            return 3
        for r in rows:
            print(f"  {r['checkpoint']}: {r['n_detections']:,} detections, {r['n_images']:,} "
                  f"fields, content {r['content_sha256'][:12]} OK")
        info[label] = rows
        z = pack_set(d, label, out)
        print(f"  wrote {z.name} ({z.stat().st_size / 1e6:,.1f} MB)")
        mdir = REPO / "data" / "manifests" / label
        mdir.mkdir(parents=True, exist_ok=True)
        for ck in cks:
            shutil.copy2(d / f"manifest_{ck}.json", mdir / f"manifest_{ck}.json")
        print(f"  manifests copied to {mdir.relative_to(REPO)}/ (commit them)")

    if not a.no_archive:
        git_archive(out)

    (out / "zenodo_metadata.json").write_text(json.dumps(metadata(info), indent=1,
                                                         ensure_ascii=False), encoding="utf-8")
    (out / "cache_summary.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    readme = metadata(info)["description"]
    (out / "README_zenodo.md").write_text(
        f"# {metadata(info)['title']}\n\n{readme}\n\nBuilt "
        f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}.\n", encoding="utf-8")
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(out.iterdir())
            if p.is_file() and p.name != "SHA256SUMS.txt"]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"\nBundle ready in {out}:")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:55s} {p.stat().st_size / 1e6:10,.1f} MB")
    print("\nNext: Zenodo > New upload > Reserve DOI; upload every file above; copy the\n"
          "fields from zenodo_metadata.json; send the reserved DOI so the manuscript\n"
          "and letter can cite it; publish when the article is accepted or earlier.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
