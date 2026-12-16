"""The 3.0.1 speed changes reproduce 3.0.0 exactly.

Each faster path is checked against the slower path it replaced, kept in the
package for exactly this purpose: equality of every array (values, order,
dtype) and of every reported number, not closeness.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from fixtures import detections, patient_table

from mag import _memo, diagnostics, evidence, stress
from mag.schema import ALL_CLASSES, UNINFECTED


def _random_fields(rng, n):
    out = []
    for _ in range(n):
        f = {}
        for c in ALL_CLASSES:
            r = rng.random()
            if r < 0.3:
                f[c] = rng.random(int(rng.integers(0, 6)))
            elif r < 0.35:
                f[c] = np.zeros(0)
        out.append(f)
    return out


def _same_view(a, b):
    assert a.n_fields == b.n_fields
    for name in ("scores", "per_field_max", "per_field_count"):
        for c in ALL_CLASSES:
            x, y = getattr(a, name)[c], getattr(b, name)[c]
            assert x.dtype == y.dtype and x.shape == y.shape
            assert np.array_equal(x, y)


def test_packed_view_equals_view_from_fields():
    rng = np.random.default_rng(1)
    for _ in range(200):
        fields = _random_fields(rng, int(rng.integers(0, 35)))
        fx = diagnostics._FieldIndex(fields, ALL_CLASSES)
        for k in (1, 5, 25):
            n = len(fields)
            pick = rng.choice(n, size=k, replace=False) if n > k else np.arange(n)
            _same_view(diagnostics._view_from_fields(
                "p", [fields[i] for i in pick], ALL_CLASSES, n_fields=len(pick)),
                fx.view("p", pick, ALL_CLASSES))


def test_fast_labels_equal_rule_apply():
    from mag.rules import RULES

    rng = np.random.default_rng(2)
    fast = diagnostics._fast_rules(["R0", "R4"])
    assert set(fast) == {"R0", "R4"}
    for _ in range(300):
        fields = _random_fields(rng, int(rng.integers(0, 30)))
        fx = diagnostics._FieldIndex(fields, ALL_CLASSES)
        n = len(fields)
        pick = rng.choice(n, size=min(n, 10), replace=False) if n else np.arange(0)
        lab = fx.labels(pick, ["R0", "R4"], fast)
        v = fx.view("p", pick, ALL_CLASSES)
        for rid in ("R0", "R4"):
            assert lab[rid] == RULES[rid].apply(v)["label"]


def _cohort():
    pts = patient_table(seed=3)
    det = detections(pts, "rtdetr", seed=3)
    truth = pts.set_index("patient_id")["truth"]
    return pts, det, truth


def test_field_curve_fast_path_equals_view_path(monkeypatch):
    pts, det, truth = _cohort()
    _memo.clear()
    fast = diagnostics._field_curve(det, pts, truth, ["R0", "R4", "R1"],
                                    condition="matched", reps=20, seed=4,
                                    min_fields=10)
    monkeypatch.setattr(diagnostics, "_fast_rules", lambda ids: {})
    slow = diagnostics._field_curve(det, pts, truth, ["R0", "R4", "R1"],
                                    condition="matched", reps=20, seed=4,
                                    min_fields=10)
    assert json.dumps(fast, sort_keys=True) == json.dumps(slow, sort_keys=True)


def test_stress_mixed_views_equal_view_from_fields(monkeypatch):
    """Diluted views built by gathering equal views built field by field."""
    pts, det, truth = _cohort()
    _memo.clear()
    got = stress._run(det, pts, truth, ["R0", "R4", "R5"], reps=5, seed=6)

    class _Slow(diagnostics._FieldIndex):
        # route every gather back through the original field-by-field builder
        def __init__(self, fields, classes):
            super().__init__(fields, classes)
            self._fields = fields

        __slots__ = ("_fields",)

        def view(self, pid, pick, classes):
            return diagnostics._view_from_fields(
                pid, [self._fields[i] for i in pick], classes, n_fields=len(pick))

    monkeypatch.setattr(diagnostics, "_FieldIndex", _Slow)
    ref = stress._run(det, pts, truth, ["R0", "R4", "R5"], reps=5, seed=6)
    # through JSON, because NaN (e.g. Kendall tau with no pairs) != NaN
    def dump(x):
        return json.dumps(x, sort_keys=True, default=str)
    assert dump(got.by_rule) == dump(ref.by_rule)
    assert dump(got.ordering) == dump(ref.ordering)


def test_condition_memo_returns_identical_frame_and_releases_tables():
    pts, det, truth = _cohort()
    a = evidence.apply_condition(det, "matched")
    b = evidence.apply_condition(det, "matched")
    assert a is b
    assert a.equals(evidence._apply_condition(det, "matched"))
    other = det.copy()
    c = evidence.apply_condition(other, "matched")
    assert c is not a and c.equals(a)
    del other, c
    evidence.apply_condition(det, "source")
    assert all(e[0]() is not None for e in evidence._CONDITION_MEMO)


def test_description_memo_is_keyed_by_content_and_copies(tmp_path):
    from mag import cache as cache_mod

    pts, det, truth = _cohort()
    sha = "0" * 64
    _memo.clear()
    # a table not registered through cache.load is never memoised
    assert diagnostics._desc_key("x", det, pts, truth, a=1) is None
    _memo.register_content(det, sha)
    k = diagnostics._desc_key("x", det, pts, truth, a=1)
    assert k is not None and k != diagnostics._desc_key("x", det, pts, truth, a=2)
    r1 = diagnostics.field_curve(det, pts, truth, ["R0"], condition="matched",
                                 reps=5, seed=1, min_fields=10)
    r1["by_rule"]["R0"] = "mutated by a caller"
    r2 = diagnostics.field_curve(det, pts, truth, ["R0"], condition="matched",
                                 reps=5, seed=1, min_fields=10)
    assert r2["by_rule"]["R0"] != "mutated by a caller"
    _memo.clear()


def test_r0_screen_never_disagrees_with_exact_sums():
    """The rounding-bounded screen either returns the exact call or defers."""
    from mag.rules import RULES

    rng = np.random.default_rng(9)
    fast = diagnostics._fast_rules(["R0"])
    deferred = decided = 0
    for t in range(400):
        fields = _random_fields(rng, int(rng.integers(0, 30)))
        # near-ties on purpose: copy one class's scores into another
        if t % 3 == 0:
            for f in fields:
                if "P_falciparum" in f:
                    f["P_vivax"] = f["P_falciparum"].copy()
        fx = diagnostics._FieldIndex(fields, ALL_CLASSES)
        n = len(fields)
        pick = rng.choice(n, size=min(n, 12), replace=False) if n else np.arange(0)
        quick = fx._r0_screen(pick, RULES["R0"], fast["R0"][2])
        exact = RULES["R0"].apply(fx.view("p", pick, ALL_CLASSES))["label"]
        if quick is None:
            deferred += 1
        else:
            decided += 1
            assert quick == exact
    assert decided > 100 and deferred > 10


def test_r0_screen_defers_on_non_finite_evidence():
    from mag.rules import RULES

    p = diagnostics._fast_rules(["R0"])["R0"][2]
    for fields in ([{"P_falciparum": np.array([np.inf])},
                    {"P_vivax": np.array([np.inf])}],
                   [{c: np.array([np.nan]) for c in ALL_CLASSES}]):
        fx = diagnostics._FieldIndex(fields, ALL_CLASSES)
        assert fx._r0_screen(np.arange(len(fields)), RULES["R0"], p) is None
