"""Command-line interface.

    prede calibrate development.csv -o thresholds.json    # closed-loop development set -> thresholds
    prede decide thresholds.json candidates.csv           # offline deviations -> accept / reject / defer
    prede score thresholds.json results.csv               # decisions vs. closed-loop outcomes
    prede label 97/100 92/100                             # label a single configuration
    prede deviation dump.npz                              # deviation from saved action chunks

CSV inputs have a header row; blank lines and lines starting with ``#`` are ignored.

* development and results files: ``name, deviation, successes, episodes`` and,
  per row, ``ref_successes, ref_episodes`` (or one reference for all rows with
  ``--reference K/N``);
* candidate files: ``name, deviation`` (other columns are ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .calibration import Thresholds, calibrate
from .decision import decide, score, summarize
from .deviation import mean_abs_component_deviation
from .labels import EPS_A, EPS_R, Z, label, observed_loss, two_proportion_se
from .ordering import contradictions


class InputError(Exception):
    """A problem with the user's input files or arguments."""


# ----------------------------------------------------------------------------- parsing helpers
def _counts(text: str) -> Tuple[int, int]:
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected successes/episodes such as 97/100, got {text!r}")
    if n <= 0 or not 0 <= k <= n:
        raise argparse.ArgumentTypeError(f"invalid success count {text!r}")
    return k, n


def _fraction(text: str) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"expected a number such as 0.01, got {text!r}")


def _read_csv(path: str) -> List[dict]:
    if path == "-":
        lines = sys.stdin.read().splitlines()
    else:
        if not os.path.isfile(path):
            raise InputError(f"file not found: {path}")
        with open(path, newline="") as fh:
            lines = fh.read().splitlines()
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    rows = []
    for raw in csv.DictReader(lines):
        rows.append({(k or "").strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()})
    if not rows:
        raise InputError(f"{path}: no rows")
    return rows


def _field(row: dict, key: str, path: str, i: int, cast):
    value = row.get(key)
    if value in (None, ""):
        raise InputError(f"{path}, row {i}: missing value for column '{key}'")
    try:
        return cast(value)
    except ValueError:
        raise InputError(f"{path}, row {i}: cannot read {key}={value!r}")


def _outcomes(path: str, reference: Optional[Tuple[int, int]]) -> List[dict]:
    out = []
    for i, r in enumerate(_read_csv(path), 1):
        name = r.get("name") or f"row{i}"
        if r.get("ref_successes") not in (None, "") or r.get("ref_episodes") not in (None, ""):
            ref = (_field(r, "ref_successes", path, i, int), _field(r, "ref_episodes", path, i, int))
        elif reference is not None:
            ref = reference
        else:
            raise InputError(f"{path}, row {i} ({name}): no reference counts; add ref_successes and "
                             "ref_episodes columns or pass --reference K/N")
        out.append({
            "name": name,
            "deviation": _field(r, "deviation", path, i, float),
            "successes": _field(r, "successes", path, i, int),
            "episodes": _field(r, "episodes", path, i, int),
            "ref_successes": ref[0],
            "ref_episodes": ref[1],
        })
    return out


def _candidates(items: Sequence[str]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for item in items:
        if item == "-" or os.path.isfile(item):
            for i, r in enumerate(_read_csv(item), 1):
                out.append((r.get("name") or f"row{i}", _field(r, "deviation", item, i, float)))
        elif "=" in item:
            name, value = item.rsplit("=", 1)
            try:
                out.append((name.strip(), float(value)))
            except ValueError:
                raise InputError(f"cannot read deviation in {item!r}")
        else:
            try:
                out.append((item, float(item)))
            except ValueError:
                raise InputError(f"{item!r} is neither a file, NAME=DEVIATION, nor a number")
    return out


def _load_thresholds(spec: str) -> Tuple[Thresholds, dict]:
    """A JSON file written by `prede calibrate`, or two numbers 'ACC,REJ'."""
    if os.path.isfile(spec):
        with open(spec) as fh:
            meta = json.load(fh)
        try:
            return Thresholds(acc=meta.get("acc"), rej=meta.get("rej")), meta
        except AttributeError:
            raise InputError(f"{spec}: not a thresholds file")
    parts = spec.split(",")
    if len(parts) == 2:
        try:
            acc, rej = (float(p) for p in parts)
        except ValueError:
            raise InputError(f"cannot read thresholds {spec!r}")
        return Thresholds(acc=acc, rej=rej), {}
    raise InputError(f"thresholds must be a file from `prede calibrate` or 'ACC,REJ', got {spec!r}")


def _rule(args, meta: Optional[dict] = None) -> Tuple[Fraction, Fraction, float]:
    meta = meta or {}
    eps_a = args.eps_a if args.eps_a is not None else Fraction(meta.get("eps_a", EPS_A))
    eps_r = args.eps_r if args.eps_r is not None else Fraction(meta.get("eps_r", EPS_R))
    z = args.z if args.z is not None else float(meta.get("z", Z))
    if not eps_a < eps_r:
        raise InputError("--eps-a must be smaller than --eps-r")
    return eps_a, eps_r, z


def _add_labels(rows: List[dict], eps_a: Fraction, eps_r: Fraction, z: float) -> None:
    for r in rows:
        counts = (r["ref_successes"], r["ref_episodes"], r["successes"], r["episodes"])
        try:
            r["loss_pp"] = round(float(observed_loss(*counts)) * 100, 4)
            r["label"] = label(*counts, eps_a=eps_a, eps_r=eps_r, z=z)
        except ValueError as e:
            raise InputError(f"{r['name']}: {e}")


# ----------------------------------------------------------------------------- output helpers
def _fmt_dev(d: Optional[float]) -> str:
    return "-" if d is None else f"{d:.6g}"


def _table(header: Sequence[str], rows: Sequence[Sequence], right: Sequence[int] = ()) -> str:
    cells = [[str(c) for c in row] for row in rows]
    widths = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(header)]

    def line(vals):
        return "  ".join(v.rjust(w) if i in right else v.ljust(w)
                         for i, (v, w) in enumerate(zip(vals, widths))).rstrip()

    return "\n".join([line(header), "  ".join("-" * w for w in widths)] + [line(r) for r in cells])


def _outcome_cells(r: dict) -> list:
    return [r["name"], _fmt_dev(r["deviation"]), f"{r['successes']}/{r['episodes']}",
            f"{r['ref_successes']}/{r['ref_episodes']}", f"{r['loss_pp']:+.2f}", r["label"]]


def _rule_text(eps_a: Fraction, eps_r: Fraction, z: float) -> str:
    return (f"acceptable: loss <= {float(eps_a) * 100:g} pp; degraded: loss >= {float(eps_r) * 100:g} pp "
            f"and > {z:g} SE; unresolved otherwise")


# ----------------------------------------------------------------------------- commands
def cmd_label(args) -> int:
    eps_a, eps_r, z = _rule(args)
    (k0, n0), (k, n) = args.reference, args.candidate
    loss = float(observed_loss(k0, n0, k, n))
    se = two_proportion_se(k0, n0, k, n)
    print(f"reference {k0}/{n0} ({100 * k0 / n0:.2f}%), candidate {k}/{n} ({100 * k / n:.2f}%)")
    print(f"loss {100 * loss:+.2f} pp, {z:g} SE = {100 * z * se:.2f} pp")
    print(label(k0, n0, k, n, eps_a=eps_a, eps_r=eps_r, z=z))
    return 0


def cmd_calibrate(args) -> int:
    eps_a, eps_r, z = _rule(args)
    rows = _outcomes(args.development, args.reference)
    _add_labels(rows, eps_a, eps_r, z)
    rows.sort(key=lambda r: r["deviation"])
    print(_table(["configuration", "deviation", "success", "reference", "loss (pp)", "label"],
                 [_outcome_cells(r) for r in rows], right=(1, 2, 3, 4)))
    print(f"\nlabels: {_rule_text(eps_a, eps_r, z)}")
    t = calibrate((r["deviation"], r["label"]) for r in rows)
    print(f"\nacceptance threshold  delta_acc = {_fmt_dev(t.acc)}   (largest deviation among acceptable)")
    print(f"rejection threshold   delta_rej = {_fmt_dev(t.rej)}   (smallest deviation among degraded)")
    bad = contradictions((r["name"], r["deviation"], r["label"]) for r in rows)
    if bad:
        print("\nlabel-ordering contradictions (an acceptable configuration at or above a degraded one):")
        for a, d in bad:
            print(f"  {a}  >=  {d}")
        print("The single-crossing hypothesis fails on this development set; every candidate will be deferred.")
    elif not t.valid:
        missing = [k for k, v in (("acceptable", t.acc), ("degraded", t.rej)) if v is None]
        print(f"\nno {' or '.join(missing)} development configuration yet: every candidate will be deferred.")
    else:
        print(f"\ncandidates with deviation <= {t.acc:.6g} are accepted, >= {t.rej:.6g} rejected, others deferred.")
    if args.output:
        result = {"prede_version": __version__, "acc": t.acc, "rej": t.rej, "valid": t.valid,
                  "eps_a": str(eps_a), "eps_r": str(eps_r), "z": z, "development": rows}
        with open(args.output, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.output}")
    return 0


def cmd_decide(args) -> int:
    t, _ = _load_thresholds(args.thresholds)
    cands = _candidates(args.candidates)
    if not cands:
        raise InputError("no candidates given")
    decisions = [(name, dev, decide(dev, t)) for name, dev in cands]
    print(f"thresholds: delta_acc = {_fmt_dev(t.acc)}, delta_rej = {_fmt_dev(t.rej)}"
          + ("" if t.valid else "  (not valid: every candidate is deferred)"))
    print(_table(["candidate", "deviation", "decision"], [(n, _fmt_dev(d), c) for n, d, c in decisions],
                 right=(1,)))
    counts = Counter(c for _, _, c in decisions)
    print(f"\n{counts['accept']} accept, {counts['reject']} reject, {counts['defer']} defer "
          "(deferred candidates need closed-loop evaluation)")
    if args.output:
        with open(args.output, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "deviation", "decision"])
            w.writerows(decisions)
        print(f"wrote {args.output}")
    return 0


def cmd_score(args) -> int:
    t, meta = _load_thresholds(args.thresholds)
    eps_a, eps_r, z = _rule(args, meta)
    rows = _outcomes(args.results, args.reference)
    _add_labels(rows, eps_a, eps_r, z)
    for r in rows:
        r["decision"] = decide(r["deviation"], t)
        r["score"] = score(r["decision"], r["label"])
    print(f"thresholds: delta_acc = {_fmt_dev(t.acc)}, delta_rej = {_fmt_dev(t.rej)}")
    print(_table(["candidate", "deviation", "success", "reference", "loss (pp)", "label", "decision", "score"],
                 [_outcome_cells(r) + [r["decision"], r["score"]] for r in rows], right=(1, 2, 3, 4)))
    s = summarize((r["decision"], r["label"]) for r in rows)
    print(f"\n{s['issued']} of {s['candidates']} candidates received a decision "
          f"(coverage {100 * s['coverage']:.1f}%): {s['matched']} matched, {s['contradictions']} contradicted, "
          f"{s['issued_unresolved']} with an unresolved outcome.")
    if s["deferred"]:
        labels = ", ".join(f"{v} {k}" for k, v in sorted(s["deferred_labels"].items()))
        print(f"{s['deferred']} deferred ({labels}).")
    if args.output:
        with open(args.output, "w") as fh:
            json.dump({"summary": s, "candidates": rows}, fh, indent=2)
        print(f"wrote {args.output}")
    return 0


def _load_array(path: str, key: Optional[str]) -> np.ndarray:
    if not os.path.isfile(path):
        raise InputError(f"file not found: {path}")
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.ndarray):
        return data
    with data:
        names = data.files
        if key is not None and key in names:
            return data[key]
        if len(names) == 1:
            return data[names[0]]
    raise InputError(f"{path} holds several arrays {names}; choose one with --ref-key/--cand-key")


def cmd_deviation(args) -> int:
    if len(args.arrays) == 1:
        path = args.arrays[0]
        if not os.path.isfile(path):
            raise InputError(f"file not found: {path}")
        data = np.load(path, allow_pickle=False)
        if isinstance(data, np.ndarray):
            raise InputError(f"{path} holds one array; give a reference file and a candidate file")
        with data:
            missing = [k for k in (args.ref_key, args.cand_key) if k not in data.files]
            if missing:
                raise InputError(f"{path} has arrays {data.files}, not {missing}")
            ref, cand = data[args.ref_key], data[args.cand_key]
    elif len(args.arrays) == 2:
        ref, cand = _load_array(args.arrays[0], args.ref_key), _load_array(args.arrays[1], args.cand_key)
    else:
        raise InputError("give one .npz with reference and candidate arrays, or two array files")
    try:
        dev = mean_abs_component_deviation(ref, cand, components=args.components)
    except (ValueError, IndexError) as e:
        raise InputError(str(e))
    print(f"{dev:.6g}")
    return 0


# ----------------------------------------------------------------------------- entry point
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prede",
        description="PreDE: predict quantization-induced task degradation from offline action deviation.")
    p.add_argument("--version", action="version", version=f"prede {__version__}")
    sub = p.add_subparsers(dest="command", metavar="command")
    sub.required = True

    def rule_options(sp, note=""):
        sp.add_argument("--eps-a", type=_fraction, default=None,
                        help=f"largest loss labelled acceptable, as a fraction (default 0.01 = 1 pp{note})")
        sp.add_argument("--eps-r", type=_fraction, default=None,
                        help=f"smallest loss that can be labelled degraded (default 0.02 = 2 pp{note})")
        sp.add_argument("--z", type=float, default=None,
                        help=f"standard errors a degraded loss must exceed (default 2{note})")

    sp = sub.add_parser("calibrate", help="label development configurations and compute the two thresholds")
    sp.add_argument("development", help="CSV: name, deviation, successes, episodes[, ref_successes, ref_episodes]")
    sp.add_argument("--reference", type=_counts, metavar="K/N", help="reference successes/episodes for all rows")
    sp.add_argument("-o", "--output", help="write thresholds and labels to this JSON file")
    rule_options(sp)
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("decide", help="accept, reject, or defer candidates from their offline deviation")
    sp.add_argument("thresholds", help="JSON file from `prede calibrate`, or 'ACC,REJ'")
    sp.add_argument("candidates", nargs="+", help="CSV files with name and deviation columns, NAME=DEVIATION, or numbers")
    sp.add_argument("-o", "--output", help="write the decisions to this CSV file")
    sp.set_defaults(func=cmd_decide)

    sp = sub.add_parser("score", help="compare decisions with the candidates' closed-loop outcomes")
    sp.add_argument("thresholds", help="JSON file from `prede calibrate`, or 'ACC,REJ'")
    sp.add_argument("results", help="CSV: name, deviation, successes, episodes[, ref_successes, ref_episodes]")
    sp.add_argument("--reference", type=_counts, metavar="K/N", help="reference successes/episodes for all rows")
    sp.add_argument("-o", "--output", help="write the scored candidates to this JSON file")
    rule_options(sp, note=", or the values stored by `prede calibrate`")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("label", help="label one configuration from success counts")
    sp.add_argument("reference", type=_counts, metavar="REF_K/N", help="reference successes/episodes, e.g. 97/100")
    sp.add_argument("candidate", type=_counts, metavar="K/N", help="candidate successes/episodes, e.g. 92/100")
    rule_options(sp)
    sp.set_defaults(func=cmd_label)

    sp = sub.add_parser("deviation", help="mean absolute action deviation from saved action chunks")
    sp.add_argument("arrays", nargs="+",
                    help="one .npz with reference and candidate arrays (as written by the adapters' dump option), "
                         "or a reference and a candidate .npy/.npz file; arrays have shape (M, H, d)")
    sp.add_argument("--ref-key", default="ref", help="reference array name inside .npz files (default: ref)")
    sp.add_argument("--cand-key", default="q", help="candidate array name inside .npz files (default: q)")
    sp.add_argument("--components", type=int, nargs="+", help="action components to include, e.g. 0 1 2")
    sp.set_defaults(func=cmd_deviation)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except InputError as e:
        print(f"prede {args.command}: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
