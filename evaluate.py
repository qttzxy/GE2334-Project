#!/usr/bin/env python3
"""
GE2340 Group 5, Phase 2 - validation and evaluation.

Two jobs:
  1. --structure-only : no ground truth needed. Checks that the skills table is
     well formed (200 unique SIDs, values strictly 0/1) and compares the label
     distribution with the cohort summary published in the specification.
  2. normal mode     : joins your predictions to reference_skills-v10.csv on SID,
     computes per-skill precision/recall/F1, exact-match rate, and writes the
     disagreement samples you need for the case study in the report.

Usage:
  python evaluate.py --predicted out/predicted_skills.csv --structure-only
  python evaluate.py --predicted out/predicted_skills.csv --reference reference_skills-v10.csv
"""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

SKILLS = [
    "Programming",
    "Vibe_Coding",
    "Data_Cleaning",
    "Data_Analysis",
    "Data_Visualization",
    "Presentation",
]

# Cohort summary published in the Phase 2 specification (200 students, 4.3-scale GPA).
SPEC_COUNTS = {
    "Presentation": 133,
    "Vibe_Coding": 105,
    "Data_Analysis": 89,
    "Data_Cleaning": 67,
    "Programming": 58,
    "Data_Visualization": 57,
}

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def label_of(row, skill, source):
    v = row.get(skill, "")
    if str(v).strip() not in {"0", "1"}:
        raise ValueError(f"{source} {row.get('SID')}: column {skill} has value {v!r}, expected 0/1")
    return int(str(v).strip())


def structure_check(pred_rows, students_path):
    problems = []
    sids = [r["SID"] for r in pred_rows]
    dup = [s for s, c in Counter(sids).items() if c > 1]
    if dup:
        problems.append(f"duplicate SIDs: {sorted(dup)[:10]}")
    if len(sids) != 200:
        problems.append(f"expected 200 rows, found {len(sids)}")
    if students_path and os.path.exists(students_path):
        source = {r["SID"] for r in read_csv(students_path)}
        missing = source - set(sids)
        extra = set(sids) - source
        if missing:
            problems.append(f"{len(missing)} students from students-v10.csv are missing, e.g. {sorted(missing)[:10]}")
        if extra:
            problems.append(f"{len(extra)} SIDs are not in students-v10.csv, e.g. {sorted(extra)[:10]}")

    counts = {s: 0 for s in SKILLS}
    for r in pred_rows:
        for s in SKILLS:
            try:
                counts[s] += label_of(r, s, "prediction")
            except ValueError as e:
                problems.append(str(e))

    print("=== STRUCTURE CHECK ===")
    print(f"rows: {len(pred_rows)}   unique SIDs: {len(set(sids))}")
    print(f"{'skill':<22}{'predicted':>10}{'spec':>8}{'delta':>8}")
    for s in SKILLS:
        d = counts[s] - SPEC_COUNTS[s]
        print(f"{s:<22}{counts[s]:>10}{SPEC_COUNTS[s]:>8}{d:>+8}")
    if problems:
        print("\nFAILED:")
        for p in problems:
            print("  -", p)
        return False
    print("\nStructure OK: 200 unique students, all labels are 0/1.")
    return True


def evaluate(pred_rows, ref_rows, tag=""):
    pred = {r["SID"]: r for r in pred_rows}
    ref = {r["SID"]: r for r in ref_rows}

    only_pred = sorted(set(pred) - set(ref))
    only_ref = sorted(set(ref) - set(pred))
    if only_pred or only_ref:
        print(f"WARNING: {len(only_pred)} SIDs only in predictions, {len(only_ref)} only in reference")
        if only_pred:
            print("  e.g. predictions:", only_pred[:10])
        if only_ref:
            print("  e.g. reference  :", only_ref[:10])

    common = sorted(set(pred) & set(ref))
    if not common:
        sys.exit("no overlapping SIDs - check the join key")

    stats = {s: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for s in SKILLS}
    exact = 0
    per_skill_correct = {s: 0 for s in SKILLS}
    disagreements = []

    for sid in common:
        row_p, row_r = pred[sid], ref[sid]
        all_ok = True
        wrong = []
        for s in SKILLS:
            p = label_of(row_p, s, "prediction")
            t = label_of(row_r, s, "reference")
            if p == t:
                per_skill_correct[s] += 1
            else:
                all_ok = False
                wrong.append(s)
            if p == 1 and t == 1:
                stats[s]["tp"] += 1
            elif p == 1 and t == 0:
                stats[s]["fp"] += 1
            elif p == 0 and t == 1:
                stats[s]["fn"] += 1
            else:
                stats[s]["tn"] += 1
        if all_ok:
            exact += 1
        else:
            disagreements.append((sid, wrong, row_p, row_r))

    print(f"\n=== EXTRACTION QUALITY (n={len(common)}) ===")
    print(f"{'skill':<22}{'TP':>4}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>8}{'Acc':>8}  FN means missed, FP means false alarm")
    macro_f1 = 0.0
    for s in SKILLS:
        st = stats[s]
        prec = st["tp"] / (st["tp"] + st["fp"]) if st["tp"] + st["fp"] else 0.0
        rec = st["tp"] / (st["tp"] + st["fn"]) if st["tp"] + st["fn"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        acc = per_skill_correct[s] / len(common)
        macro_f1 += f1 / len(SKILLS)
        print(f"{s:<22}{st['tp']:>4}{st['fp']:>5}{st['fn']:>5}{prec:>8.3f}{rec:>8.3f}{f1:>8.3f}{acc:>8.3f}")

    print(f"\nExact match (all six labels correct): {exact}/{len(common)} = {exact/len(common):.1%}")
    print(f"Macro F1: {macro_f1:.3f}")
    print(f"Students with at least one disagreement: {len(disagreements)}")

    by_skill = defaultdict(list)
    for sid, wrong, row_p, row_r in disagreements:
        for s in wrong:
            by_skill[s].append((sid, label_of(row_p, s, "pred"), label_of(row_r, s, "ref")))

    print("\n=== DISAGREEMENTS BY SKILL (first 3 each) ===")
    for s in SKILLS:
        items = by_skill.get(s, [])
        print(f"\n{s}  ({len(items)} disagree)")
        for sid, p, t in items[:3]:
            direction = "MISSED (pred 0, truth 1)" if p == 0 else "FALSE ALARM (pred 1, truth 0)"
            print(f"  {sid}  {direction}")

    write_report(pred_rows, ref_rows, common, stats, exact, per_skill_correct,
                 disagreements, by_skill, macro_f1, only_pred, only_ref, tag)
    return True


def write_report(pred_rows, ref_rows, common, stats, exact, per_skill_correct,
                 disagreements, by_skill, macro_f1, only_pred, only_ref, tag=""):
    out_md = os.path.join(HERE, "out", f"evaluation_report{tag}.md")
    out_csv = os.path.join(HERE, "out", f"disagreements{tag}.csv")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)

    lines = ["# Skill Extraction Evaluation Report", "",
             f"Students compared: **{len(common)}**", "",
             "| Skill | TP | FP | FN | Precision | Recall | F1 | Accuracy |",
             "|---|---|---|---|---|---|---|---|"]
    for s in SKILLS:
        st = stats[s]
        prec = st["tp"] / (st["tp"] + st["fp"]) if st["tp"] + st["fp"] else 0.0
        rec = st["tp"] / (st["tp"] + st["fn"]) if st["tp"] + st["fn"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        lines.append(f"| {s} | {st['tp']} | {st['fp']} | {st['fn']} | "
                     f"{prec:.3f} | {rec:.3f} | {f1:.3f} | {per_skill_correct[s]/len(common):.3f} |")
    lines += ["",
              f"- Exact match (all six labels correct): **{exact}/{len(common)} = {exact/len(common):.1%}**",
              f"- Macro F1: **{macro_f1:.3f}**",
              "- Interpretation: `FN` is a missed skill (label 0 where the truth is 1); "
              "`FP` is a false alarm (label 1 where the truth is 0). "
              "For team matching a missed skill hurts more than a false alarm, because "
              "the ILP may leave a team without coverage it actually had.", ""]
    if only_pred or only_ref:
        lines += [f"Join check: {len(only_pred)} SIDs only in predictions, {len(only_ref)} only in reference.", ""]

    lines += ["## Disagreements by skill", ""]
    for s in SKILLS:
        items = by_skill.get(s, [])
        lines.append(f"### {s} - {len(items)} disagree")
        if not items:
            lines += ["None.", ""]
            continue
        for sid, p, t in items[:40]:
            d = "missed (pred 0 / truth 1)" if p == 0 else "false alarm (pred 1 / truth 0)"
            lines.append(f"- {sid}: {d}")
        lines.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["SID", "skill", "predicted", "truth", "kind"])
        for sid, wrong, row_p, row_r in disagreements:
            for s in wrong:
                p, t = label_of(row_p, s, "pred"), label_of(row_r, s, "ref")
                w.writerow([sid, s, p, t, "missed" if p == 0 else "false_alarm"])

    print(f"\nreport    -> {os.path.relpath(out_md, HERE)}")
    print(f"cases     -> {os.path.relpath(out_csv, HERE)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicted", default=os.path.join(HERE, "out", "predicted_skills.csv"))
    ap.add_argument("--reference", default=None, help="reference_skills-v10.csv (ground truth)")
    ap.add_argument("--students", default=None, help="students-v10.csv, for the join check")
    ap.add_argument("--structure-only", action="store_true")
    ap.add_argument("--tag", default="", help="filename suffix, e.g. _v2 -> evaluation_report_v2.md")
    args = ap.parse_args()

    if not os.path.exists(args.predicted):
        sys.exit(f"predictions not found: {args.predicted}")
    pred_rows = read_csv(args.predicted)

    students = args.students
    if students is None:
        for cand in (r"students-v10.csv", os.path.join(HERE, "data", "students-v10.csv")):
            if os.path.exists(cand):
                students = cand
                break

    ok = structure_check(pred_rows, students)
    if args.structure_only:
        return

    if not args.reference or not os.path.exists(args.reference):
        print("\nNo reference file supplied, so no precision/recall yet.")
        print("Ask the data owner for reference_skills-v10.csv, then rerun with --reference.")
        return

    if not ok:
        print("\nRefusing to score a malformed prediction table. Fix the structure first.")
        return

    evaluate(pred_rows, read_csv(args.reference), args.tag)


if __name__ == "__main__":
    main()
