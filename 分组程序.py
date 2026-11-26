#!/usr/bin/env python3
"""ILP assignment of the v10 synthetic cohort to 50 teams of four."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

# A local optional vendor folder is useful for a one-off run. Normal users can
# instead install the dependency listed in requirements.txt.
VENDOR = Path(__file__).resolve().parent / ".vendor"
if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))

try:
    import pulp
except ImportError as exc:
    raise SystemExit("PuLP is required. Install it with: python -m pip install -r phase2_c/requirements.txt") from exc


SKILLS = [
    "Programming",
    "Vibe_Coding",
    "Data_Cleaning",
    "Data_Analysis",
    "Data_Visualization",
    "Presentation",
]
TEAM_COUNT = 50
TEAM_SIZE = 4


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"{path}: missing CSV header")
        return [{(key or "").strip(): (value or "").strip()
                 for key, value in row.items()} for row in reader]


def index_by_id(rows: list[dict[str, str]], path: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for line, row in enumerate(rows, start=2):
        sid = row.get("SID", "")
        if not sid:
            raise ValueError(f"{path}:{line}: blank SID")
        if sid in result:
            raise ValueError(f"{path}:{line}: duplicate SID {sid!r}")
        result[sid] = row
    return result


def load_inputs(students_path: Path, skill_path: Path) -> list[dict]:
    student_rows = index_by_id(read_csv(students_path), students_path)
    skill_rows = index_by_id(read_csv(skill_path), skill_path)
    if len(student_rows) != TEAM_COUNT * TEAM_SIZE:
        raise ValueError(f"expected 200 unique students; found {len(student_rows)}")
    if set(student_rows) != set(skill_rows):
        missing = sorted(set(student_rows) - set(skill_rows))
        extra = sorted(set(skill_rows) - set(student_rows))
        raise ValueError(f"SID mismatch; missing skill rows={missing[:8]}, extra skill rows={extra[:8]}")

    students = []
    for sid, row in student_rows.items():
        try:
            gpa = float(row["GPA"])
            year = int(row["Year"])
        except (KeyError, ValueError):
            raise ValueError(f"student {sid}: GPA must be numeric and Year must be an integer")
        if not math.isfinite(gpa) or not 1.6 <= gpa <= 4.3:
            raise ValueError(f"student {sid}: GPA {gpa} is outside the v10 1.6-4.3 range")
        if not 1 <= year <= 4:
            raise ValueError(f"student {sid}: Year {year} is outside 1-4")
        skills = {}
        for skill in SKILLS:
            raw = skill_rows[sid].get(skill, "")
            if raw not in {"0", "1"}:
                raise ValueError(f"student {sid}: {skill!r} must be 0 or 1; got {raw!r}")
            skills[skill] = int(raw)
        students.append({
            "SID": sid,
            "Major": row.get("Major", ""),
            "Year": year,
            "GPA": gpa,
            "Skills_Description": row.get("Skills_Description", ""),
            "skills": skills,
        })
    return sorted(students, key=lambda student: student["SID"])


def coverage_metrics(assignments: list[dict], skill_labels: dict[str, dict[str, int]]) -> dict:
    teams: dict[str, list[dict]] = defaultdict(list)
    for assignment in assignments:
        teams[assignment["team_id"]].append(assignment)
    skill_teams = {
        skill: sum(any(skill_labels[m["SID"]][skill] == 1 for m in members)
                   for members in teams.values())
        for skill in SKILLS
    }
    complete = sum(all(any(skill_labels[m["SID"]][skill] == 1 for m in members)
                       for skill in SKILLS) for members in teams.values())
    return {
        "covered_team_skill_pairs": sum(skill_teams.values()),
        "covered_teams_by_skill": skill_teams,
        "teams_with_all_six_skills": complete,
    }


def skill_map(path: Path) -> dict[str, dict[str, int]]:
    indexed = index_by_id(read_csv(path), path)
    result = {}
    for sid, row in indexed.items():
        result[sid] = {}
        for skill in SKILLS:
            result[sid][skill] = int(row[skill])
    return result


def extract_assignments(data: list[dict], x) -> list[dict]:
    assignments = []
    for i, student in enumerate(data):
        chosen = [g for g in range(TEAM_COUNT)
                  if pulp.value(x[i][g]) is not None and pulp.value(x[i][g]) > 0.5]
        if len(chosen) != 1:
            raise RuntimeError(f"solver did not return one team for {student['SID']}")
        team = chosen[0]
        assignments.append({
            "team_id": f"T{team + 1:02d}",
            "SID": student["SID"],
            "Major": student["Major"],
            "Year": student["Year"],
            "GPA": student["GPA"],
            **student["skills"],
        })
    return assignments


def verify_assignments(assignments: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in assignments:
        groups[row["team_id"]].append(row)
    if len(assignments) != TEAM_COUNT * TEAM_SIZE:
        raise RuntimeError(f"expected 200 assignments, got {len(assignments)}")
    if len({row["SID"] for row in assignments}) != len(assignments):
        raise RuntimeError("duplicate SID in final roster")
    if len(groups) != TEAM_COUNT or any(len(members) != TEAM_SIZE for members in groups.values()):
        raise RuntimeError("final roster is not exactly 50 teams of four")

    variances, ranges = [], []
    for members in groups.values():
        gpas = [float(member["GPA"]) for member in members]
        mean = sum(gpas) / TEAM_SIZE
        variances.append(sum((gpa - mean) ** 2 for gpa in gpas) / TEAM_SIZE)
        ranges.append(max(gpas) - min(gpas))
    return {
        "student_count": len(assignments),
        "team_count": len(groups),
        "team_size": TEAM_SIZE,
        "all_students_assigned_once": True,
        "mean_within_team_gpa_population_variance": round(sum(variances) / len(variances), 6),
        "mean_within_team_gpa_range": round(sum(ranges) / len(ranges), 6),
    }


def run_model(data: list[dict], *, time_limit: int, solver_msg: bool) -> tuple[list[dict], dict]:
    students = range(len(data))
    teams = range(TEAM_COUNT)
    model = pulp.LpProblem("GE2340_Group5_TeamAssignment", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("assign", (students, teams), cat=pulp.LpBinary)
    covered = pulp.LpVariable.dicts("covered", (teams, SKILLS), cat=pulp.LpBinary)

    # Hard assignment constraints.
    for i in students:
        model += pulp.lpSum(x[i][g] for g in teams) == 1, f"one_team_{i}"
    for g in teams:
        model += pulp.lpSum(x[i][g] for i in students) == TEAM_SIZE, f"four_members_{g}"

    # A skill is credited to a team once if any member has that skill.
    for g in teams:
        for skill in SKILLS:
            model += covered[g][skill] <= pulp.lpSum(
                data[i]["skills"][skill] * x[i][g] for i in students
            ), f"coverage_{g}_{SKILLS.index(skill)}"

    coverage_objective = pulp.lpSum(covered[g][skill] for g in teams for skill in SKILLS)
    model += coverage_objective
    solver = pulp.PULP_CBC_CMD(msg=solver_msg, timeLimit=time_limit)

    stage1_start = time.perf_counter()
    model.solve(solver)
    stage1_seconds = time.perf_counter() - stage1_start
    stage1_status = pulp.LpStatus.get(model.status, str(model.status))
    first_solution = extract_assignments(data, x)
    first_coverage = int(round(float(pulp.value(coverage_objective))))

    # Lexicographic priority: preserve maximum (or best incumbent) skill
    # coverage, then minimize total absolute deviation of team GPA sums from
    # the cohort-average four-person GPA sum.
    model += coverage_objective == first_coverage, "preserve_stage1_skill_coverage"
    target_team_gpa = sum(student["GPA"] for student in data) / TEAM_COUNT
    dev = pulp.LpVariable.dicts("gpa_abs_deviation", teams, lowBound=0)
    for g in teams:
        team_gpa = pulp.lpSum(data[i]["GPA"] * x[i][g] for i in students)
        model += dev[g] >= team_gpa - target_team_gpa, f"gpa_dev_pos_{g}"
        model += dev[g] >= target_team_gpa - team_gpa, f"gpa_dev_neg_{g}"
    model.sense = pulp.LpMinimize
    gpa_objective = pulp.lpSum(dev[g] for g in teams)
    model.setObjective(gpa_objective)

    stage2_start = time.perf_counter()
    model.solve(solver)
    stage2_seconds = time.perf_counter() - stage2_start
    stage2_status = pulp.LpStatus.get(model.status, str(model.status))
    try:
        assignments = extract_assignments(data, x)
    except RuntimeError:
        assignments = first_solution
        stage2_status += " (stage-1 roster retained)"

    validation = verify_assignments(assignments)
    selected_coverage = coverage_metrics(
        assignments,
        {student["SID"]: student["skills"] for student in data},
    )
    summary = {
        "solver": "PuLP/CBC",
        "stage_1_skill_coverage_status": stage1_status,
        "stage_1_proven_optimal": stage1_status == "Optimal",
        "stage_1_seconds": round(stage1_seconds, 3),
        "stage_1_best_coverage_team_skill_pairs": first_coverage,
        "stage_2_gpa_balance_status": stage2_status,
        "stage_2_proven_optimal": stage2_status == "Optimal",
        "stage_2_seconds": round(stage2_seconds, 3),
        "total_solver_seconds": round(stage1_seconds + stage2_seconds, 3),
        "overall_proven_optimal": stage1_status == "Optimal" and stage2_status == "Optimal",
        "skill_coverage_objective": selected_coverage,
        "gpa_objective_definition": "minimize sum_g abs(team GPA sum - total cohort GPA / 50)",
        "gpa_objective_value": round(sum(
            abs(sum(float(r["GPA"]) for r in assignments if r["team_id"] == f"T{g + 1:02d}") - target_team_gpa)
            for g in teams
        ), 6),
        "reported_gpa_metrics_definition": "mean team population variance (divide by 4) and mean team GPA range",
        "validation": validation,
    }
    return assignments, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", required=True, type=Path)
    parser.add_argument("--skills", required=True, type=Path,
                        help="reference_skills-v10.csv for baseline or predicted_skills.csv for formal grouping")
    parser.add_argument("--reference", type=Path,
                        help="optional reference labels; adds reference-coverage evaluation for this roster")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--time-limit", type=int, default=300, help="seconds for each optimization stage")
    parser.add_argument("--solver-log", action="store_true")
    args = parser.parse_args()
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")

    try:
        data = load_inputs(args.students, args.skills)
        assignments, summary = run_model(data, time_limit=args.time_limit, solver_msg=args.solver_log)
        if args.reference:
            ref = skill_map(args.reference)
            if set(ref) != {student["SID"] for student in data}:
                raise ValueError("reference file SID set does not match students")
            summary["reference_skill_coverage_on_this_roster"] = coverage_metrics(assignments, ref)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fields = ["team_id", "SID", "Major", "Year", "GPA", *SKILLS]
        with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(assignments, key=lambda row: (row["team_id"], row["SID"])))
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
