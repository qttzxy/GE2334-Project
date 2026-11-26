# Random Team Scoring VS ILP Assignment (Random Baseline)

# Run:
# 1. Put students-v10.csv, reference_skills-v10.csv, and ilp_teams.csv
#    in the same folder as this script.
# 2. Paste in Terminal:
#    python countsource.py --ilp ilp_teams.csv

import argparse
import csv
import random
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean, pvariance

SKILLS = (
    "Programming", "Vibe_Coding", "Data_Cleaning",
    "Data_Analysis", "Data_Visualization", "Presentation",
)
COHORT_SIZE = 200
TEAM_SIZE = 4
SEEDS = range(30)


def read_rows(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required_columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} lost column：{', '.join(sorted(missing))}")
        return list(reader)


def load_students(data_dir):
    students = read_rows(data_dir / "students-v10.csv", ("SID", "GPA"))
    references = read_rows(data_dir / "reference_skills-v10.csv", ("SID", *SKILLS))

    gpas = {}
    for row in students:
        sid = row["SID"]
        if not sid or sid in gpas:
            raise ValueError(f"SID blank or duplicate：{sid!r}")
        gpa = float(row["GPA"])
        if not isfinite(gpa) or not 0 <= gpa <= 4.3:
            raise ValueError(f"{sid}'s  gpa out of range 0–4.3")
        gpas[sid] = gpa

    skills = {}
    for row in references:
        sid = row["SID"]
        if not sid or sid in skills:
            raise ValueError(f"SID blank or duplicate：{sid!r}")
        if any(row[skill] not in ("0", "1") for skill in SKILLS):
            raise ValueError(f"{sid}'s skill labels must be 0 or 1")
        skills[sid] = {skill for skill in SKILLS if row[skill] == "1"}

    if len(gpas) != COHORT_SIZE or gpas.keys() != skills.keys():
        raise ValueError("Student data and skill table must contain the same 200 SIDs")
    return skills, gpas


def make_random_teams(student_ids, seed):
    shuffled_ids = list(student_ids)
    random.Random(seed).shuffle(shuffled_ids)
    return [
        shuffled_ids[start:start + TEAM_SIZE]
        for start in range(0, len(shuffled_ids), TEAM_SIZE)
    ]


def load_ilp_teams(path):
    by_team = defaultdict(list)
    for row in read_rows(path, ("team_id",)):
        sid = row.get("SID") or row.get("student_id")
        if not sid or not row["team_id"]:
            raise ValueError("ILP team list requires SID (or student_id) and team_id")
        by_team[row["team_id"]].append(sid)
    return list(by_team.values())


def count_team_skills(team, student_skills):
    covered_skills = set()
    for sid in team:
        covered_skills.update(student_skills[sid])
    return len(covered_skills)


def team_skill_overlap(team, student_skills):
    pair_scores = []
    for first_id, second_id in combinations(team, 2):
        first = student_skills[first_id]
        second = student_skills[second_id]
        combined = first | second
        pair_scores.append(len(first & second) / len(combined) if combined else 0.0)
    return mean(pair_scores)


def score_grouping(teams, student_skills, student_gpas):
    assigned = Counter(sid for team in teams for sid in team)
    if any(len(team) != TEAM_SIZE for team in teams) or assigned != Counter(student_gpas.keys()):
        raise ValueError("every group must have 4 members and each student must appear exactly once")

    coverage = [count_team_skills(team, student_skills) for team in teams]
    cohort_mean_gpa = mean(student_gpas.values())
    return {
        "Average Skill Coverage (Max 6)": mean(coverage),
        "Number of Teams with All Skills": coverage.count(len(SKILLS)),
        "Average Skill Overlap (Jaccard)": mean(
            team_skill_overlap(team, student_skills) for team in teams
        ),
        "Average Within-Team GPA Variance": mean(
            pvariance(student_gpas[sid] for sid in team) for team in teams
        ),
        "Mean Absolute Gap from Cohort GPA": mean(
            abs(mean(student_gpas[sid] for sid in team) - cohort_mean_gpa)
            for team in teams
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ilp", type=Path, help="ILP CSV with SID (or student_id) and team_id")
    parser.add_argument("--show-teams", action="store_true", help="Show all 50 teams for seed 0")
    args = parser.parse_args()

    try:
        student_skills, student_gpas = load_students(args.data_dir)
        student_ids = sorted(student_gpas)
        random_scores = [
            score_grouping(make_random_teams(student_ids, seed), student_skills, student_gpas)
            for seed in SEEDS
        ]
        baseline = {
            metric: mean(run[metric] for run in random_scores)
            for metric in random_scores[0]
        }
        ilp_scores = None
        if args.ilp:
            ilp_scores = score_grouping(
                load_ilp_teams(args.ilp), student_skills, student_gpas
            )
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Data error: {error}\n")

    if args.show_teams:
        print("Teams for Seed 0")
        for number, team in enumerate(make_random_teams(student_ids, seed=0), start=1):
            print(f"Team {number:02d}: {', '.join(team)}")
        print()

    print(f"{len(student_ids)} students, {TEAM_SIZE} per team, {len(SEEDS)} random runs")
    print("Metric | Random Grouping Average" + (" | ILP" if ilp_scores is not None else ""))
    for metric, value in baseline.items():
        result = f"{metric} | {value:.4f}"
        if ilp_scores is not None:
            result += f" | {ilp_scores[metric]:.4f}"
        print(result)


if __name__ == "__main__":
    main()
