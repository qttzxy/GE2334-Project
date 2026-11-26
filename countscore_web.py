"""Shared team scoring and CSV upload support for the GE2340 web app."""

import csv
from io import StringIO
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
TEAM_SIZE = 4
SEEDS = range(30)


def read_rows(source, required_columns):
    """Read a CSV from a Path or the bytes supplied by a web upload."""
    if isinstance(source, Path):
        source = source.read_bytes()

    with StringIO(source.decode("utf-8-sig"), newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required_columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        return list(reader)


def load_students(student_csv, skill_csv):
    students = read_rows(student_csv, ("SID", "GPA"))
    references = read_rows(skill_csv, ("SID", *SKILLS))

    gpas = {}
    for row in students:
        sid = row["SID"]
        if not sid or sid in gpas:
            raise ValueError(f"Blank or duplicate SID: {sid!r}")
        try:
            gpa = float(row["GPA"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid GPA for {sid}") from error
        if not isfinite(gpa) or not 0 <= gpa <= 4.3:
            raise ValueError(f"GPA for {sid} must be between 0 and 4.3")
        gpas[sid] = gpa

    skills = {}
    for row in references:
        sid = row["SID"]
        if not sid or sid in skills:
            raise ValueError(f"Blank or duplicate SID: {sid!r}")
        if any(row[skill] not in ("0", "1") for skill in SKILLS):
            raise ValueError(f"{sid}'s skill labels must be 0 or 1")
        skills[sid] = {skill for skill in SKILLS if row[skill] == "1"}

    if not gpas or len(gpas) % TEAM_SIZE:
        raise ValueError("Student count must be a positive multiple of 4")
    if gpas.keys() != skills.keys():
        raise ValueError("Student and skill files must contain the same SIDs")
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
    if not teams:
        raise ValueError("At least one team is required")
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


def compare_groupings(student_skills, student_gpas, ilp_teams=None):
    """Compare an optional solver roster with the mean of 30 random assignments."""
    if not student_gpas or len(student_gpas) % TEAM_SIZE:
        raise ValueError("Student count must be a positive multiple of 4")
    if student_gpas.keys() != student_skills.keys():
        raise ValueError("GPA and skill data must contain the same SIDs")
    student_ids = sorted(student_gpas)
    random_scores = [
        score_grouping(make_random_teams(student_ids, seed), student_skills, student_gpas)
        for seed in SEEDS
    ]
    baseline = {
        metric: mean(run[metric] for run in random_scores)
        for metric in random_scores[0]
    }
    return {
        "student_count": len(student_ids),
        "team_count": len(student_ids) // TEAM_SIZE,
        "random_runs": len(SEEDS),
        "random_baseline": baseline,
        "ilp_scores": (
            score_grouping(ilp_teams, student_skills, student_gpas)
            if ilp_teams is not None else None
        ),
    }


def evaluate_uploads(student_csv, skill_csv, ilp_csv=None):
    """Accept uploaded UTF-8 CSV bytes and return results for a web table.

    student_csv: SID and GPA on the 4.3 scale.
    skill_csv: SID and the six binary skill columns. The caller identifies
    whether the scores use human reference labels or model predictions.
    ilp_csv: Optional roster with SID (or student_id) and team_id.
    """
    skills, gpas = load_students(student_csv, skill_csv)
    ilp_teams = load_ilp_teams(ilp_csv) if ilp_csv is not None else None
    return compare_groupings(skills, gpas, ilp_teams)
