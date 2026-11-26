"""Compare a random grouping baseline with an optional ILP roster.

Keep countscore_web.py alongside this script.
Run without arguments to enter CSV paths interactively.
The results include the mean absolute gap between team and cohort mean GPAs.
"""

import argparse
from pathlib import Path

from countscore_web import (
    TEAM_SIZE,
    compare_groupings,
    load_ilp_teams,
    load_students,
    make_random_teams,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=Path, help="Student CSV with SID and GPA")
    parser.add_argument("--skills", type=Path, help="Skill CSV with SID and six skill labels")
    parser.add_argument("--ilp", type=Path, help="ILP CSV with SID (or student_id) and team_id")
    parser.add_argument("--show-teams", action="store_true", help="Show the random teams for seed 0")
    args = parser.parse_args()

    try:
        if args.students is None and args.skills is None:
            students = Path(input("Student CSV path: ").strip())
            skills = Path(input("Skill CSV path: ").strip())
            ilp_path = args.ilp
            if ilp_path is None:
                ilp_input = input("ILP roster CSV path (Enter to skip): ").strip()
                ilp_path = Path(ilp_input) if ilp_input else None
        else:
            if args.students is None or args.skills is None:
                parser.error("provide both --students and --skills")
            students, skills, ilp_path = args.students, args.skills, args.ilp

        student_skills, student_gpas = load_students(students.expanduser(), skills.expanduser())
        student_ids = sorted(student_gpas)
        ilp_teams = load_ilp_teams(ilp_path.expanduser()) if ilp_path is not None else None
        results = compare_groupings(student_skills, student_gpas, ilp_teams)
        baseline = results["random_baseline"]
        ilp_scores = results["ilp_scores"]
    except EOFError:
        parser.exit(2, "Enter CSV paths or use --students and --skills.\n")
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"Data error: {error}\n")

    if args.show_teams:
        print("Teams for Seed 0")
        for number, team in enumerate(make_random_teams(student_ids, seed=0), start=1):
            print(f"Team {number:02d}: {', '.join(team)}")
        print()

    print(f"{len(student_ids)} students, {TEAM_SIZE} per team, {results['random_runs']} random runs")
    print("Metric | Random Grouping Average" + (" | ILP" if ilp_scores is not None else ""))
    for metric, value in baseline.items():
        result = f"{metric} | {value:.4f}"
        if ilp_scores is not None:
            result += f" | {ilp_scores[metric]:.4f}"
        print(result)


if __name__ == "__main__":
    main()
