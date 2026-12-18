#!/usr/bin/env python3
"""Generate ten CVRP instances and compare policy and Hexaly integer solutions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import re
from pathlib import Path
import sys

from cvrp_instance import load_instance, save_instance, validate_set_cover_solution
from hexaly_solver import HexalyUnavailableError, solve_with_hexaly
from policy_solver import solve_with_policy
from visualization import save_problem_graph, save_solution_comparison


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INTERACTIVE_DIR = ROOT / "interactive_cg"
DEFAULT_POLICY = HERE / "policy_2.csv"


def build_interactive_graph(seed: int):
    """Build an instance with the exact generator used by ``interactive_cg``."""
    sys.path.insert(0, str(INTERACTIVE_DIR))
    try:
        from routing_problem import build_routing_graph
        return build_routing_graph(seed=seed)
    finally:
        try:
            sys.path.remove(str(INTERACTIVE_DIR))
        except ValueError:
            pass


def generate_instances(output_dir: Path, *, count: int, start_seed: int) -> list[Path]:
    instance_dir = output_dir / "instances"
    graph_dir = output_dir / "problem_graphs"
    paths = []
    for offset in range(count):
        seed = start_seed + offset
        graph = build_interactive_graph(seed)
        instance_path = save_instance(graph, seed, instance_dir / f"instance_{seed}.json")
        save_problem_graph(graph, graph_dir / f"instance_{seed}.png", seed=seed)
        paths.append(instance_path)
        print(f"generated seed {seed}: {instance_path}", flush=True)
    return paths


def _json_result(result):
    value = asdict(result)
    value["routes"] = [list(route) for route in result.routes]
    return value


def compare_instances(
    instance_paths: list[Path],
    output_dir: Path,
    *,
    policy: Path,
    hexaly_time_limit: int,
    rl_dir: Path | None = None,
) -> list[dict]:
    solution_dir = output_dir / "solutions"
    comparison_graph_dir = output_dir / "solution_graphs"
    solution_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, instance_path in enumerate(instance_paths, start=1):
        seed, graph = load_instance(instance_path)
        print(f"[{position}/{len(instance_paths)}] solving seed {seed} with learned policy", flush=True)
        policy_result = solve_with_policy(graph.copy(), policy, rl_dir=rl_dir)
        print(
            f"[{position}/{len(instance_paths)}] learned policy complete: "
            f"objective={policy_result.objective:.0f}, "
            f"routes={len(policy_result.routes)}, "
            f"seconds={policy_result.elapsed_seconds:.1f}",
            flush=True,
        )
        print(f"[{position}/{len(instance_paths)}] solving seed {seed} with Hexaly", flush=True)
        hexaly = solve_with_hexaly(graph.copy(), time_limit=hexaly_time_limit, seed=seed)
        print(
            f"[{position}/{len(instance_paths)}] Hexaly complete: "
            f"objective={hexaly.objective:.0f}, routes={len(hexaly.routes)}, "
            f"seconds={hexaly.elapsed_seconds:.1f}, status={hexaly.status}",
            flush=True,
        )
        policy_metrics = validate_set_cover_solution(
            graph, policy_result.routes, expected_objective=policy_result.objective
        )
        hexaly_metrics = validate_set_cover_solution(graph, hexaly.routes, expected_objective=hexaly.objective)
        delta = policy_result.objective - hexaly.objective
        relative = 100.0 * delta / hexaly.objective if hexaly.objective else 0.0
        row = {
            "seed": seed,
            "policy_objective": policy_result.objective,
            "hexaly_objective": hexaly.objective,
            "policy_minus_hexaly": delta,
            "policy_gap_to_hexaly_percent": relative,
            "policy_routes": policy_metrics.route_count,
            "hexaly_routes": hexaly_metrics.route_count,
            "policy_duplicate_visits": policy_metrics.duplicate_visits,
            "hexaly_duplicate_visits": hexaly_metrics.duplicate_visits,
            "policy_seconds": policy_result.elapsed_seconds,
            "hexaly_seconds": hexaly.elapsed_seconds,
            "policy_status": policy_result.status,
            "hexaly_status": hexaly.status,
            "policy_termination": policy_result.termination_state,
            "policy_lp_bound": policy_result.lp_bound,
            "hexaly_bound": hexaly.objective_bound,
            "hexaly_reported_gap": hexaly.objective_gap,
        }
        rows.append(row)
        (solution_dir / f"instance_{seed}.json").write_text(
            json.dumps({"seed": seed, "policy": _json_result(policy_result),
                        "hexaly": _json_result(hexaly), "comparison": row}, indent=2) + "\n"
        )
        save_solution_comparison(
            graph, policy_result, hexaly,
            comparison_graph_dir / f"instance_{seed}.png", seed=seed
        )
        _write_csv(output_dir / "comparison.csv", rows)
        print(
            f"[{position}/{len(instance_paths)}] saved solution JSON, graph, and CSV row",
            flush=True,
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--policy", type=Path, default=DEFAULT_POLICY,
        help="exported policy CSV or trusted training checkpoint (.pkl)",
    )
    parser.add_argument(
        "--rl-dir", type=Path,
        help="RL implementation that created the policy or checkpoint",
    )
    parser.add_argument(
        "--label",
        help="label appended to the default output folder (output_LABEL)",
    )
    parser.add_argument("--hexaly-time-limit", type=int, default=60)
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.label is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.label) is None:
        parser.error("label must contain only letters, numbers, dot, underscore, or hyphen")
    if args.label is not None and args.output_dir is not None:
        parser.error("--label and --output-dir cannot be used together")
    if args.output_dir is None:
        folder = "output" if args.label is None else f"output_{args.label}"
        args.output_dir = HERE / folder
    if args.count < 1 or args.hexaly_time_limit < 1:
        parser.error("count and hexaly-time-limit must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    paths = generate_instances(args.output_dir, count=args.count, start_seed=args.start_seed)
    if args.generate_only:
        return 0
    if not args.policy.is_file():
        raise FileNotFoundError(f"exported policy not found: {args.policy}")
    try:
        rows = compare_instances(
            paths, args.output_dir, policy=args.policy,
            rl_dir=args.rl_dir,
            hexaly_time_limit=args.hexaly_time_limit,
        )
    except HexalyUnavailableError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {len(rows)} comparisons to {args.output_dir / 'comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
