#!/usr/bin/env python3
"""General batch scheduler for Experiment 2, 3, and 4 matrices with Drive sync & live heartbeat."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_exp1 import _format_heartbeat, _is_completed, _sync_completed_run


def _resolve_snapshot_path(template: str, seed: int, output_dir: Path, sync_dir: Optional[Path]) -> str:
    rel = template.format(seed=seed)
    p = Path(rel)
    if p.is_absolute():
        return str(p)
    # Search relative to sync_dir's parent (e.g., Drive data/raw/) first, then local data/raw/
    candidates: List[Path] = []
    if sync_dir is not None:
        candidates.append(sync_dir.parent / rel)
    candidates.append(output_dir.parent / rel)
    candidates.append(REPO_ROOT / "data" / "raw" / rel)
    for c in candidates:
        if c.exists():
            return str(c)
    # Fall back to primary candidate path (will fail loudly in train.py if missing)
    return str(candidates[0])


def _build_jobs(
    matrix: Dict[str, Any],
    base_cfg_path: str,
    exp_name: str,
    output_dir: Path,
    sync_dir: Optional[Path],
    group_filter: Optional[str],
    seeds_override: Optional[List[int]],
    total_timesteps: Optional[int],
    device: Optional[str],
) -> List[Tuple[str, List[str]]]:
    seeds = seeds_override if seeds_override is not None else list(matrix.get("seeds", [0, 1, 2, 3, 4]))
    jobs: List[Tuple[str, List[str]]] = []

    for entry in matrix.get("runs", []):
        if group_filter and entry.get("group") != group_filter:
            continue
        label = str(entry["label"])
        env_id = str(entry["env_id"])
        hdim = int(entry.get("hidden_dim", 768))
        topo = str(entry.get("topology", "random_sparse"))
        dens = float(entry.get("density", 0.2))
        evo = entry.get("evolution", {}) or {}
        phys = entry.get("physics", {}) or {}
        mask_tmpl = entry.get("init_mask_from", None)

        for seed in seeds:
            run_id = f"{env_id}__{label}__s{int(seed)}"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train.py"),
                "--config",
                base_cfg_path,
                "--exp-name",
                exp_name,
                "--label",
                label,
                "--env-id",
                env_id,
                "--hidden-dim",
                str(hdim),
                "--topology",
                topo,
                "--density",
                str(dens),
                "--seed",
                str(int(seed)),
                "--output-dir",
                str(output_dir),
                "--run-id",
                run_id,
            ]
            if evo:
                if "method" in evo:
                    cmd += ["--evo-method", str(evo["method"])]
                if "schedule" in evo:
                    cmd += ["--evo-schedule", str(evo["schedule"])]
                if "density_mode" in evo:
                    cmd += ["--density-mode", str(evo["density_mode"])]
                if "init_density" in evo:
                    cmd += ["--init-density", str(evo["init_density"])]
                if "final_density" in evo:
                    cmd += ["--final-density", str(evo["final_density"])]
                if "alpha" in evo:
                    cmd += ["--evo-alpha", str(evo["alpha"])]
                if "regrow_mode" in evo:
                    cmd += ["--regrow-mode", str(evo["regrow_mode"])]
                if "evolve_scope" in evo:
                    cmd += ["--evolve-scope", str(evo["evolve_scope"])]
                if evo.get("no_rewire", False):
                    cmd.append("--no-rewire")
                if evo.get("use_reward_gate", True) is False:
                    cmd.append("--no-reward-gate")
                if "perf_patience" in evo:
                    cmd += ["--perf-patience", str(evo["perf_patience"])]
                if "min_cooldown_updates" in evo:
                    cmd += ["--min-cooldown-updates", str(evo["min_cooldown_updates"])]
                if "min_age_updates" in evo:
                    cmd += ["--min-age-updates", str(evo["min_age_updates"])]
            if phys:
                if "gravity_scale" in phys:
                    cmd += ["--gravity-scale", str(phys["gravity_scale"])]
                if "friction_scale" in phys:
                    cmd += ["--friction-scale", str(phys["friction_scale"])]
                if "mass_scale" in phys:
                    cmd += ["--mass-scale", str(phys["mass_scale"])]
            if mask_tmpl:
                snap = _resolve_snapshot_path(str(mask_tmpl), int(seed), output_dir, sync_dir)
                cmd += ["--init-mask-from", snap]
            if total_timesteps is not None:
                cmd += ["--total-timesteps", str(total_timesteps)]
            if device is not None:
                cmd += ["--device", device]
            jobs.append((run_id, cmd))
    return jobs


def _run_job(
    run_id: str,
    cmd: List[str],
    output_dir: Path,
    sync_dir: Optional[Path],
    threads_per_worker: int,
) -> Tuple[str, int, float, str]:
    t0 = time.time()
    env = os.environ.copy()
    t_str = str(max(1, int(threads_per_worker)))
    env["OMP_NUM_THREADS"] = t_str
    env["MKL_NUM_THREADS"] = t_str
    env["OPENBLAS_NUM_THREADS"] = t_str
    env["NUMEXPR_NUM_THREADS"] = t_str
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    note = ""
    if proc.returncode == 0 and sync_dir is not None:
        try:
            _sync_completed_run(output_dir / run_id, sync_dir / run_id)
            note = " [synced]"
        except Exception as exc:
            note = f" [sync_err: {exc}]"
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
    last_line = (tail[-1] if tail else "") + note
    return run_id, proc.returncode, dt, last_line


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 2/3/4 matrix YAML.")
    parser.add_argument("--matrix", type=str, required=True)
    parser.add_argument("--group", type=str, default=None, help="Optional group filter (e.g. dir_c, dir_d).")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--sync-dir", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--heartbeat-sec", type=float, default=30.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.matrix).open("r", encoding="utf-8") as f:
        matrix = yaml.safe_load(f)

    exp_name = str(matrix.get("exp_name", "exp"))
    base_cfg_path = str(matrix.get("base_config", "configs/exp1/base_ppo.yaml"))
    with Path(base_cfg_path).open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f) or {}
    target_timesteps = int(args.total_timesteps or base_cfg.get("total_timesteps", 1_000_000))

    output_dir = Path(args.output_dir or f"data/raw/{exp_name}")
    sync_dir = Path(args.sync_dir) if args.sync_dir else None

    raw_jobs = _build_jobs(
        matrix=matrix,
        base_cfg_path=base_cfg_path,
        exp_name=exp_name,
        output_dir=output_dir,
        sync_dir=sync_dir,
        group_filter=args.group,
        seeds_override=args.seeds,
        total_timesteps=args.total_timesteps,
        device=args.device,
    )

    pending: List[Tuple[str, List[str]]] = []
    skipped = 0
    for rid, cmd in raw_jobs:
        if args.skip_existing and _is_completed(rid, output_dir, sync_dir):
            skipped += 1
            continue
        pending.append((rid, cmd))

    print(
        f"[run_matrix] exp={exp_name} | group={args.group or 'all'} | Pending={len(pending)} "
        f"| Skipped={skipped} | max_workers={args.max_workers} | heartbeat={args.heartbeat_sec:.0f}s "
        f"| sync_dir={sync_dir}",
        flush=True,
    )
    if args.dry_run:
        try:
            for rid, cmd in pending:
                print(f"  DRY-RUN {rid}: {' '.join(cmd)}")
            sys.stdout.flush()
        except BrokenPipeError:
            return
        return

    if not pending:
        print("[run_matrix] Nothing to run.")
        return

    failures: List[Tuple[str, int, str]] = []
    t_start = time.time()
    lock = threading.Lock()
    active_ids: Set[str] = set()
    done_count = 0
    stop_evt = threading.Event()

    def _hb() -> None:
        interval = float(args.heartbeat_sec)
        if interval <= 0:
            return
        while not stop_evt.wait(interval):
            with lock:
                snap_a = set(active_ids)
                snap_d = done_count
            if snap_d >= len(pending):
                break
            print(
                _format_heartbeat(output_dir, snap_a, snap_d, len(pending), time.time() - t_start, target_timesteps),
                flush=True,
            )

    hb_t = threading.Thread(target=_hb, daemon=True)
    hb_t.start()

    def _tracked(rid: str, cmd: List[str]) -> Tuple[str, int, float, str]:
        with lock:
            active_ids.add(rid)
        try:
            return _run_job(rid, cmd, output_dir, sync_dir, args.threads_per_worker)
        finally:
            with lock:
                active_ids.discard(rid)

    try:
        if args.max_workers <= 1:
            for idx, (rid, cmd) in enumerate(pending, 1):
                rid, rc, dt, msg = _tracked(rid, cmd)
                with lock:
                    done_count += 1
                print(f"[{idx}/{len(pending)}] {'OK' if rc == 0 else f'FAIL({rc})'} {rid} ({dt:.1f}s) | {msg}", flush=True)
                if rc != 0:
                    failures.append((rid, rc, msg))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futs = [pool.submit(_tracked, rid, cmd) for rid, cmd in pending]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rid, rc, dt, msg = fut.result()
                    with lock:
                        done_count += 1
                    print(f"[{idx}/{len(pending)}] {'OK' if rc == 0 else f'FAIL({rc})'} {rid} ({dt:.1f}s) | {msg}", flush=True)
                    if rc != 0:
                        failures.append((rid, rc, msg))
    finally:
        stop_evt.set()
        hb_t.join(timeout=2.0)

    print(f"[run_matrix] Done in {time.time() - t_start:.1f}s | Failures={len(failures)}")
    if failures:
        for rid, rc, msg in failures:
            print(f"  FAILED {rid} (rc={rc}): {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
