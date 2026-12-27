#!/usr/bin/env python3
"""Batch scheduler for Experiment 1 matrix sweeps with parallel worker support."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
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


def _make_run_id(env_id: str, topo: str, dens: float, hdim: int, scope: str, seed: int) -> str:
    env_tag = env_id.replace("/", "_")
    dens_tag = f"d{int(round(dens * 100)):03d}"
    return f"{env_tag}__{topo}__{dens_tag}__h{hdim}__{scope}__s{seed}"


def _expand_phase_jobs(
    matrix: Dict[str, Any],
    phase_name: str,
    seeds_override: Optional[List[int]],
    envs_override: Optional[List[str]],
    base_cfg_path: str,
    output_dir: str,
    total_timesteps: Optional[int],
    device: Optional[str],
) -> List[Tuple[str, List[str]]]:
    phases = matrix["phases"]
    if phase_name not in phases:
        raise ValueError(f"Unknown phase '{phase_name}'. Available: {list(phases.keys())}")

    phase = phases[phase_name]
    seeds = seeds_override if seeds_override is not None else list(matrix.get("seeds", [0, 1, 2, 3, 4]))
    default_envs = list(phase.get("envs", []))

    expanded_items: List[Tuple[str, Dict[str, Any]]] = []
    if "runs" in phase:
        for r in phase["runs"]:
            if "env_id" in r:
                item_envs = [str(r["env_id"])]
            elif "envs" in r:
                item_envs = [str(e) for e in r["envs"]]
            else:
                item_envs = default_envs
            if envs_override is not None:
                item_envs = [e for e in item_envs if e in envs_override]
            combo = {
                "hidden_dim": int(r["hidden_dim"]),
                "topology": str(r["topology"]),
                "density": float(r["density"]),
                "topology_scope": str(r.get("topology_scope", "both")),
            }
            for env_id in item_envs:
                expanded_items.append((env_id, combo))
    else:
        item_envs = default_envs
        if envs_override is not None:
            item_envs = [e for e in item_envs if e in envs_override]
        for env_id in item_envs:
            for hdim in phase.get("hidden_dims", [768]):
                for c in phase.get("configs", []):
                    expanded_items.append(
                        (
                            env_id,
                            {
                                "hidden_dim": int(hdim),
                                "topology": str(c["topology"]),
                                "density": float(c["density"]),
                                "topology_scope": str(c.get("topology_scope", "both")),
                            },
                        )
                    )

    jobs: List[Tuple[str, List[str]]] = []
    seen = set()
    for env_id, combo in expanded_items:
        for seed in seeds:
            run_id = _make_run_id(
                env_id=env_id,
                topo=combo["topology"],
                dens=combo["density"],
                hdim=combo["hidden_dim"],
                scope=combo["topology_scope"],
                seed=int(seed),
            )
            if run_id in seen:
                continue
            seen.add(run_id)
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train.py"),
                "--config",
                base_cfg_path,
                "--env-id",
                env_id,
                "--topology",
                combo["topology"],
                "--hidden-dim",
                str(combo["hidden_dim"]),
                "--density",
                str(combo["density"]),
                "--topology-scope",
                combo["topology_scope"],
                "--seed",
                str(seed),
                "--output-dir",
                output_dir,
                "--run-id",
                run_id,
            ]
            if total_timesteps is not None:
                cmd += ["--total-timesteps", str(total_timesteps)]
            if device is not None:
                cmd += ["--device", device]
            jobs.append((run_id, cmd))
    return jobs


def _sync_completed_run(src_run_dir: Path, dst_run_dir: Path) -> None:
    """Mirror a completed run directory to persistent storage, writing summary.json last."""
    if not src_run_dir.exists():
        return
    dst_run_dir.mkdir(parents=True, exist_ok=True)
    summary_src: Optional[Path] = None
    for item in src_run_dir.iterdir():
        if not item.is_file():
            continue
        if item.name == "summary.json":
            summary_src = item
            continue
        shutil.copy2(item, dst_run_dir / item.name)
    # Write summary.json last as an atomic completion marker for --skip-existing
    if summary_src is not None:
        shutil.copy2(summary_src, dst_run_dir / "summary.json")


def _is_completed(run_id: str, output_dir: Path, sync_dir: Optional[Path]) -> bool:
    if (output_dir / run_id / "summary.json").exists():
        return True
    if sync_dir is not None and (sync_dir / run_id / "summary.json").exists():
        return True
    return False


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
    sync_note = ""
    if proc.returncode == 0 and sync_dir is not None:
        try:
            _sync_completed_run(output_dir / run_id, sync_dir / run_id)
            sync_note = " [synced]"
        except Exception as exc:
            sync_note = f" [sync_err: {exc}]"
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
    last_line = (tail[-1] if tail else "") + sync_note
    return run_id, proc.returncode, dt, last_line


def _read_last_csv_row(csv_path: Path) -> Optional[Dict[str, str]]:
    if not csv_path.exists():
        return None
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) < 2:
            return None
        header = lines[0].split(",")
        vals = lines[-1].split(",")
        if len(vals) != len(header):
            return None
        return dict(zip(header, vals))
    except Exception:
        return None


def _format_heartbeat(
    output_dir: Path,
    active_ids: Set[str],
    done_count: int,
    total_count: int,
    elapsed_sec: float,
    total_timesteps: int,
) -> str:
    elapsed_min = elapsed_sec / 60.0
    if done_count > 0:
        eta_min = (elapsed_sec / done_count) * (total_count - done_count) / 60.0
        eta_str = f"{eta_min:.1f}m"
    else:
        # Estimate from active job progress if no job has finished yet
        fracs: List[float] = []
        for rid in active_ids:
            row = _read_last_csv_row(output_dir / rid / "metrics.csv")
            if row and row.get("global_step"):
                try:
                    fracs.append(float(row["global_step"]) / max(float(total_timesteps), 1.0))
                except ValueError:
                    pass
        if fracs and max(fracs) > 0.005:
            est_per_job = elapsed_sec / (sum(fracs) / len(fracs))
            est_total = est_per_job * (total_count / max(len(active_ids), 1))
            eta_str = f"~{max(est_total - elapsed_sec, 0.0) / 60.0:.1f}m"
        else:
            eta_str = "estimating..."

    parts = [
        f"[heartbeat] elapsed={elapsed_min:.1f}m | done={done_count}/{total_count} "
        f"| active={len(active_ids)} | ETA={eta_str}"
    ]
    for rid in sorted(active_ids):
        mrow = _read_last_csv_row(output_dir / rid / "metrics.csv")
        erow = _read_last_csv_row(output_dir / rid / "eval_metrics.csv")
        step_str = mrow.get("global_step", "0") if mrow else "0"
        sps_str = mrow.get("sps", "?") if mrow else "?"
        eval_str = erow.get("eval_return_mean", "-") if erow else "-"
        try:
            pct = 100.0 * float(step_str) / max(float(total_timesteps), 1.0)
            step_disp = f"{int(float(step_str)) // 1000}K ({pct:.0f}%)"
        except ValueError:
            step_disp = step_str
        parts.append(f"    • {rid}: step={step_disp} | sps={sps_str} | eval={eval_str}")
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1 sweep matrix.")
    parser.add_argument("--matrix", type=str, default="configs/exp1/matrix.yaml")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["scale_sweep", "topology_1m", "iso_param", "all"],
    )
    parser.add_argument("--envs", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="data/raw/exp1")
    parser.add_argument(
        "--sync-dir",
        type=str,
        default=None,
        help="Optional persistent mirror (e.g. Google Drive) synced after each completed run.",
    )
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--heartbeat-sec", type=float, default=30.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix_path = Path(args.matrix)
    with matrix_path.open("r", encoding="utf-8") as f:
        matrix = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    base_cfg_path = str(matrix.get("base_config", "configs/exp1/base_ppo.yaml"))
    with Path(base_cfg_path).open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f) or {}
    target_timesteps = int(args.total_timesteps or base_cfg.get("total_timesteps", 1_000_000))
    phase_list = ["scale_sweep", "topology_1m", "iso_param"] if args.phase == "all" else [args.phase]

    # Deduplicate overlapping runs across phases (e.g., HalfCheetah H=768 dense/random/modular 0.2)
    all_jobs: List[Tuple[str, List[str]]] = []
    seen_ids = set()
    skipped_count = 0
    for p in phase_list:
        for run_id, cmd in _expand_phase_jobs(
            matrix=matrix,
            phase_name=p,
            seeds_override=args.seeds,
            envs_override=args.envs,
            base_cfg_path=base_cfg_path,
            output_dir=args.output_dir,
            total_timesteps=args.total_timesteps,
            device=args.device,
        ):
            if run_id in seen_ids:
                continue
            seen_ids.add(run_id)
            if args.skip_existing and _is_completed(run_id, output_dir, sync_dir):
                skipped_count += 1
                continue
            all_jobs.append((run_id, cmd))

    print(
        f"[run_exp1] Phase={args.phase} | Pending={len(all_jobs)} | Skipped={skipped_count} "
        f"| max_workers={args.max_workers} | threads_per_worker={args.threads_per_worker} "
        f"| heartbeat={args.heartbeat_sec:.0f}s | sync_dir={sync_dir}",
        flush=True,
    )
    if args.dry_run:
        try:
            for run_id, cmd in all_jobs:
                print(f"  DRY-RUN {run_id}: {' '.join(cmd)}")
            sys.stdout.flush()
        except BrokenPipeError:
            # Clean exit when piped to tools like `head`
            return
        return

    if not all_jobs:
        print("[run_exp1] Nothing to run.")
        return

    failures: List[Tuple[str, int, str]] = []
    t_start = time.time()
    lock = threading.Lock()
    active_ids: Set[str] = set()
    done_count = 0
    stop_evt = threading.Event()

    def _heartbeat_loop() -> None:
        interval = float(args.heartbeat_sec)
        if interval <= 0:
            return
        while not stop_evt.wait(interval):
            with lock:
                snap_active = set(active_ids)
                snap_done = done_count
            if snap_done >= len(all_jobs):
                break
            msg = _format_heartbeat(
                output_dir=output_dir,
                active_ids=snap_active,
                done_count=snap_done,
                total_count=len(all_jobs),
                elapsed_sec=time.time() - t_start,
                total_timesteps=target_timesteps,
            )
            print(msg, flush=True)

    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb_thread.start()

    def _tracked_run(run_id: str, cmd: List[str]) -> Tuple[str, int, float, str]:
        with lock:
            active_ids.add(run_id)
        try:
            return _run_job(run_id, cmd, output_dir, sync_dir, args.threads_per_worker)
        finally:
            with lock:
                active_ids.discard(run_id)

    try:
        if args.max_workers <= 1:
            for idx, (run_id, cmd) in enumerate(all_jobs, 1):
                rid, rc, dt, msg = _tracked_run(run_id, cmd)
                with lock:
                    done_count += 1
                status = "OK" if rc == 0 else f"FAIL({rc})"
                print(f"[{idx}/{len(all_jobs)}] {status} {rid} ({dt:.1f}s) | {msg}", flush=True)
                if rc != 0:
                    failures.append((rid, rc, msg))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futs = [pool.submit(_tracked_run, rid, cmd) for rid, cmd in all_jobs]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rid, rc, dt, msg = fut.result()
                    with lock:
                        done_count += 1
                    status = "OK" if rc == 0 else f"FAIL({rc})"
                    print(f"[{idx}/{len(all_jobs)}] {status} {rid} ({dt:.1f}s) | {msg}", flush=True)
                    if rc != 0:
                        failures.append((rid, rc, msg))
    finally:
        stop_evt.set()
        hb_thread.join(timeout=2.0)

    print(f"[run_exp1] Done in {time.time() - t_start:.1f}s | Failures={len(failures)}")
    if failures:
        for rid, rc, msg in failures:
            print(f"  FAILED {rid} (rc={rc}): {msg}")
        sys.exit(1)


if __name__ == "__main__":
    main()
