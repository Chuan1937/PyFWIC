#!/usr/bin/env python3
"""List-driven single-GPU Round 7 scheduler with resume, verification and
status tables.  Prevents two scheduler processes from using the same device
(flock), skips verified-complete runs, keeps failed directories untouched and
retries incomplete jobs with --resume.
"""
import argparse
import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
PY = sys.executable


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path, default=None):
    p = Path(path)
    if not p.is_file():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def resolve_out(job):
    p = Path(job["out"])
    return p if p.is_absolute() else REPO / p


def job_is_complete(job):
    out = resolve_out(job)
    cf = out / job.get("check_file", "summary.json")
    if not cf.is_file():
        return False
    try:
        if cf.suffix == ".json":
            data = json.loads(cf.read_text(encoding="utf-8"))
            if not data.get("complete", False):
                return False
        else:
            return True
    except Exception:
        return False
    if job.get("require_final", True):
        if not (out / "pcs_baseline" / "final.npz").is_file():
            return False
        if not (out / "pcs_staged" / "final.npz").is_file():
            return False
    for extra in job.get("require_files", []):
        if not (out / extra).is_file():
            return False
    return True


def nvidia_snapshot():
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        apps = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    except Exception as exc:
        apps = [f"error: {exc}"]
    return {"time": now(), "compute_apps": apps}


def write_status(root, jobs, state, current=None, elapsed_total=0.0):
    rows = []
    for job in jobs:
        jid = job["id"]
        st = state["jobs"].get(jid, {})
        rows.append({
            "job_id": jid, "priority": job.get("priority", 99),
            "category": job.get("category", ""),
            "script": Path(job.get("script", "")).name,
            "state": st.get("state", "pending"),
            "out": job["out"],
            "started": st.get("started", ""), "ended": st.get("ended", ""),
            "elapsed_s": st.get("elapsed_s", ""), "rc": st.get("rc", ""),
            "log": st.get("log", job.get("log", "")),
            "error": st.get("error", ""), "attempts": st.get("attempts", 0),
        })
    fields = ["job_id", "priority", "category", "script", "state", "out",
              "started", "ended", "elapsed_s", "rc", "log", "error", "attempts"]
    tmp = (root / "scheduler_status.csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(root / "scheduler_status.csv")
    save_json(root / "scheduler_state.json", state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=REPO / "runs" / "round7")
    ap.add_argument("--device", default="0:0")
    ap.add_argument("--max-hours", type=float, default=7.5)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--status-interval", type=float, default=30.0)
    ap.add_argument("--job-timeout", type=float, default=3600.0)
    args = ap.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.manifest.read_text(encoding="utf-8"))
    # stable order by priority then manifest position
    jobs = [dict(j, _order=i) for i, j in enumerate(jobs)]
    # assign unique ids and outputs; validate
    seen = set()
    for j in jobs:
        if j["id"] in seen:
            raise ValueError(f"duplicate job id {j['id']}")
        seen.add(j["id"])
        j["out"] = str(j["out"])
        j.setdefault("priority", 99)
        j.setdefault("check_file", "summary.json")
        j.setdefault("resume", True)
        j.setdefault("dependencies", [])
        j.setdefault("log", f"runs/round7/logs/{j['id']}.log")
    jobs.sort(key=lambda j: (int(j["priority"]), j["_order"]))
    # single-scheduler lock
    lock_path = root / "scheduler.lock"
    lock_f = lock_path.open("w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another Round-7 scheduler holds the GPU lock; refusing to start", flush=True)
        sys.exit(1)
    lock_f.write(f"{os.getpid()}\n")
    lock_f.flush()
    try:
        (root / "scheduler.pid").write_text(str(os.getpid()))
    except Exception:
        pass
    state = {"started": now(), "pid": os.getpid(), "device": args.device,
             "manifest": str(args.manifest), "max_hours": args.max_hours,
             "jobs": {}}
    history_path = root / "scheduler_history.jsonl"
    for j in jobs:
        if job_is_complete(j):
            state["jobs"][j["id"]] = {"state": "done_verified", "rc": 0,
                                      "started": "", "ended": now(),
                                      "attempts": 0, "out": j["out"]}
        else:
            state["jobs"][j["id"]] = {"state": "pending", "attempts": 0, "out": j["out"]}
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO}/src:{REPO}/reproduction/monitoring_2023:{HERE}"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MPLBACKEND"] = "Agg"
    env["LD_LIBRARY_PATH"] = "/opt/intel/oneapi/tbb/2022.3/lib:/opt/intel/oneapi/compiler/latest/lib"
    env["OCL_ICD_VENDORS"] = "/etc/OpenCL/vendors"
    env["PYOPENCL_CTX"] = args.device
    t_start = time.monotonic()
    jobs_run = 0
    consec_fail = {}
    resource_log = root / "scheduler_resources.jsonl"
    stopped_reason = "queue_empty"
    current = None
    while True:
        if time.monotonic() - t_start >= args.max_hours * 3600.0:
            stopped_reason = "time_budget"
            break
        if args.max_jobs and jobs_run >= args.max_jobs:
            stopped_reason = "max_jobs"
            break
        # pick next runnable job
        candidate = None
        for job in jobs:
            st = state["jobs"][job["id"]]
            if st["state"] in ("done_verified", "done", "failed"):
                continue
            deps = job.get("dependencies", [])
            dep_states = [state["jobs"].get(d, {}).get("state", "missing") for d in deps]
            if all(s in ("done", "done_verified") for s in dep_states):
                candidate = job
                break
            # dependency pending/failed: defer but continue to later independent jobs
        if candidate is None:
            # all remaining done or failed; mark dependents blocked
            for job in jobs:
                st = state["jobs"][job["id"]]
                if st["state"] != "pending":
                    continue
                ds = [state["jobs"].get(d, {}).get("state", "missing")
                      for d in job.get("dependencies", [])]
                if any(s in ("failed", "blocked") for s in ds):
                    st["state"] = "blocked"
                    st["error"] = f"dependency failed: {job.get('dependencies')}"
                elif all(s in ("done", "done_verified") for s in ds):
                    # should not happen; leave for retry next scheduler
                    pass
            failed_n = sum(1 for j in jobs
                           if state["jobs"][j["id"]]["state"] == "failed")
            blocked_n = sum(1 for j in jobs
                            if state["jobs"][j["id"]]["state"] == "blocked")
            if failed_n == 0 and blocked_n == 0:
                stopped_reason = "all_done"
            elif blocked_n:
                stopped_reason = "no_runnable_dependency"
            else:
                stopped_reason = "completed_with_failures"
            break
        # run candidate
        job = candidate
        jid = job["id"]
        out = resolve_out(job)
        log_path = REPO / job["log"] if not Path(job["log"]).is_absolute() else Path(job["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [PY, "-u", str(REPO / job["script"]), "--out", str(out)] + \
              [str(a) for a in job.get("args", [])]
        if "--device" not in [str(a) for a in job.get("args", [])]:
            cmd += ["--device", str(args.device)]
        if job["resume"] and (out / "run.json").is_file() and not job_is_complete(job):
            cmd.append("--resume")
        full_cmd = ["taskset", "-c", "0-31"] + cmd
        st = state["jobs"][jid]
        st.update({"state": "running", "started": now(), "ended": "",
                   "attempts": int(st.get("attempts", 0)) + 1,
                   "rc": "", "error": "", "log": str(log_path),
                   "command": " ".join(full_cmd)})
        current = jid
        write_status(root, jobs, state, current, time.monotonic() - t_start)
        t_job = time.monotonic()
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== scheduler start {now()} job={jid} attempt={st['attempts']} ===\n")
            lf.write("CMD " + " ".join(full_cmd) + "\n")
            lf.flush()
            proc = subprocess.Popen(full_cmd, cwd=REPO, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            rc = None
            last_status = time.monotonic()
            timed_out = False
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if time.monotonic() - t_job > float(job.get("timeout_s", args.job_timeout)):
                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        proc.terminate()
                    time.sleep(3)
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except Exception:
                            proc.kill()
                    rc = proc.wait()
                    break
                if time.monotonic() - last_status >= args.status_interval:
                    last_status = time.monotonic()
                    write_status(root, jobs, state, current, time.monotonic() - t_start)
                    with resource_log.open("a", encoding="utf-8") as rf:
                        rf.write(json.dumps(nvidia_snapshot(), ensure_ascii=False) + "\n")
                time.sleep(2.0)
            lf.write(f"=== scheduler end {now()} job={jid} rc={rc} "
                     f"elapsed={time.monotonic()-t_job:.1f}s ===\n")
        elapsed = time.monotonic() - t_job
        jobs_run += 1
        ok = (rc == 0 and job_is_complete(job) and not timed_out)
        if ok:
            st.update({"state": "done", "rc": 0, "ended": now(),
                       "elapsed_s": round(elapsed, 2), "error": ""})
            consec_fail[Path(job["script"]).name] = 0
        else:
            err = "timeout" if timed_out else f"rc={rc}; complete_check={job_is_complete(job)}"
            st.update({"state": "failed", "rc": rc, "ended": now(),
                       "elapsed_s": round(elapsed, 2), "error": err})
            script = Path(job["script"]).name
            consec_fail[script] = consec_fail.get(script, 0) + 1
            with history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps({"time": now(), "job": jid, "rc": rc,
                                     "timed_out": timed_out,
                                     "elapsed_s": elapsed,
                                     "error": err}, ensure_ascii=False) + "\n")
            print(f"FAILED {jid} rc={rc} timeout={timed_out} elapsed={elapsed:.1f}s",
                  flush=True)
            if consec_fail[script] >= 3:
                stopped_reason = f"paused_root_cause_{script}"
                # leave remaining pending; exit for inspection
                state["jobs"][jid]["state"] = "failed"
                write_status(root, jobs, state, current, time.monotonic() - t_start)
                break
        current = None
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps({"time": now(), "job": jid, "state": st["state"],
                                 "rc": rc, "elapsed_s": elapsed}, ensure_ascii=False) + "\n")
        with resource_log.open("a", encoding="utf-8") as rf:
            rf.write(json.dumps(nvidia_snapshot(), ensure_ascii=False) + "\n")
        write_status(root, jobs, state, current, time.monotonic() - t_start)
        print(f"{now()} {jid} {st['state']} rc={rc} elapsed={elapsed:.1f}s",
              flush=True)
    state["stopped_reason"] = stopped_reason
    state["stopped_time"] = now()
    state["elapsed_total_s"] = round(time.monotonic() - t_start, 2)
    write_status(root, jobs, state, current, time.monotonic() - t_start)
    save_json(root / "scheduler_summary.json", {
        "stopped_reason": stopped_reason, "stopped_time": state["stopped_time"],
        "elapsed_total_s": state["elapsed_total_s"], "jobs_run": jobs_run,
        "n_done": sum(1 for j in jobs if state["jobs"][j["id"]]["state"] in
                      ("done", "done_verified")),
        "n_total": len(jobs),
        "n_failed": sum(1 for j in jobs if state["jobs"][j["id"]]["state"] == "failed"),
        "n_pending": sum(1 for j in jobs if state["jobs"][j["id"]]["state"] in
                         ("pending", "blocked")),
    })
    print(f"scheduler done: {stopped_reason}; done="
          f"{sum(1 for j in jobs if state['jobs'][j['id']]['state'] in ('done','done_verified'))}"
          f"/{len(jobs)}", flush=True)
    lock_f.close()


if __name__ == "__main__":
    main()
