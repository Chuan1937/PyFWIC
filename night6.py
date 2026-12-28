import os, sys, json, time, queue, threading, subprocess as sp
from pathlib import Path

runner = Path("reproduction/monitoring_2023/checks/round6_reduced.py")
jobs = []
def add(f, s, b="linear", n=6, solver="lbfgs", **kw):
    args = ["--fdom", str(f), "--schedule", s, "--basis", b,
            "--iterations", str(n), "--solver", solver]
    for k, v in kw.items():
        args.extend(["--"+k, str(v)])
    if args not in jobs:
        jobs.append(args)

for f in (30, 5):
    for b in ("block", "linear", "spline"):
        add(f, "1x5@10", b)
        add(f, "1x5@10", b, 4, "gn")
    add(f, "1x5@10,1x10@10", "block", 4, "gn")
    add(f, "1x5@10,1x10@10", "block", 4)
for f in (30, 5):
    for b in ("linear", "block", "spline"):
        for s in ("1x4@10,1x8@10,1x16@10,1x32@10",
                  "1x4@10,1x8@15,1x16@20,1x32@30",
                  "1x8@10,1x16@15,3x24@20,7x40@30",
                  "3x8@10,5x16@15,9x32@20,17x64@30"):
            add(f, s, b)
for f in (30, 5):
    for grid in ("1x24", "2x12", "3x8", "4x6", "6x4", "8x3", "12x2", "24x1"):
        add(f, grid+"@10")
    for z in (3, 4, 6, 7, 8, 9):
        add(f, "1x%d@10"%z, "block", 4, "gn")
for f in (30, 5):
    for b in ("linear", "spline"):
        for start in (6, 8, 10, 15, 20):
            add(f, f"1x8@{start},1x16@20,5x32@30", b)
    for xi, beta in ((1, 1), (.1, 1), (.1, 10), (.1, 100), (1, 10), (1, 100)):
        add(f, "1x8@10,1x16@20,5x32@30", "block", xi=xi, beta=beta)
    for reg in (0, .001, .01, .1, 1):
        add(f, "3x16@10,9x32@20,25x64@30", "linear", reg=reg)

devices = os.getenv("DEVICES", "").split()
print(len(jobs), "jobs", flush=True)
if not devices:
    for j, args in enumerate(jobs):
        print(j, *args)
    sys.exit(0)
assert runner.is_file() and len(set(devices)) == len(devices)
root = Path(os.environ["NIGHT_ROOT"])
root.mkdir(parents=True, exist_ok=True)
manifest = root/"jobs.json"
spec = json.dumps(jobs, indent=2)
if manifest.exists() and manifest.read_text() != spec:
    sys.exit("queue changed: use a fresh NIGHT_ROOT")
manifest.write_text(spec)
todo = queue.Queue()
for i in range(len(jobs)):
    if not (root/f"j{i:03d}").exists():
        todo.put(i)
end = time.monotonic() + 3600*float(os.getenv("HOURS", "3"))
def worker(device):
    failures = 0
    while time.monotonic() < end and failures < 3:
        try:
            i = todo.get_nowait()
        except queue.Empty:
            break
        out = root/f"j{i:03d}"
        cmd = [sys.executable, "-u", str(runner), "--device", device, "--out", str(out), *jobs[i]]
        with out.with_suffix(".log").open("a") as log:
            print(time.ctime(), *cmd, file=log, flush=True)
            try:
                rc = sp.run(cmd, stdout=log, stderr=sp.STDOUT, timeout=2700).returncode
            except sp.TimeoutExpired:
                rc = 124
            print(time.ctime(), "exit", rc, file=log)
        ok = rc == 0 and (out/"pcs_baseline/final.npz").is_file()
        failures = 0 if ok else failures+1
        print(time.ctime(), device, out, rc, ok, flush=True)
threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
for t in threads:
    t.start()
for t in threads:
    t.join()
