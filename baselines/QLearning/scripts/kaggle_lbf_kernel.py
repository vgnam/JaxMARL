# LBF (Foraging-8x8-2p-2f-coop-v3) on Kaggle: IQL, I2Q, RAC, LPCQ (latent),
# seeds 0-2, one network per agent (PARAM_SHARING=False). One kernel per
# variant: VARIANT = "full" (sight null) or "sight" (sight 2), set when pushing.
# Code: git clone of GIT_REF. W&B is offline in /kaggle/working/wandb; sync it
# afterwards (wandb sync) to PROJECT. Runs share the GPU(s); unfinished runs
# leave their checkpoint in /kaggle/working/checkpoints, and a new version with
# this kernel's output as input resumes them (finished runs are skipped).
import json
import os
import shutil
import subprocess
import sys
import time
from importlib.metadata import distributions, version
from pathlib import Path

VARIANT = "full"  # replaced when pushing: "full" or "sight"
METHODS = ["iql", "i2q", "rac", "lpcq"]  # keys of ALGS (replaced when pushing a diagnostic kernel)
SEEDS = [0, 1, 2]
TOTAL_TIMESTEPS = 2_000_000
PARAM_SHARING = False
SLOTS = 6  # concurrent runs in total, spread over the GPUs (T4 x2 by default)
BUDGET_H = 11.0  # stop and save before the 12 h session limit
MAX_RETRIES = 2
CHECKPOINT_INTERVAL = 0.05
PROJECT = "jax_lbf"
GIT_REPO = "https://github.com/vgnam/JaxMARL.git"
GIT_REF = "ccrac"

T_START = time.monotonic()
assert VARIANT in ("full", "sight"), VARIANT
SIGHT = "null" if VARIANT == "full" else "2"
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
REPO, CKPT = Path("/tmp/JaxMARL"), Path("/tmp/jaxmarl_ckpt")
LOGS = WORK / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def sh(*cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


# ---- code and dependencies
if not REPO.exists():
    sh("git", "clone", "--depth", "1", "-b", GIT_REF, GIT_REPO, REPO)
commit = subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip()
print("code:", commit, flush=True)
pip = [sys.executable, "-m", "pip"]
sh(*pip, "install", "-q", "-e", f"{REPO}[algs]")
installed = {d.metadata["Name"].lower() for d in distributions()}
cuda = "cuda13" if "jax-cuda13-plugin" in installed else "cuda12"
other = "cuda12" if cuda == "cuda13" else "cuda13"
stale = [p for p in (f"jax-{other}-plugin", f"jax-{other}-pjrt") if p in installed]
if stale:
    sh(*pip, "uninstall", "-y", "-q", *stale)
sh(*pip, "install", "-q", f"jax[{cuda}]=={version('jax')}")
sh(sys.executable, "-c", "import jax; print(jax.devices()); assert any(d.platform == 'gpu' for d in jax.devices())")
GPUS = [l.split(":")[0].split()[-1] for l in subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()]
print("GPUs:", GPUS, flush=True)

# single_run through hydra's compose API (no hydra argparse)
(REPO / "run_baseline.py").write_text("""import importlib, os, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baselines", "QLearning")
sys.path.insert(0, root)
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
mod = importlib.import_module(sys.argv[1].removesuffix(".py"))
with initialize_config_dir(config_dir=os.path.join(root, "config"), version_base=None):
    cfg = compose("config", overrides=sys.argv[2:])
mod.single_run(OmegaConf.to_container(cfg))
""")


# ---- checkpoints from a previous version (added as input)
def progress(d):
    meta = d / "meta.json"
    if meta.exists() and json.loads(meta.read_text()).get("finished"):
        return float("inf")
    if (d / "state.npz").exists():
        import numpy as np

        with np.load(d / "state.npz") as z:
            return int(z["updates_done"])
    return 0


CKPT.mkdir(parents=True, exist_ok=True)
for meta in INPUT.rglob("checkpoints/*/meta.json"):
    src, dst = meta.parent, CKPT / meta.parent.name
    if progress(src) > progress(dst):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        print(f"restored {src.name} at update {progress(dst)}", flush=True)

# ---- runs
ALGS = {  # key: (script, preset, base ALG_NAME, extra overrides, PARAM_SHARING or None = default)
    "iql": ("iql_rnn.py", "ql_rnn_lbf", "iql_rnn", [], None),
    "i2q": ("i2q_rnn.py", "i2q_rnn_lbf", "i2q_rnn", [], None),
    "rac": ("rac_rnn.py", "rac_rnn_lbf", "rac_rnn", [], None),
    "lpcq": ("lpcq_rnn.py", "lpcq_rnn_lbf", "lpcq_rnn", [], None),
    # diagnostics
    "iql_shared": ("iql_rnn.py", "ql_rnn_lbf", "iql_rnn", [], True),
    "rac_shared": ("rac_rnn.py", "rac_rnn_lbf", "rac_rnn", [], True),
    "lpcq_k1": ("lpcq_rnn.py", "lpcq_rnn_lbf", "lpcq_rnn_k1", ["alg.LPCQ_K=1"], None),
    "lpcq_noctx": ("lpcq_rnn.py", "lpcq_rnn_lbf", "lpcq_rnn_noctx", ["alg.LPCQ_USE_CONTEXT=False"], None),
    "lpcq_tdprior": ("lpcq_rnn.py", "lpcq_rnn_lbf", "lpcq_rnn_tdprior", ["alg.LPCQ_TD_WEIGHT=prior"], None),
}


def sharing(m):
    return PARAM_SHARING if ALGS[m][4] is None else ALGS[m][4]


def alg_name(m):
    return f"{ALGS[m][2]}_lbf_{VARIANT}"


def run_dir(job):
    return CKPT / f"{alg_name(job[0])}{'' if sharing(job[0]) else '_ind'}_LBF_seed{job[1]}"


def name(job):
    return f"{job[0]}_s{job[1]}"


def command(job):
    m, seed = job
    script, preset, _, extra, _ = ALGS[m]
    return [sys.executable, "run_baseline.py", script, f"+alg={preset}",
            f"++alg.ALG_NAME={alg_name(m)}", f"alg.ENV_KWARGS.sight={SIGHT}",
            f"alg.TOTAL_TIMESTEPS={TOTAL_TIMESTEPS}", f"SEED={seed}", "NUM_SEEDS=1",
            f"PARAM_SHARING={sharing(m)}", f"PROJECT={PROJECT}", "ENTITY=null",
            "WANDB_MODE=offline", f"SAVE_PATH={WORK / 'models' / VARIANT}",
            f"CHECKPOINT_DIR={CKPT}", f"CHECKPOINT_INTERVAL={CHECKPOINT_INTERVAL}", *extra]


def launch(job, gpu):
    env = dict(os.environ, PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               CUDA_VISIBLE_DEVICES=gpu, WANDB_DIR=str(WORK), WANDB_SILENT="true",
               WANDB_RUN_GROUP=f"lbf-8x8-2p-2f-coop-{VARIANT}")
    log = open(LOGS / f"{name(job)}.log", "a")
    log.write(f"\n===== {time.strftime('%F %T')} start on GPU {gpu} ({commit}) =====\n")
    log.flush()
    return subprocess.Popen(command(job), cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)


def last_line(job):
    try:
        lines = [l for l in (LOGS / f"{name(job)}.log").read_text(errors="ignore").splitlines() if "[checkpoint]" in l]
        return lines[-1] if lines else "compiling"
    except FileNotFoundError:
        return "-"


assert all(m in ALGS for m in METHODS), METHODS
jobs = [(m, s) for s in SEEDS for m in METHODS]  # seed-major: every method gets seed 0 first
queue = [j for j in jobs if progress(run_dir(j)) != float("inf")]
print("to run:", [name(j) for j in queue], flush=True)
per_gpu = max(1, SLOTS // len(GPUS))
free = [g for _ in range(per_gpu) for g in GPUS]
running, retries, status = {}, {j: 0 for j in queue}, {}
deadline = T_START + BUDGET_H * 3600
last_report = 0.0
while (queue or running) and time.monotonic() < deadline:
    while queue and free:
        job, gpu = queue.pop(0), free.pop(0)
        running[job] = (launch(job, gpu), gpu)
        print(f"[{time.strftime('%T')}] started {name(job)} on GPU {gpu}", flush=True)
    for job, (p, gpu) in list(running.items()):
        code = p.poll()
        if code is None:
            continue
        del running[job]
        free.append(gpu)
        if code == 0:
            status[name(job)] = "finished"
            print(f"[{time.strftime('%T')}] {name(job)} finished", flush=True)
        elif retries[job] < MAX_RETRIES:
            retries[job] += 1
            queue.insert(0, job)
            tail = (LOGS / f"{name(job)}.log").read_text(errors="ignore").splitlines()[-15:]
            print(f"[{time.strftime('%T')}] {name(job)} exited {code}; retry {retries[job]}\n" + "\n".join(tail), flush=True)
        else:
            status[name(job)] = f"failed (exit {code})"
            print(f"[{time.strftime('%T')}] {name(job)} failed, see logs/{name(job)}.log", flush=True)
    if time.monotonic() - last_report > 900:
        last_report = time.monotonic()
        for job in running:
            print(f"[{time.strftime('%T')}] {name(job)}: {last_line(job)}", flush=True)
    time.sleep(15)

for job, (p, gpu) in running.items():  # budget reached: keep the last checkpoint
    status[name(job)] = f"stopped ({last_line(job)})"
    p.terminate()
for job, (p, gpu) in running.items():
    try:
        p.wait(120)
    except subprocess.TimeoutExpired:
        p.kill()
for job in queue:
    status.setdefault(name(job), "not started")

# ---- checkpoints of unfinished runs to the output (finished ones: meta.json only)
saved = WORK / "checkpoints"
saved.mkdir(exist_ok=True)
for src in sorted(CKPT.iterdir()):
    if not (src / "meta.json").exists():
        continue
    dst = saved / src.name
    dst.mkdir(exist_ok=True)
    shutil.copy2(src / "meta.json", dst / "meta.json")
    if progress(src) != float("inf") and (src / "state.npz").exists():
        shutil.copy2(src / "state.npz", dst / "state.npz")
summary = {"variant": VARIANT, "code": commit, "hours": (time.monotonic() - T_START) / 3600,
           "runs": {name(j): status.get(name(j), "finished" if progress(run_dir(j)) == float("inf") else "?") for j in jobs}}
(WORK / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
