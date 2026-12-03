"""Build script: reproduces the figures and tables by running the notebooks.

Usage:
    python run.py all               # MNIST + CIFAR-10 (every figure and table except the full EDM training run)
    python run.py mnist             # guidance_mnist.ipynb, then mnist_cfg_train.ipynb
    python run.py cifar             # cifar10_edm_lab.ipynb, parts 1-6 (+ full-run evaluation if a run exists)
    python run.py full_run          # EDM's train.py on all 50,000 CIFAR-10 images (needs `cifar` first)
    python run.py all --quick       # fast test of the whole pipeline; writes to build/quick/, not to figures/
    python run.py clean             # delete build/

Full runs overwrite figures/ and results/. Executed copies of the notebooks go to build/executed/,
so the notebooks in notebooks/ keep the outputs committed with them.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"
BUILD = ROOT / "build"
EDM_COMMIT = "008a4e5316c8e3bfe61a62f874bddba254295afb"   # same pin as cifar10_edm_lab.ipynb

TARGETS = {
    "mnist": ["guidance_mnist.ipynb", "mnist_cfg_train.ipynb"],   # the first writes mnist_guidance_lab.py + weights
    "cifar": ["cifar10_edm_lab.ipynb"],
}


def run(cmd, cwd, env=None, dry=False):
    print("$", " ".join(str(c) for c in cmd), f"   (in {cwd})", flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=True)


def workspace(quick):
    """Where the notebooks run. Quick runs use a copy under build/quick/, so their ../figures and
    ../results land there and the real outputs stay untouched; downloads are shared with notebooks/."""
    if not quick:
        return NB
    nb_dir = BUILD / "quick" / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("figures", "results"):
        (BUILD / "quick" / sub).mkdir(exist_ok=True)
    for path in NB.glob("*.ipynb"):
        shutil.copy(path, nb_dir / path.name)
    (NB / "downloads").mkdir(exist_ok=True)
    link = nb_dir / "downloads"
    if not link.exists():
        link.symlink_to(NB / "downloads", target_is_directory=True)
    return nb_dir


def execute_notebooks(names, quick, dry):
    env = dict(os.environ, MPLBACKEND="Agg")
    if quick:
        env["LAB_QUICK"] = "1"
    nb_dir = workspace(quick)
    out_dir = BUILD / ("quick" if quick else "executed")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        # nbconvert runs each notebook from its own folder, so its relative paths (../figures) work.
        run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", nb_dir / name,
             "--output-dir", out_dir, "--ExecutePreprocessor.timeout=-1"], cwd=nb_dir, env=env, dry=dry)


def full_run(duration, dry):
    edm = NB / "downloads" / f"edm-{EDM_COMMIT}"
    data = NB / "outputs" / "cifar10-32x32-n50000.zip"
    if not dry and not (edm.exists() and data.exists()):
        sys.exit("Run `python run.py cifar` first: it downloads EDM's code and writes the training data zip.")
    run(["torchrun", "--standalone", "--nproc_per_node=1", "train.py", "--outdir=training-runs", f"--data={data}",
         "--cond=0", "--arch=ddpmpp", "--batch=512", "--batch-gpu=64", f"--duration={duration}", "--snap=10"],
        cwd=edm, dry=dry)
    print("Done. Run `python run.py cifar` again to measure FID on the snapshots (figures/full_run.png).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=["all", "mnist", "cifar", "full_run", "clean"])
    parser.add_argument("--quick", action="store_true", help="short settings, outputs in build/quick/")
    parser.add_argument("--duration", type=float, default=10,
                        help="full_run: million training images (EDM's full schedule is 200; ours stopped at 0.55)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    if args.target == "clean":
        shutil.rmtree(BUILD, ignore_errors=True)
        print("removed build/")
    elif args.target == "full_run":
        full_run(args.duration, args.dry_run)
    else:
        names = TARGETS["mnist"] + TARGETS["cifar"] if args.target == "all" else TARGETS[args.target]
        execute_notebooks(names, args.quick, args.dry_run)


if __name__ == "__main__":
    main()
