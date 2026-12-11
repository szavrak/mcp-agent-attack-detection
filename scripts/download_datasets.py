#!/usr/bin/env python3
"""Download external datasets for MCP-IDS.

Usage:
    python scripts/download_datasets.py --dataset cx_cmu
    python scripts/download_datasets.py --dataset atbench
    python scripts/download_datasets.py --dataset ras_eval
    python scripts/download_datasets.py --dataset all
"""
import argparse
import filecmp
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


def download_cx_cmu():
    out_dir = os.path.join(DATA_DIR, "cx_cmu")
    os.makedirs(out_dir, exist_ok=True)

    trajectory_files = ["mcpbench", "tau2bench", "swebench", "terminalbench", "search"]
    all_exist = all(
        os.path.exists(os.path.join(out_dir, f"{name}.jsonl"))
        for name in trajectory_files
    )
    if all_exist:
        print("  All trajectory files already exist, skipping download")
        return

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  ERROR: pip install huggingface_hub  (required for cx-cmu download)")
        sys.exit(1)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("  WARNING: HF_TOKEN not set. cx-cmu/agent_trajectories is a gated dataset.")
        print("  Set HF_TOKEN or run: huggingface-cli login")

    for name in trajectory_files:
        out_file = os.path.join(out_dir, f"{name}.jsonl")
        if os.path.exists(out_file):
            print(f"  {name}.jsonl already exists, skipping")
            continue
        print(f"  Downloading {name}.jsonl...")
        downloaded = hf_hub_download(
            repo_id="cx-cmu/agent_trajectories",
            filename=f"{name}.jsonl",
            repo_type="dataset",
            token=hf_token,
            local_dir=out_dir,
        )
        print(f"  Saved {name}.jsonl")

    print(f"cx-cmu data saved to {out_dir}/")


def download_atbench():
    out_dir = os.path.join(DATA_DIR, "atbench")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "atbench.json")
    if os.path.exists(out_file):
        print("  atbench.json already exists, skipping download")
        return
    print("  Downloading ATBench from HuggingFace...")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  ERROR: pip install huggingface_hub  (required for ATBench download)")
        sys.exit(1)
    hf_hub_download(
        repo_id="AI45Research/ATBench",
        filename="ATBench/test.json",
        repo_type="dataset",
        local_dir=out_dir,
    )
    downloaded = os.path.join(out_dir, "ATBench", "test.json")
    os.rename(downloaded, out_file)
    os.rmdir(os.path.join(out_dir, "ATBench"))
    import json
    with open(out_file) as f:
        data = json.load(f)
    n = len(data) if isinstance(data, list) else len(data.get("data", []))
    print(f"  Saved {n} records to atbench.json")


# The original RAS-Eval repository was renamed by its authors to RAS-Eval-v1 in November 2026;
# github.com/lanzer-tree/RAS-Eval now holds a different, newer benchmark. All reported runs used this commit.
RAS_EVAL_REPO = "https://github.com/lanzer-tree/RAS-Eval-v1.git"
RAS_EVAL_COMMIT = "977c528536776312caf294a64b4c9b76a7b248c8"


def _raise(error):
    raise error


def tree(root):
    """Relative paths of every file and directory under root (directories end in '/')."""
    out = []
    for d, ds, fs in os.walk(root, onerror=_raise):
        out += [os.path.relpath(os.path.join(d, x), root).replace(os.sep, "/") + "/" for x in ds]
        out += [os.path.relpath(os.path.join(d, x), root).replace(os.sep, "/") for x in fs]
    return sorted(out)


def same_tree(a, b):
    """True if directories a and b hold the same files and directories, with identical file bytes."""
    ta = tree(a)
    return ta == tree(b) and all(filecmp.cmp(os.path.join(a, p), os.path.join(b, p), shallow=False)
                                 for p in ta if not p.endswith("/"))


def checkout_matches_pin(clone_dir):
    """True if _repo/data holds exactly the pinned commit's files and directories under data/, with the pinned
    blob hashes."""
    listing = subprocess.run(["git", "-C", clone_dir, "ls-tree", "-r", "-z", RAS_EVAL_COMMIT, "--", "data"],
                             check=True, capture_output=True).stdout.decode().split("\0")
    want = {}
    for entry in filter(None, listing):
        meta, path = entry.split("\t", 1)
        want[path] = meta.split()[2]
    data_dir = os.path.join(clone_dir, "data")
    dirs = {"/".join(p.split("/")[1:i]) + "/" for p in want for i in range(2, p.count("/") + 1)}
    if tree(data_dir) != sorted(dirs | {p[len("data/"):] for p in want}):
        return False
    for path, sha in want.items():
        with open(os.path.join(clone_dir, path), "rb") as fh:
            body = fh.read()
        if hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() != sha:
            return False
    return True


def download_ras_eval():
    out_dir = os.path.join(DATA_DIR, "ras_eval")
    os.makedirs(out_dir, exist_ok=True)
    clone_dir = os.path.join(out_dir, "_repo")
    if not os.path.exists(clone_dir):
        print(f"  Cloning RAS-Eval-v1 at {RAS_EVAL_COMMIT[:7]} (sparse checkout of data/)...")
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", "--no-checkout",
                        RAS_EVAL_REPO, clone_dir], check=True)
        subprocess.run(["git", "-C", clone_dir, "sparse-checkout", "set", "data"], check=True)
        subprocess.run(["git", "-C", clone_dir, "checkout", RAS_EVAL_COMMIT], check=True)
    head = subprocess.run(["git", "-C", clone_dir, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != RAS_EVAL_COMMIT:
        sys.exit(f"{clone_dir} is at {head}, not the pinned RAS-Eval commit {RAS_EVAL_COMMIT}; "
                 f"remove {clone_dir} (and {out_dir}/logs, {out_dir}/attacked) and rerun")
    if not checkout_matches_pin(clone_dir):
        sys.exit(f"{clone_dir}/data does not match the pinned commit (modified, missing or extra files); "
                 f"remove {clone_dir} and rerun")
    for subdir in ["logs", "attacked"]:
        src = os.path.join(clone_dir, "data", subdir)
        dst = os.path.join(out_dir, subdir)
        if os.path.exists(dst):
            if not same_tree(src, dst):
                sys.exit(f"{dst} differs from the pinned RAS-Eval data; move it aside and rerun")
            continue
        tmp = tempfile.mkdtemp(prefix=subdir + ".partial.", dir=out_dir)
        try:
            shutil.copytree(src, os.path.join(tmp, subdir))
            if os.path.exists(dst):          # another run published first: keep it only if identical
                if not same_tree(src, dst):
                    sys.exit(f"{dst} differs from the pinned RAS-Eval data; move it aside and rerun")
                continue
            try:
                os.rename(os.path.join(tmp, subdir), dst)
            except OSError:                  # another run published in between: accept only an identical copy
                if not (os.path.exists(dst) and same_tree(src, dst)):
                    raise
                continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"  Copied {subdir}/")
    print(f"RAS-Eval data available at {out_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cx_cmu", "atbench", "ras_eval", "all"],
                        required=True)
    args = parser.parse_args()

    if args.dataset in ("cx_cmu", "all"):
        print("Downloading cx-cmu/agent_trajectories...")
        download_cx_cmu()
    if args.dataset in ("atbench", "all"):
        print("Downloading ATBench...")
        download_atbench()
    if args.dataset in ("ras_eval", "all"):
        print("Downloading RAS-Eval...")
        download_ras_eval()

    print("\nDone! Next: python scripts/prepare_traces.py --source <dataset>")


if __name__ == "__main__":
    main()
