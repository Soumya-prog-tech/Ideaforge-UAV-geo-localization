"""Kaggle kernel entry point for SpectraDINO-T training (a Kaggle "script" kernel).

Does, in order: find the attached code and data datasets, install the pinned requirements, read the
Hugging Face token from Kaggle Secrets (never printed), and run geoloc.train.spectradino.train with
--resume auto, so every new session continues from the newest checkpoint in the HF repo.
Edit the three constants below (or pass overrides through EXTRA_SET), then `kaggle kernels push`.
"""

import glob
import os
import subprocess
import sys
import zipfile

HF_REPO = "YOUR_HF_USERNAME/spectradino-t-ckpt"     # private model repo that holds the checkpoints
TIME_BUDGET_H = 11.5                                # stop cleanly before Kaggle's 12 h limit
EXTRA_SET = []                                      # e.g. ["train.max_steps=40000", "data.teacher_context=full"]

WORK = "/kaggle/working"
RUN_DIR = f"{WORK}/run"


def find_code() -> str:
    """The attached code dataset: a folder with geoloc/, or the spectradino_code.zip that
    scripts/kaggle/build_code_bundle.sh makes (unzipped into /kaggle/working/code)."""
    for z in glob.glob("/kaggle/input/*/spectradino_code.zip"):
        dest = f"{WORK}/code"
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        return dest
    for d in glob.glob("/kaggle/input/*/"):
        if os.path.exists(os.path.join(d, "geoloc", "train", "spectradino", "train.py")):
            return d.rstrip("/")
    sys.exit("code dataset not found: attach the spectradino-code dataset to this kernel")


def find_data() -> str:
    """The attached IR-500K pairs: a folder with rgb/ and ir/."""
    for d in glob.glob("/kaggle/input/*/") + glob.glob("/kaggle/input/*/*/"):
        if os.path.isdir(os.path.join(d, "rgb")) and os.path.isdir(os.path.join(d, "ir")):
            return d.rstrip("/")
    sys.exit("IR-500K dataset not found: attach the dataset (rgb/, ir/, manifest.csv) to this kernel")


def load_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:                           # no secret: train without uploading
        print(f"[run] no HF_TOKEN secret ({type(e).__name__}): checkpoints stay local only")


def main() -> None:
    code, data = find_code(), find_data()
    print(f"[run] code {code}  data {data}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", f"{code}/requirements.txt"])
    load_token()
    import torch
    n_gpu = torch.cuda.device_count()
    env = {**os.environ, "PYTHONPATH": code, "PYTHONUNBUFFERED": "1"}
    train = ["-m", "geoloc.train.spectradino.train", "--config", f"{code}/configs/spectradino_t.yaml",
             "--run-dir", RUN_DIR, "--resume", "auto", "--time-budget-h", str(TIME_BUDGET_H),
             "--set", f"data.root={data}"] + EXTRA_SET
    if os.environ.get("HF_TOKEN") and not HF_REPO.startswith("YOUR_"):
        train += ["--hf-repo", HF_REPO]
    cmd = ([sys.executable] + train if n_gpu < 2 else
           [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}"] + train[0:])
    print(f"[run] {n_gpu} GPU(s)")
    subprocess.check_call(cmd, env=env, cwd=WORK)


if __name__ == "__main__":
    main()
