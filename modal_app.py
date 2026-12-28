"""Run ashLM's stages on Modal. The ONLY file in the project that knows about Modal.

Every function here does three things: pick the hardware, attach storage, and run the same command
you would type on any other machine (`python -m scripts.<stage> ...` or `torchrun ...`). The training
code never imports modal, so it runs unchanged anywhere.

Run from the repo root (modal is not a project dependency, so `--with modal` adds it for the call):

    uv run --with modal modal run modal_app.py::download_data --num-shards 230
    uv run --with modal modal run modal_app.py::train_tokenizer
    uv run --with modal modal run --detach modal_app.py::pretrain --args "--depth 26 --run d26"

`--detach` keeps a long run going if your laptop sleeps or disconnects. Follow it in the Modal
dashboard or W&B. Re-running the same pretrain command resumes from the newest checkpoint.
"""

import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

PROJECT_DIR = Path(__file__).parent
REMOTE_PROJECT = "/root/ashlm"
VOLUME_MOUNT = "/vol"

app = modal.App("ashlm")

# Persistent disk shared by all functions: data shards, tokenizer, checkpoints (ASHLM_BASE_DIR).
volume = modal.Volume.from_name("ashlm", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # torch.compile's Triton backend compiles small C helpers at runtime, so it needs a C compiler.
    .apt_install("build-essential")
    # Exactly the package versions in uv.lock (CUDA 12.8 torch, since this is Linux). This layer is
    # cached and only rebuilt when pyproject.toml or uv.lock change.
    .uv_sync(uv_project_dir=str(PROJECT_DIR))
    .env({
        "ASHLM_BASE_DIR": f"{VOLUME_MOUNT}/ashlm",  # the one setting that points our code at the Volume
        "HF_HOME": f"{VOLUME_MOUNT}/hf",  # Hugging Face datasets cache: download SmolTalk/MMLU/... once
        "PYTHONUNBUFFERED": "1",  # print immediately, so logs stream live
        "OMP_NUM_THREADS": "1",  # 8 training processes share the CPUs; don't oversubscribe them
    })
    # Our code, mounted fresh at every start (no image rebuild when code changes). Last, on purpose.
    .add_local_dir(str(PROJECT_DIR), remote_path=REMOTE_PROJECT,
                   ignore=[".venv", "**/.venv", ".git", "**/__pycache__", "**/*.pyc", ".pytest_cache"])
)


def run(cmd: list, job: str) -> None:
    """Run a command in the project folder; raise if it fails.

    Output is streamed live (Modal dashboard / terminal) AND copied to
    /vol/ashlm/logs/<job>-<UTC time>.log, so the complete raw log of every job (all 8 processes,
    warnings and crash tracebacks included) stays on our own Volume.
    """
    log_dir = Path(VOLUME_MOUNT) / "ashlm" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}.log"
    print(f"$ {' '.join(cmd)}\n(full log: {log_path})", flush=True)
    with open(log_path, "w", buffering=1) as log_file:
        log_file.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(cmd, cwd=REMOTE_PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        code = proc.wait()
        log_file.write(f"[exit code {code}]\n")
    if code != 0:
        raise RuntimeError(f"{job} failed with exit code {code}; see {log_path}")


class PeriodicCommit:
    """Persist the Volume every few minutes while a long job runs.

    Files written to a Volume become durable when it is committed. If the container died between
    commits, the newest checkpoint could be lost. Committing mid-write is safe for us: checkpoint
    files are written under temporary names and the meta.json "complete" marker comes last.
    """

    def __init__(self, every_seconds: int = 300):
        self.every = every_seconds
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.wait(self.every):
            try:
                volume.commit()
            except Exception as e:  # never let bookkeeping kill the training job
                print(f"[modal_app] periodic volume commit failed: {e}", flush=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        volume.commit()


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=8192, timeout=2 * 60 * 60)
def download_data(num_shards: int = 230):
    """ClimbMix shards onto the Volume. CPU only: downloading needs network, not GPUs."""
    with PeriodicCommit():
        run([sys.executable, "-m", "scripts.download_data", "-n", str(num_shards), "-w", "16"], job="download_data")


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=32, memory=65536, timeout=60 * 60)
def train_tokenizer(max_chars: float = 2e9):
    """The 32,768-token tokenizer from 2B characters. rustbpe uses all 32 cores."""
    with PeriodicCommit():
        run([sys.executable, "-m", "scripts.train_tokenizer", "--max-chars", str(max_chars)], job="train_tokenizer")


@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=15 * 60)
def check_gpu():
    """One H100 (1/8 the price): FA3 loads and matches reference attention. Run before pretrain."""
    run([sys.executable, "-m", "scripts.check_attention"], job="check_gpu")


@app.function(
    image=image,
    gpu="H100:8",
    volumes={VOLUME_MOUNT: volume},
    secrets=[modal.Secret.from_name("wandb")],  # provides WANDB_API_KEY; the code just reads the env var
    timeout=8 * 60 * 60,  # hard ceiling; use --time-limit-minutes for a graceful, resumable stop
)
def pretrain(args: str = "--depth 26 --run d26"):
    """8xH100 pretraining: the same torchrun command as on any 8-GPU machine."""
    with PeriodicCommit():
        run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
             "-m", "scripts.pretrain", *shlex.split(args)], job="pretrain")


def torchrun(script: str, args: str, job: str) -> None:
    run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
         "-m", script, *shlex.split(args)], job=job)


@app.function(image=image, volumes={VOLUME_MOUNT: volume}, cpu=8, memory=32768, timeout=60 * 60)
def prepare_sft():
    """CPU only: download and cache the SFT/eval datasets on the Volume, so 8 GPUs never wait on downloads."""
    with PeriodicCommit():
        run([sys.executable, "-m", "scripts.sft", "--prepare-only"], job="prepare_sft")


@app.function(image=image, gpu="H100:8", volumes={VOLUME_MOUNT: volume},
              secrets=[modal.Secret.from_name("wandb")], timeout=3 * 60 * 60)
def sft(args: str = "--run sft"):
    """8xH100 supervised fine-tuning of the pretrained model (checkpoints/base -> checkpoints/sft)."""
    with PeriodicCommit():
        torchrun("scripts.sft", args, job="sft")


@app.function(image=image, gpu="H100:8", volumes={VOLUME_MOUNT: volume}, timeout=2 * 60 * 60)
def chat_eval(args: str = "--stage sft --tag d26"):
    """8xH100 benchmark run (ARC, MMLU, GSM8K, spelling) on a chat checkpoint."""
    with PeriodicCommit():
        torchrun("scripts.chat_eval", args, job="chat_eval")


@app.function(image=image, gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=30 * 60)
def rl_probe(args: str = "--model-tag probe --num-steps 3 --examples-per-step 2 --eval-every -1 --no-save"):
    """One GPU, 3 real RL steps: measures generation speed (the cost driver) before paying for eight."""
    run([sys.executable, "-m", "scripts.rl", *shlex.split(args)], job="rl_probe")


@app.function(image=image, gpu="H100:8", volumes={VOLUME_MOUNT: volume},
              secrets=[modal.Secret.from_name("wandb")], timeout=3 * 60 * 60)
def rl(args: str = "--run rl"):
    """8xH100 reinforcement learning on GSM8K (checkpoints/sft/d26-id -> checkpoints/rl/d26)."""
    with PeriodicCommit():
        torchrun("scripts.rl", args, job="rl")
