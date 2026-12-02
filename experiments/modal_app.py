"""Run Kalypso (with block operators) on Modal GPUs.

Each container starts one vLLM + Kalypso server (vLLM 0.29 image with this
repository's Kalypso package layered on by docker/kalypso/prepare.py), then
runs a list of experiment cells one after another.  Before every cell the
prefix cache is reset; vLLM's /metrics are read before and after the cell and
sampled while it runs (peak KV-cache usage).

Driven by experiments/run.py, which shards cells over containers with .map().
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("KALYPSO_GPU", "L4")
MODEL = os.environ.get("KALYPSO_MODEL", "Qwen/Qwen3-4B")
MAX_LEN = int(os.environ.get("KALYPSO_MAX_LEN", "32768"))
GPU_UTIL = float(os.environ.get("KALYPSO_GPU_UTIL", "0.85"))

app = modal.App(os.environ.get("KALYPSO_APP", "kalypso-blocks-l4"))
hf_cache = modal.Volume.from_name("kalypso-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.29.0", add_python=None)
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  "python3 -m pip install -q requests aiohttp")
    .env({"HF_HOME": "/cache/huggingface", "VLLM_SERVER_DEV_MODE": "1",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "experiments" / "data_built", "/data")
    .add_local_dir(ROOT / "vllm" / "kalypso", "/opt/kalypso-source/vllm/kalypso",
                   ignore=["**/__pycache__/**", "**/sample_data/**"])
    .add_local_file(ROOT / "vllm" / "entrypoints" / "openai" / "api_server.py",
                    "/opt/kalypso-source/vllm/entrypoints/openai/api_server.py")
    .add_local_dir(ROOT / "docker" / "kalypso", "/opt/kalypso-source/docker/kalypso")
    .add_local_file(ROOT / "experiments" / "cell.py", "/root/cell.py")
)

PORT = 8000
BASE = f"http://127.0.0.1:{PORT}"


def _prepare_overlay():
    import importlib.util
    target = next(iter(importlib.util.find_spec("vllm").submodule_search_locations))
    marker = Path(target) / "kalypso" / ".prepared"
    if marker.exists():
        return
    subprocess.run([sys.executable, "/opt/kalypso-source/docker/kalypso/prepare.py",
                    "--source", "/opt/kalypso-source", "--target", target], check=True)
    marker.write_text("ok")


def _start_server(log_path="/tmp/vllm.log"):
    import requests
    cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", MODEL,
           "--port", str(PORT), "--enable-prefix-caching", "--enable-prompt-tokens-details",
           "--no-async-scheduling", "--api-server-count", "1",
           "--max-model-len", str(MAX_LEN), "--gpu-memory-utilization", str(GPU_UTIL),
           "--scheduling-policy", "priority", "--dtype", "bfloat16",
           "--max-num-seqs", "128",
           # Guided block replies use xgrammar. vLLM's default "auto" already
           # picks xgrammar for our schemas; pinning it makes an unsupported
           # schema fail loudly instead of silently falling back to guidance.
           "--structured-outputs-config", '{"backend": "xgrammar"}']
    env = dict(os.environ, KALYPSO_MAX_MODEL_LEN=str(MAX_LEN))
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 1200:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited:\n" + Path(log_path).read_text()[-6000:])
        try:
            if requests.get(f"{BASE}/health", timeout=2).ok and \
                    requests.get(f"{BASE}/v1/semantic/healthz", timeout=2).ok:
                return proc, time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("vLLM did not start:\n" + Path(log_path).read_text()[-6000:])


@app.function(image=image, gpu=GPU, timeout=4 * 3600, volumes={"/cache": hf_cache},
              max_containers=int(os.environ.get("KALYPSO_MAX_CONTAINERS", "10")))
def run_cells(cells: list[dict], warmup: bool = True) -> list[dict]:
    sys.path.insert(0, "/root")
    import cell as C
    _prepare_overlay()
    proc, startup = _start_server()
    hf_cache.commit()
    out = []
    try:
        if warmup:
            C.warmup(BASE)
        for c in cells:
            rec = C.run_cell(BASE, c)
            rec["gpu"] = GPU
            rec["model"] = MODEL
            rec["server_startup_sec"] = round(startup, 1)
            out.append(rec)
            print(json.dumps({k: rec.get(k) for k in ("cell_id", "ok", "latency_sec", "error")}),
                  flush=True)
    finally:
        proc.terminate()
    return out


@app.function(image=image, gpu=GPU, timeout=1800, volumes={"/cache": hf_cache})
def smoke() -> dict:
    """Start the server and answer one block query and one per-row query."""
    sys.path.insert(0, "/root")
    import cell as C
    _prepare_overlay()
    proc, startup = _start_server()
    hf_cache.commit()
    try:
        res = {"startup_sec": startup, "kv": C.kv_capacity(BASE)}
        for c in C.smoke_cells():
            r = C.run_cell(BASE, c)
            res[c["cell_id"]] = {k: r.get(k) for k in ("ok", "error", "latency_sec", "metrics",
                                                       "num_output_rows", "summary")}
        res["log_tail"] = Path("/tmp/vllm.log").read_text()[-3000:]
        return res
    finally:
        proc.terminate()


# ---------------------------------------------------------------- report build
tex_image = (modal.Image.debian_slim()
             .apt_install("texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra",
                          "texlive-fonts-recommended", "texlive-science", "latexmk"))


@app.function(image=tex_image.apt_install("poppler-utils"), timeout=600)
def render_pages(pdf: bytes, dpi: int = 70) -> list[bytes]:
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "r.pdf").write_bytes(pdf)
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "r.pdf", "p"], cwd=d, check=True)
    return [p.read_bytes() for p in sorted(d.glob("p-*.png"))]


@app.function(image=tex_image, timeout=600)
def build_pdf(files: dict[str, bytes], main: str = "final_report.tex") -> bytes:
    import tempfile
    d = Path(tempfile.mkdtemp())
    for name, data in files.items():
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", main],
                       cwd=d, capture_output=True, text=True)
    pdf = d / main.replace(".tex", ".pdf")
    if not pdf.exists():
        raise RuntimeError(r.stdout[-5000:] + r.stderr[-2000:])
    return pdf.read_bytes()
