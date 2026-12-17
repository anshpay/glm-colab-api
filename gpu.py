import os, subprocess as sp, shutil, pathlib, time, requests, threading
from pathlib import Path

root = Path("/content/glm")
root.mkdir(exist_ok=True)
os.chdir(root)
gpu = sp.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
    text=True,
).strip()
print(gpu, "MiB free", flush=True)
assert ("6000" in gpu or "A100" in gpu) and int(gpu.split(",")[-1]) > 78000, (
    "Select G4 or A100 80 GB with High-RAM"
)
repo = "huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF"
names = [f"GLM-5.3-Flash-UD-Q2_K_XL-{i:05d}-of-00004.gguf" for i in range(1, 5)]
print("Disk free GB", shutil.disk_usage(".").free / 1e9, flush=True)
assert (
    shutil.disk_usage(".").free
    + sum(p.stat().st_size for p in Path("UD-Q2_K_XL").glob("*.gguf"))
    > 115e9
), "Insufficient disk"
if not Path("build/bin/llama-server").exists():
    build = sp.Popen(
        "set -e; test -d llama.cpp || git clone --depth 1 https://github.com/ggml-org/llama.cpp; cmake -S llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release; cmake --build build --target llama-server -j4",
        shell=True,
        stdout=open("build.log", "w"),
        stderr=sp.STDOUT,
    )
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import hf_hub_download, HfApi

revision = HfApi().model_info(repo).sha
print("Model revision", revision)
for n in names:
    print(n, flush=True)
    hf_hub_download(repo, "UD-Q2_K_XL/" + n, local_dir=".", revision=revision)
if "build" in globals() and build.wait():
    raise RuntimeError(Path("build.log").read_text()[-1500:])
print("Ready to load")

import json

base = "http://127.0.0.1:8091"


def post(path, **data):
    r = requests.post(base + path, json=data, timeout=600)
    if not r.ok:
        raise RuntimeError(r.text[:500])
    return r.json()


def infer(messages, n=1024):
    return post(
        "/v1/chat/completions",
        model="glm",
        messages=messages,
        max_tokens=n,
        temperature=0.7,
        chat_template_kwargs={"enable_thinking": False},
    )


import psutil

for proc in psutil.process_iter(["name", "cmdline"]):
    args = proc.info["cmdline"] or []
    if (
        proc.info["name"] == "llama-server"
        and "8091" in args
        and "glm" in args
        and any(names[0] in a for a in args)
    ):
        if any(
            slot["is_processing"]
            for slot in requests.get(base + "/slots", timeout=5).json()
        ):
            raise RuntimeError("GLM is busy. Wait for the current reply.")
        proc.terminate()
        proc.wait(timeout=30)
threads = [
    "-t",
    str(min(8, os.cpu_count() or 6)),
    "-tb",
    str(min(12, os.cpu_count() or 6)),
    "-ub",
    "512",
    "--cache-prompt",
]
for layers in [13, 14, 18, 24, 32]:
    server = sp.Popen(
        [
            "build/bin/llama-server",
            "-m",
            "UD-Q2_K_XL/" + names[0],
            "--host",
            "127.0.0.1",
            "--port",
            "8091",
            "-c",
            "32768",
            "-np",
            "1",
            "-ngl",
            "99",
            "-ncmoe",
            str(layers),
            "-fa",
            "on",
            "--jinja",
            "--alias",
            "glm",
        ]
        + threads,
        start_new_session=True,
        stdout=open("server.log", "w"),
        stderr=sp.STDOUT,
    )
    for _ in range(300):
        if server.poll() != None:
            break
        try:
            if requests.get(base + "/health", timeout=2).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        server.terminate()
        raise TimeoutError("See server.log")
    if server.poll() == None:
        break
    print(Path("server.log").read_text()[-600:])
else:
    raise RuntimeError("Load failed. Check server.log")
print("CPU expert layers", layers)
test = infer(
    [dict(role="user", content="Count from one to one hundred in words.")], 128
)
print(test.get("timings", test.get("usage")))
print(test["choices"][0]["message"]["content"])
