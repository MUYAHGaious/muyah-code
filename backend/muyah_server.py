"""
MUYAH-CODE model server for Google Colab or any Linux GPU machine (RunPod, Lambda, a home server...).

Starts an OpenAI-compatible server, publishes it through a tunnel, verifies it end to end, and prints the exact
`muyah connect ...` command to run on your computer.

Engines
  vllm      fast GPU serving of HF models (default). Native tool calling via --tool-call-parser.
  llamacpp  GGUF models on llama.cpp's llama-server (built from source with CUDA the first time).
            MUYAH_MODEL is "<hf repo>:<file.gguf>" or the path of a .gguf file.
  colibri   huge MoE models (GLM-5.x, DeepSeek-V4, Kimi...) streamed from NVMe/RAM (github.com/JustVugg/colibri).

Tunnels (tried in the order given in MUYAH_TUNNELS; the first that opens is the one to connect to)
  cloudflare  quick tunnel: stays up for the whole session, but drops a request that stays silent for ~100s
              (HTTP 524). colibri and llama.cpp send something at least every few seconds while they work.
  pinggy      SSH tunnel: never drops a slow request, but a free address stops after 60 minutes.

The address is public, so the server asks for an API key: a random one unless you set MUYAH_SERVER_API_KEY
(set it to "off" for no key). The printed `muyah connect` line carries it.

Configure with environment variables (or edit SETTINGS below), then run:  python muyah_server.py
"""

import glob
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

SETTINGS = {
    "ENGINE": os.environ.get("MUYAH_ENGINE", "vllm"),
    # vllm: HF model id. colibri: HF repo to download (or a local dir). llamacpp: "<hf repo>:<file.gguf>" or a file.
    "MODEL": os.environ.get("MUYAH_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"),
    "CTX": int(os.environ.get("MUYAH_CTX", "32768")),
    "PORT": int(os.environ.get("MUYAH_PORT", "8000")),
    "TUNNELS": os.environ.get("MUYAH_TUNNELS", "cloudflare,pinggy"),
    "MODELS_DIR": os.environ.get("MUYAH_MODELS_DIR", "/workspace/models"),
    # colibri only
    "COLIBRI_DIR": os.environ.get("MUYAH_COLIBRI_DIR", "/workspace/colibri"),
    "COLIBRI_TARGET": os.environ.get("MUYAH_COLIBRI_TARGET", ""),  # e.g. deepseek-v4 (make target)
    "COLIBRI_MAKE_ARGS": os.environ.get("MUYAH_COLIBRI_MAKE_ARGS", "CUDA=1"),
    "COLIBRI_RAM_GB": os.environ.get("MUYAH_COLIBRI_RAM_GB", ""),
    # llamacpp only
    "LLAMA_DIR": os.environ.get("MUYAH_LLAMA_DIR", "/workspace/llama.cpp"),
    "LLAMA_REF": os.environ.get("MUYAH_LLAMA_REF", "master"),      # branch, tag or commit to build
    "LLAMA_ARGS": os.environ.get("MUYAH_LLAMA_ARGS", ""),          # extra llama-server flags, e.g. "--top-k 20"
    "MMPROJ": os.environ.get("MUYAH_MMPROJ", ""),                  # vision tower in the same repo, e.g. "mmproj-*.gguf"
    "MODEL_ID": os.environ.get("MUYAH_MODEL_ID", ""),              # the name clients see (default: from the file)
    # the key clients must send. "" = a random one, "off" = none
    "API_KEY": os.environ.get("MUYAH_SERVER_API_KEY", ""),
}
LOG_DIR = os.environ.get("MUYAH_LOG_DIR", "/tmp/muyah-server")
# free Pinggy addresses end in .a.free.pinggy.link
PINGGY_URL = r"https://[-a-zA-Z0-9]+\.a\.(?:free\.)?pinggy\.(?:link|online)"
CLOUDFLARE_URL = r"https://[-a-zA-Z0-9]+\.trycloudflare\.com"


def sh(cmd, check=True, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, **kw)


def log_path(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    return os.path.join(LOG_DIR, name + ".log")


def tail(path, n=5):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def http_json(url, payload=None, timeout=10, api_key=""):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key or 'none'}"}
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def daemon(argv, name, env=None):
    """Start detached from the notebook kernel so interrupting a cell does not kill the server."""
    out = open(log_path(name), "w")  # noqa: SIM115 - lives as long as the daemon
    return subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})},
                            start_new_session=True)


def stop(pattern):
    """Stop what an earlier run left behind (a minimal image may have no pkill: then nothing was running either)."""
    if shutil.which("pkill"):
        subprocess.run(["pkill", "-f", pattern])


def api_key_for(setting):
    """The key clients must send: yours, a random one when you gave none, or none at all for "off"."""
    if setting.strip().lower() == "off":
        return ""
    return setting or secrets.token_urlsafe(18)


# ---------------------------------------------------------------------------------------------- engines

def start_vllm(s):
    if shutil.which("vllm") is None:
        sh([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm"])
    parser = "llama3_json" if "llama" in s["MODEL"].lower() else "hermes"
    argv = ["vllm", "serve", s["MODEL"], "--host", "0.0.0.0", "--port", str(s["PORT"]),
            "--max-model-len", str(s["CTX"]), "--enable-auto-tool-choice", "--tool-call-parser", parser,
            "--enable-prefix-caching", "--trust-remote-code"]
    if s["API_KEY"]:
        argv += ["--api-key", s["API_KEY"]]
    env = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
    return daemon(argv, "server", env), s["MODEL"]


def start_colibri(s):
    cdir = s["COLIBRI_DIR"]
    if not os.path.isdir(os.path.join(cdir, ".git")):
        os.makedirs(os.path.dirname(cdir) or ".", exist_ok=True)
        sh(["git", "clone", "--depth", "1", "https://github.com/JustVugg/colibri.git", cdir])
    if s["COLIBRI_TARGET"]:
        sh(["make", "-C", os.path.join(cdir, "c"), s["COLIBRI_TARGET"], *shlex.split(s["COLIBRI_MAKE_ARGS"])])
    model = s["MODEL"]
    if not os.path.isdir(model):
        local = os.path.join(s["MODELS_DIR"], model.split("/")[-1])
        if not os.path.exists(os.path.join(local, "config.json")):
            free = shutil.disk_usage(s["MODELS_DIR"] if os.path.isdir(s["MODELS_DIR"]) else "/").free / 1024 ** 3
            print(f"Downloading {model} ({free:.0f} GB free)...", flush=True)
            sh([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"])
            sh(["hf", "download", model, "--local-dir", local])
        model = local
    model_id = os.path.basename(model.rstrip("/")) + "-colibri"
    argv = [os.path.join(cdir, "c", "coli"), "serve", "--model", model, "--ctx", str(s["CTX"]),
            "--host", "0.0.0.0", "--port", str(s["PORT"]), "--allowed-host", "*", "--model-id", model_id]
    if s["COLIBRI_RAM_GB"]:
        argv += ["--ram", s["COLIBRI_RAM_GB"]]
    # colibri runs its own threads: more of them than the machine has only makes them fight each other
    env = {"COLI_ALLOW_INSECURE_BIND": "1", "COLI_ALLOWED_HOSTS": "*",
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS") or str(max(1, (os.cpu_count() or 4) - 2))}
    if s["API_KEY"]:
        env["COLI_API_KEY"] = s["API_KEY"]
    return daemon(argv, "server", env), model_id


def split_gguf(model):
    """"<hf repo>:<file.gguf>" -> (repo, file)."""
    repo, _, name = model.partition(":")
    if not repo or not name.lower().endswith(".gguf"):
        raise SystemExit("For llamacpp, set MUYAH_MODEL to '<hf repo>:<file.gguf>' or to the path of a .gguf file. "
                         f"Got: {model!r}")
    return repo, name


def model_id_for(path):
    """A short name for clients, from the file: .../Qwen3-Coder-Q4_K_M.gguf -> qwen3-coder-q4-k-m."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return re.sub(r"[^a-z0-9.]+", "-", stem).strip("-")


def gguf_files(s):
    """The model file (downloaded when it is not there yet) and its vision tower, if one was asked for."""
    model = s["MODEL"]
    if os.path.isfile(model):
        folder = os.path.dirname(model)
    else:
        repo, name = split_gguf(model)
        folder = os.path.join(s["MODELS_DIR"], repo.split("/")[-1])
        model = os.path.join(folder, name)
        wanted = [] if os.path.isfile(model) else [[name]]
        if s["MMPROJ"] and not glob.glob(os.path.join(folder, s["MMPROJ"])):
            wanted.append(["--include", s["MMPROJ"]])
        if wanted:
            sh([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"])
            for what in wanted:          # only the files that are served: a repo often holds several models
                sh(["hf", "download", repo, *what, "--local-dir", folder])
    mmproj = sorted(glob.glob(os.path.join(folder, s["MMPROJ"]))) if s["MMPROJ"] else []
    return model, (mmproj[0] if mmproj else None)


def start_llamacpp(s):
    ldir = s["LLAMA_DIR"]
    binary = shutil.which("llama-server") or os.path.join(ldir, "build", "bin", "llama-server")
    if not os.path.exists(binary):
        if not os.path.isdir(os.path.join(ldir, ".git")):
            os.makedirs(os.path.dirname(ldir) or ".", exist_ok=True)
            sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", ldir])
        sh(["git", "-C", ldir, "fetch", "--depth", "1", "origin", s["LLAMA_REF"]])
        sh(["git", "-C", ldir, "reset", "--hard", "FETCH_HEAD"])
        build = os.path.join(ldir, "build")
        cuda = "ON" if shutil.which("nvidia-smi") else "OFF"
        sh(["cmake", "-B", build, "-S", ldir, f"-DGGML_CUDA={cuda}", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"])
        sh(["cmake", "--build", build, "--config", "Release", "--target", "llama-server",
            "-j", str(os.cpu_count() or 4)])
    model, mmproj = gguf_files(s)
    model_id = s["MODEL_ID"] or model_id_for(model)
    argv = [binary, "-m", model, "--alias", model_id, "--host", "0.0.0.0", "--port", str(s["PORT"]),
            "-ngl", "999", "-c", str(s["CTX"])]
    if mmproj:
        argv += ["--mmproj", mmproj]
    if s["API_KEY"]:
        argv += ["--api-key", s["API_KEY"]]
    return daemon(argv + shlex.split(s["LLAMA_ARGS"]), "server"), model_id


ENGINES = {"vllm": start_vllm, "colibri": start_colibri, "llamacpp": start_llamacpp}


def wait_ready(proc, s, timeout=3600):
    url = f"http://127.0.0.1:{s['PORT']}/v1/models"
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited with code {proc.returncode}:\n{tail(log_path('server'), 30)}")
        try:
            data = http_json(url, timeout=3, api_key=s["API_KEY"])
            return [m["id"] for m in data.get("data", [])]
        except Exception:
            pass
        elapsed = int(time.time() - start)
        if elapsed % 30 == 0:
            print(f"[{elapsed}s] loading... {tail(log_path('server'), 1).strip()[-120:]}", flush=True)
        time.sleep(2)
    raise RuntimeError("Server not ready in time; see " + log_path("server"))


# ---------------------------------------------------------------------------------------------- tunnels

def wait_for_address(name, pattern):
    for _ in range(30):
        time.sleep(1.5)
        urls = re.findall(pattern, tail(log_path(name), 80))
        if urls:
            return urls[-1]
    print(f"{name}: no address after 45s. Its log says:\n{tail(log_path(name), 6) or '(nothing)'}", flush=True)
    return None


def tunnel_pinggy(port):
    if shutil.which("ssh") is None:
        print("pinggy: ssh is not installed", flush=True)
        return None
    stop("a.pinggy.io")
    daemon(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-p", "443",
            f"-R0:127.0.0.1:{port}", "a.pinggy.io"], "pinggy")
    return wait_for_address("pinggy", PINGGY_URL)


def tunnel_cloudflare(port):
    if shutil.which("cloudflared") is None:
        sh("curl -L --fail -s https://github.com/cloudflare/cloudflared/releases/latest/download/"
           "cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
           check=False)
    if shutil.which("cloudflared") is None:
        print("cloudflare: cloudflared could not be installed", flush=True)
        return None
    stop("cloudflared tunnel")
    daemon(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--http-host-header",
            f"localhost:{port}", "--no-autoupdate"], "cloudflared")
    return wait_for_address("cloudflared", CLOUDFLARE_URL)


TUNNELS = {"pinggy": tunnel_pinggy, "cloudflare": tunnel_cloudflare}
TUNNEL_NOTES = {"cloudflare": "stays up, but fails with HTTP 524 if the server is silent for 100 seconds",
                "pinggy": "never cuts a slow request, but a free address stops after 60 minutes"}


def best_tunnel(urls, order):
    """The address to connect to: the first tunnel of MUYAH_TUNNELS that opened."""
    for name in [t.strip() for t in order.split(",") if t.strip()]:
        if name in urls:
            return urls[name]
    return next(iter(urls.values()), None)


def verify(base, model, api_key):
    try:
        r = http_json(base + "/chat/completions", {"model": model, "max_tokens": 32, "temperature": 0,
                                                   "messages": [{"role": "user", "content": "Reply PONG only."}]},
                      timeout=600, api_key=api_key)
        text = (r["choices"][0]["message"].get("content") or "").strip()
        return True, text or "(no visible text: a thinking model spends a short test on thinking)"
    except Exception as e:
        return False, str(e)


def main():
    s = SETTINGS
    s["API_KEY"] = api_key_for(s["API_KEY"])
    print(f"=== MUYAH server: engine={s['ENGINE']} model={s['MODEL']} ctx={s['CTX']} ===", flush=True)
    for pat in ("vllm serve", "coli serve", "llama-server"):
        stop(pat)
    start = ENGINES.get(s["ENGINE"])
    if start is None:
        raise SystemExit(f"Unknown ENGINE {s['ENGINE']!r}; use one of: {', '.join(ENGINES)}")
    proc, model_id = start(s)
    served = wait_ready(proc, s)
    model_id = served[0] if served else model_id
    print(f"Server ready locally. Models: {served}", flush=True)

    urls = {}
    for name in [t.strip() for t in s["TUNNELS"].split(",") if t.strip()]:
        fn = TUNNELS.get(name)
        url = fn(s["PORT"]) if fn else None
        if url:
            urls[name] = url + "/v1"
            print(f"{name} tunnel: {url}/v1", flush=True)
    if not urls:
        print("No public tunnel could be opened; the server is only reachable inside this machine.")
        return

    best = best_tunnel(urls, s["TUNNELS"])
    ok, out = verify(best, model_id, s["API_KEY"])
    print(("PONG test through the tunnel OK: " + out) if ok else ("Tunnel test warning: " + out), flush=True)
    key = f" --api-key {s['API_KEY']}" if s["API_KEY"] else ""
    rest = f" --model {model_id} --engine {s['ENGINE']} --context-window {s['CTX']}{key}"
    print("\n" + "=" * 72)
    print("READY. On your computer run:\n")
    print(f"    muyah connect {best}{rest}\n")
    for name, url in urls.items():
        if url != best:
            print(f"    second address ({name}): muyah connect {url}{rest}")
    for name in urls:
        print(f"  {name}: {TUNNEL_NOTES.get(name, '')}")
    if s["API_KEY"]:
        print("  The key guards your GPU: keep it private. It changes every time this runs unless you set one.")
    print("=" * 72, flush=True)


def monitor():
    """Tail the server log live (Ctrl+C / cell stop only stops the monitor)."""
    path = log_path("server")
    with open(path, encoding="utf-8", errors="replace") as f:
        f.seek(0, 2)
        try:
            while True:
                line = f.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.3)
        except KeyboardInterrupt:
            print("monitor stopped (server keeps running)")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if len(sys.argv) > 1 and sys.argv[1] == "monitor":
        monitor()
    else:
        main()
