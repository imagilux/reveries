#!/usr/bin/env python3
"""Speed and accuracy of reveries and of llama.cpp, with the same model file.

  bench/bench.py MODEL_DIR MODEL.gguf [--draft HEAD.gguf]

Prints the tables, and writes all single results to bench/results/.
Needs the image of compose.yml, a free port 8080, and nothing else on
the GPU. With a draft head and 5 starts it takes about two hours.
"""
import argparse, datetime, glob, hashlib, json, os, re, statistics
import subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "reveries-bench"
URL = "http://127.0.0.1:8080"
# the long chats read this fixed version of our code
TEXT_COMMIT = "ed24b13"
TEXT_FILES = ["llama.cpp.patch", "engine/common/io-engine.cpp", "engine/src/llama-kv-tier.cpp",
              "engine/src/llama-moe-ram.cpp", "engine/ggml/src/ggml-cuda/kv-paging.cu",
              "engine/tests/test-io-engine.cpp", "engine/tests/test-kv-paging.cpp"]
LICENSES = ["GPL-3", "Apache-2.0", "MPL-1.1", "LGPL-2.1", "GFDL-1.3", "MPL-2.0", "CC0-1.0"]
CODE = "Write a Python class for an LRU cache with get and put methods, with comments and a short usage example."
TEXT = "Explain in detail how a four-stroke diesel engine works, and how it differs from a petrol engine."
CHATS = {"short": 0, "64k": 64000, "200k": 200000}


def sh(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw).stdout.strip()


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def post(path, body, timeout=3600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def available():
    return int(re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo"))[1]) / 2**20


def gpu_used():
    return max([int(read(p, "0")) for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")] or [0]) / 2**30


def gpu_temp():
    # the hottest spot of all cards
    return max([int(read(p, "0")) for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input")] or [0]) / 1000


def pid():
    return sh("docker", "inspect", "-f", "{{.State.Pid}}", NAME)


def mapped():
    # what the server uses of the model file in the file cache
    m = re.search(r"RssFile:\s+(\d+)", read(f"/proc/{pid()}/status"))
    return int(m[1]) / 2**20 if m else 0.0


def stopped_ms():
    # how long the driver has stopped the queues of the server
    return sum(int(read(p, "0")) for p in glob.glob(f"/sys/class/kfd/kfd/proc/{pid()}/stats_*/evicted_ms"))


def docker(args, entry, options):
    cmd = ["docker", "run", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri", "--ulimit", "memlock=-1",
           "-e", f"HIP_VISIBLE_DEVICES={args.gpu}", "-v", f"{os.path.abspath(args.model_dir)}:/models:ro"]
    return cmd + entry + [args.image] + options


def setups(args):
    size = str(args.ctx)
    res = {
        "llama.cpp, default settings": ["--io-engine", "genesis"],
        "llama.cpp, tuned": ["--io-engine", "genesis", "--ctx-size", size] + args.tuned.split(),
        "reveries": ["--io-engine", "reveries"],
    }
    if args.draft:
        head = ["--model-draft", f"/models/{args.draft}", "--spec-draft-n-ubatch", "512"]
        res["llama.cpp, tuned, draft head"] = ["--io-engine", "genesis", "--ctx-size", size] + args.tuned_draft.split() + head
        res["reveries, draft head"] = res["reveries"] + head + ["--spec-draft-n-max", "3"]
    for i, extra in enumerate(args.add):
        name, _, options = extra.partition("=")
        res[name] = options.split()
    return {k: v for k, v in res.items() if not args.only or any(re.fullmatch(o, k) for o in args.only)}


class Server:
    def __init__(self, args, options):
        sh("docker", "rm", "-f", NAME)
        self.free = available()
        cmd = docker(args, ["-d", "-p", "127.0.0.1:8080:8080"], ["--host", "0.0.0.0", "--port", "8080", "--model", f"/models/{args.model}"] + options)
        started = time.time()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        while True:
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if sh("docker", "inspect", "-f", "{{.State.Running}}", NAME) != "true":
                raise RuntimeError("the server stopped:\n" + self.log()[-3000:])
            if time.time() - started > 900:
                raise RuntimeError("the server is not ready after 15 minutes:\n" + self.log()[-3000:])
            time.sleep(0.5)
        self.load_s = time.time() - started

    def log(self):
        r = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True)
        return r.stdout + r.stderr

    def close(self):
        sh("docker", "stop", "-t", "30", NAME)
        sh("docker", "rm", "-f", NAME)

    def chat(self, messages, n):
        body = {"messages": messages, "max_tokens": n, "temperature": 0, "stream": True, "cache_prompt": True, "timings_per_token": True}
        t0 = last = time.time()
        first, gap, text, timings, stopped = None, 0.0, "", {}, stopped_ms()
        with post("/v1/chat/completions", body) as r:
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                timings = d.get("timings") or timings
                delta = (d.get("choices") or [{}])[0].get("delta", {})
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    now = time.time()
                    gap = max(gap, now - last) if first else 0.0
                    first = first or now - t0
                    last = now
                    text += piece
        return {"read": timings["prompt_n"], "read_tps": timings["prompt_per_second"], "written": timings["predicted_n"],
                "write_tps": timings["predicted_per_second"], "drafted": timings.get("draft_n", 0),
                "kept": timings.get("draft_n_accepted", 0), "first_s": first, "longest_gap_s": gap,
                "stopped_ms": stopped_ms() - stopped, "text": text}


def answer(args, server, messages):
    if args.cool:
        # read the text first, then let the GPU rest
        server.chat(messages, 1)
        end = time.time() + 300
        while gpu_temp() > args.cool and time.time() < end:
            time.sleep(0.5)
    return server.chat(messages, args.n_write)


def texts(args):
    show = lambda f: subprocess.run(["git", "-C", ROOT, "show", f"{TEXT_COMMIT}:{f}"], capture_output=True, text=True, check=True).stdout
    prose = subprocess.run(["docker", "run", "--rm", "--entrypoint", "cat", args.image] + [f"/usr/share/common-licenses/{x}" for x in LICENSES],
                           capture_output=True, text=True, check=True).stdout
    code = "".join(f"\n\n// {f}\n{show(f)}" for f in TEXT_FILES)
    # both kinds in both lengths, and in the short text
    parts = []
    for i in range(0, 10):
        parts += [prose[i*len(prose)//10:(i + 1)*len(prose)//10], code[i*len(code)//10:(i + 1)*len(code)//10]]
    return "\n".join(parts), "\n".join(x[:5000] for x in parts)


def run(args, options, document):
    server = Server(args, options)
    res = {"load_s": server.load_s, "chats": {}}
    try:
        with post("/tokenize", {"content": document}) as r:
            tokens = json.load(r)["tokens"]
        with urllib.request.urlopen(URL + "/props", timeout=60) as r:
            res["n_ctx"] = json.load(r)["default_generation_settings"]["n_ctx"]
        server.chat([{"role": "user", "content": "Hello!"}], 32)
        for name in args.chats:
            n = CHATS[name]
            if n > len(tokens):
                raise RuntimeError(f"the text has only {len(tokens)} tokens")
            if n + 4096 > res["n_ctx"]:
                res["chats"][name] = None
                continue
            text = ""
            if n:
                with post("/detokenize", {"tokens": tokens[:n]}) as r:
                    text = "Here are some files.\n\n" + json.load(r)["content"] + "\n\nLeave the files aside for a moment. "
            messages = [{"role": "user", "content": text + CODE}]
            turns = [answer(args, server, messages)]
            messages += [{"role": "assistant", "content": turns[0]["text"]}, {"role": "user", "content": TEXT}]
            turns += [answer(args, server, messages)]
            res["chats"][name] = turns
        res["ram_gib"] = server.free - available()
        res["file_gib"] = mapped()
        res["gpu_gib"] = gpu_used()
        res["log"] = [x for x in server.log().splitlines() if "io-engine:" in x]
    except Exception as e:
        raise RuntimeError(f"{e!r}\n{server.log()[-3000:]}") from e
    finally:
        server.close()
    return res


def scoring(options):
    """The draft head only guesses, the model itself scores every
    token, so it is left out. The batches are those of the test."""
    res, skip = [], False
    for o in options:
        if o.startswith("--"):
            skip = o in ("--ctx-size", "--ubatch-size", "--batch-size", "--model-draft") or o.startswith("--spec-")
        if not skip:
            res.append(o)
    return res


def score(args, options, kind, batch, compare):
    """llama-perplexity: writes the scores of each next word to a
    file, or compares them with those in the file"""
    path = f"/out/{kind}.kld"
    cmd = ["-m", f"/models/{args.model}", "-f", "/out/text.txt", "--ctx-size", "4096", "--chunks", str(args.chunks),
           "-b", batch, "-ub", batch, "--kl-divergence-base", path] + (["--kl-divergence"] if compare else []) + scoring(options)
    sh("docker", "rm", "-f", NAME)
    r = subprocess.run(docker(args, ["--rm", "-v", f"{args.work}:/out", "--entrypoint", "/app/llama-perplexity"], cmd), capture_output=True, text=True)
    out = r.stdout + r.stderr
    kl = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)", out)
    same = re.search(r"Same top p:\s+([\d.]+)", out)
    if kl and same:
        return {"kl": max(0.0, float(kl[1])), "same_best": float(same[1])}
    if compare or r.returncode:
        print(out[-2000:], file=sys.stderr)
    return None


def accuracy(args, todo, result, text):
    """each setup against llama.cpp, as in prompts and as in writing"""
    os.makedirs(args.work, exist_ok=True)
    with open(f"{args.work}/text.txt", "w") as f:
        f.write(text)
    batches = {"prompts": "2048", "writing": "2"}
    reference = ["--io-engine", "genesis"]
    for kind, batch in batches.items():
        score(args, reference, kind, batch, False)
    # for scale: the same text and engine in smaller pieces
    result["scale"] = score(args, reference, "prompts", batches["writing"], True)
    done = {}
    for name, options in todo.items():
        key = tuple(scoring(options))
        if key == tuple(reference):
            result["setups"][name]["reference"] = True
            continue
        if key not in done:
            done[key] = {kind: score(args, options, kind, batch, True) for kind, batch in batches.items()}
        result["setups"][name]["accuracy"] = done[key]
    for kind in batches:
        os.remove(f"{args.work}/{kind}.kld")


def system(args):
    path = os.path.join(args.model_dir, args.model)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    gpus = [re.findall(r"^(\S+) (\d+)$", read(p), re.M) for p in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"))]
    return {
        "date": datetime.date.today().isoformat(),
        "commit": sh("git", "-C", ROOT, "describe", "--always", "--dirty"),
        "image": sh("docker", "image", "inspect", "-f", "{{.Id}}", args.image)[:19],
        "kernel": os.uname().release,
        "gpus": [dict(g)["gfx_target_version"] for g in gpus if dict(g).get("simd_count", "0") != "0"],
        "cpu": re.search(r"model name\s*: (.*)", read("/proc/cpuinfo"))[1],
        "ram_gib": round(int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))[1]) / 2**20, 1),
        "vm": {k: read(f"/proc/sys/vm/{k}") for k in ("swappiness", "compaction_proactiveness", "compact_unevictable_allowed")},
        "huge_pages": read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "model": {"file": args.model, "revision": args.revision, "bytes": os.path.getsize(path), "sha256": digest.hexdigest()},
    }


def spread(values, digits=0):
    if not values:
        return "no room"
    m, lo, hi = statistics.median(values), min(values), max(values)
    return f"{m:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def rows(head, lines):
    return ["| " + " | ".join(x) + " |" for x in [head, ["---"]*len(head)] + lines]


def table(result):
    chats, speed, rest = result["chats"], [], []
    for name, s in result["setups"].items():
        runs = s["runs"]
        if failed := len(s["failed"]):
            name += f" ({failed} of {failed + len(runs)} starts failed)"
        if not runs:
            speed.append([name] + ["-"]*(2*len(chats)))
            continue
        turns = lambda c: [t for r in runs for t in (r["chats"].get(c) or [])]
        first = lambda c, key: [r["chats"][c][0][key] for r in runs if r["chats"].get(c)]
        long = [c for c in chats if CHATS[c] and not result.get("cool")]
        row = [name] + [spread([t["write_tps"] for t in turns(c)], 1) for c in chats]
        row += [spread(first(c, "read_tps")) for c in long]
        speed.append(row + ([spread(first(long[-1], "first_s"), 1)] if long else []))
        everything = [t for c in chats for t in turns(c)]
        drafted = sum(t["drafted"] for t in everything)
        ram, file = (max(r[k] for r in runs) for k in ("ram_gib", "file_gib"))
        a = s.get("accuracy") or {}
        both = lambda key, f: " / ".join(f.format(a[k][key]) if a.get(k) else "-" for k in ("prompts", "writing"))
        rest.append([name, ("the reference" if s.get("reference") else both("kl", "{:.4f}")),
                     ("" if s.get("reference") else both("same_best", "{:.1f}%")),
                     f"{runs[0]['n_ctx']:,}", f"{max(r['gpu_gib'] for r in runs):.1f} GiB",
                     f"{ram:.0f} GiB" + (f" + {file:.0f} GiB file cache" if file > 1 else ""),
                     f"{100*sum(t['kept'] for t in everything)/drafted:.0f}%" if drafted else "-",
                     f"{max(t['longest_gap_s'] for t in everything):.2f} s", f"{max(t['stopped_ms'] for t in everything)/1000:.1f} s"])
    long = [c for c in chats if CHATS[c] and not result.get("cool")]
    head = ["Setup"] + [f"Writing, {c} chat" for c in chats] + [f"Reading, {c}" for c in long] + ([f"Seconds to the first word, {long[-1]}"] if long else [])
    lines = ["Tokens per second: median (slowest to fastest)", ""] + rows(head, speed)
    lines += ["", "Accuracy against llama.cpp (prompts / writing), and memory", ""]
    lines += rows(["Setup", "KL divergence", "Same best word", "Context", "GPU memory", "RAM", "Drafts kept", "Longest pause", "Stopped by the driver"], rest)
    if scale := result.get("scale"):
        lines += ["", f"For scale: if llama.cpp reads 2 instead of 2,048 tokens at a time, it differs from itself by {scale['kl']:.4f}, "
                      f"with {scale['same_best']:.1f}% same best words."]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir")
    p.add_argument("model")
    p.add_argument("--draft", help="the draft head, a file in MODEL_DIR")
    p.add_argument("--revision", help="where the model file is from, for the results")
    p.add_argument("--image", default="reveries:b13449")
    p.add_argument("--gpu", default="0")
    p.add_argument("--starts", type=int, default=5, help="fresh starts of each setup (default: 5)")
    p.add_argument("--chats", type=lambda s: s.split(","), default=list(CHATS), help="default: short,64k,200k")
    p.add_argument("--cool", type=float, default=0, metavar="N", help="for a GPU that gets too hot: each answer starts below N degrees, "
                   "after the text is read. The reading speeds are left out")
    p.add_argument("--n-write", type=int, default=256, help="tokens of each answer (default: 256)")
    p.add_argument("--ctx", type=int, default=210000, help="context of the tuned llama.cpp")
    p.add_argument("--tuned", default="--moe-cache-fit --ubatch-size 4096 --batch-size 4096", help="more options of the tuned llama.cpp")
    p.add_argument("--tuned-draft", default="--moe-cache-fit --spec-draft-n-max 1", help="the same with the draft head")
    p.add_argument("--add", action="append", default=[], metavar="NAME=OPTIONS", help="one more setup")
    p.add_argument("--only", action="append", default=[], help="only this setup")
    p.add_argument("--chunks", type=int, default=2, help="4096 tokens each for the accuracy, 0 = skip it")
    p.add_argument("--work", default=f"{ROOT}/bench/work", help="for the scores of llama.cpp, about 4 GB, not in RAM")
    args = p.parse_args()
    args.work = os.path.abspath(args.work)

    result = {"system": system(args), "chats": args.chats, "cool": args.cool, "setups": {}}
    print(json.dumps(result["system"], indent=1), flush=True)
    path = f"{ROOT}/bench/results/{result['system']['date']}-{result['system']['commit']}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def save():
        with open(path, "w") as f:
            json.dump(result, f, indent=1)

    document, short = texts(args)
    todo = setups(args)
    for name, options in todo.items():
        result["setups"][name] = {"options": options, "runs": [], "failed": []}
    # in turns, so that a drift hits all
    for i in range(args.starts):
        for name, options in todo.items():
            s = result["setups"][name]
            try:
                r = run(args, options, document)
            except Exception as e:
                s["failed"].append(str(e))
                print(f"start {i + 1}, {name}: FAILED: {str(e)[-500:]}", flush=True)
            else:
                s["runs"].append(r)
                speeds = {c: [round(t["write_tps"], 1) for t in turns or []] for c, turns in r["chats"].items()}
                print(f"start {i + 1}, {name}: loaded in {r['load_s']:.0f} s, writes {speeds}", flush=True)
            save()
    if args.chunks:
        accuracy(args, todo, result, short)
        save()
    print("\n" + table(result) + f"\n\nall results: {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
