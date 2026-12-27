#!/usr/bin/env python3
"""Speed of Nano before and after the change, with the benchmark of reveries.

  card/speed.py MODEL_DIR MODEL.gguf [--draft HEAD.gguf] [--rounds 3] IMAGE [IMAGE ...]

Run it in the folder of reveries, with nothing else on the GPU. The images take turns, one fresh start each, and every
second round runs backwards, so that a slow drift hits all of them. bench.py names its result after the day and the commit,
so a second run would overwrite the first: this script moves each result to bench/delta-net/.
"""
import argparse, json, os, re, statistics, subprocess, sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("model_dir")
p.add_argument("model")
p.add_argument("images", nargs="+")
p.add_argument("--draft")
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--chats", default="short,64k")
a = p.parse_args()

out = "bench/delta-net"
os.makedirs(out, exist_ok=True)
values = {}
for r in range(a.rounds):
    for image in a.images if r % 2 == 0 else a.images[::-1]:
        cmd = [sys.executable, "bench/bench.py", a.model_dir, a.model, "--image", image, "--starts", "1", "--chunks", "0", "--chats", a.chats, "--only", "reveries.*"]
        done = subprocess.run(cmd + (["--draft", a.draft] if a.draft else []), capture_output=True, text=True)
        found = re.search(r"all results: (\S+)", done.stdout)
        if done.returncode or not found:
            sys.exit(f"round {r + 1}, {image}: bench.py failed\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}")
        path = f"{out}/{image.replace(':', '-').replace('/', '-')}-{r + 1}.json"
        os.replace(found[1], path)
        with open(path) as f:
            result = json.load(f)
        for setup, s in result["setups"].items():
            if s["failed"]:
                sys.exit(f"round {r + 1}, {image}, {setup}: {s['failed'][0][-1500:]}")
            for chat, turns in s["runs"][0]["chats"].items():
                if not turns:
                    continue
                add = lambda what, x: values.setdefault((setup, what), {}).setdefault(image, []).append(x)
                add(f"writing, {chat} chat", statistics.mean(t["write_tps"] for t in turns))
                if chat != "short":
                    add(f"reading, {chat}", turns[0]["read_tps"])
        print(f"round {r + 1}: {image} done", flush=True)

first = a.images[0]
print("\nTokens per second: median (slowest to fastest), and the change from " + first + "\n")
print("| setup | what | " + " | ".join(a.images) + " |")
print("|---|---|" + "---|"*len(a.images))
for (setup, what), by_image in values.items():
    base = statistics.median(by_image[first])
    cells = []
    for image in a.images:
        v = by_image[image]
        m = statistics.median(v)
        cells.append(f"{m:.1f} ({min(v):.1f} to {max(v):.1f})" + ("" if image == first else f", {100*(m/base - 1):+.1f}%"))
    print(f"| {setup} | {what} | " + " | ".join(cells) + " |")
