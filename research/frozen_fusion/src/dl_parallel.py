"""
Parallel, resumable HTTP range download of one large Hugging Face file (used when single-stream speed collapses).
Usage: python src/dl_parallel.py REPO FILE OUT_PATH SHA256 [--seed PARTIAL] [--workers 8]
Chunks of 64 MB are written in place into OUT_PATH.part; finished chunks are listed in OUT_PATH.done.json, so the run
can be restarted. --seed moves an existing sequential partial file in as the starting bytes. SHA-256 checked at the end.
"""
import argparse
import hashlib
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CH = 64 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("file"); ap.add_argument("out"); ap.add_argument("sha256")
    ap.add_argument("--seed"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tok = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    url = f"https://huggingface.co/{a.repo}/resolve/main/{a.file}"
    H = {"Authorization": f"Bearer {tok}"}
    req = urllib.request.Request(url, headers={**H, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers["Content-Range"].split("/")[-1])
    part, donef = a.out + ".part", a.out + ".done.json"
    done = set(json.load(open(donef))) if os.path.exists(donef) else set()
    if a.seed and os.path.exists(a.seed) and not os.path.exists(part):
        n = os.path.getsize(a.seed)
        os.replace(a.seed, part)
        done |= {i for i in range(n // CH)}  # only whole chunks count
    if not os.path.exists(part):
        open(part, "wb").close()
    with open(part, "r+b") as fh:
        fh.truncate(total)
    nch = (total + CH - 1) // CH
    todo = [i for i in range(nch) if i not in done]
    print(f"total {total/1e9:.2f} GB, {nch} chunks, {len(todo)} to fetch", flush=True)
    lock, t0, got = threading.Lock(), time.time(), [0]

    def fetch(i):
        s, e = i * CH, min(total, (i + 1) * CH) - 1
        pos = s
        for attempt in range(50):
            try:
                rq = urllib.request.Request(url, headers={**H, "Range": f"bytes={pos}-{e}"})
                with urllib.request.urlopen(rq, timeout=60) as r, open(part, "r+b") as fh:
                    fh.seek(pos)
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        fh.write(b); pos += len(b)
                        with lock:
                            got[0] += len(b)
                if pos > e:
                    break
            except Exception as ex:  # timeouts / resets: resume this chunk from pos
                time.sleep(min(30, 2 * (attempt + 1)))
        else:
            raise RuntimeError(f"chunk {i} failed")
        with lock:
            done.add(i)
            json.dump(sorted(done), open(donef, "w"))
            if len(done) % 10 == 0:
                print(f"{len(done)}/{nch} chunks, {got[0]/max(1,time.time()-t0)/1e6:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(fetch, todo))
    h = hashlib.sha256()
    with open(part, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    ok = h.hexdigest() == a.sha256
    print("sha256", "OK" if ok else f"MISMATCH {h.hexdigest()}", flush=True)
    if ok:
        os.replace(part, a.out); os.remove(donef); print("DL_DONE", flush=True)


if __name__ == "__main__":
    main()
