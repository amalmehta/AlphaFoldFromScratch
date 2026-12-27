"""OPTIONAL: fetch MSAs for processed chains from the public ColabFold MMseqs2 server.

This sends each sequence to api.colabfold.com (a third-party service). Sequences come from the
public PDB, but run this only if you are fine with that. Be gentle: the server is shared.

  python scripts/fetch_msa.py --ids data/split.json --out data/msas --max 200
"""
import argparse
import io
import json
import os
import ssl
import sys
import tarfile
import time
import urllib.parse
import urllib.request

import numpy as np

try:
    import certifi
    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _CTX = None

HOST = "https://api.colabfold.com"


def _req(path, data=None):
    body = urllib.parse.urlencode(data).encode() if data else None
    with urllib.request.urlopen(urllib.request.Request(HOST + path, body), timeout=120, context=_CTX) as r:
        return r.read()


def fetch_a3m_batch(seqs):
    """Submit several sequences in one job; returns one a3m string per sequence."""
    query = "".join(f">{101 + i}\n{seq}\n" for i, seq in enumerate(seqs))
    while True:
        ticket = json.loads(_req("/ticket/msa", {"q": query, "mode": "env"}))
        while ticket["status"] in ("PENDING", "RUNNING"):
            time.sleep(10)
            ticket = json.loads(_req(f"/ticket/{ticket['id']}"))
        if ticket["status"] == "COMPLETE":
            break
        if ticket["status"] in ("RATELIMIT", "UNKNOWN"):
            time.sleep(60)
            continue
        raise RuntimeError(ticket)
    tar = tarfile.open(fileobj=io.BytesIO(_req(f"/result/download/{ticket['id']}")))
    blocks = {i: [] for i in range(len(seqs))}
    for k, name in enumerate(("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m")):
        for block in tar.extractfile(name).read().decode().split("\x00"):
            block = block.strip()
            if not block.startswith(">"):
                continue
            i = int(block.split("\n", 1)[0][1:].split()[0]) - 101
            # the second database repeats the query: keep it only once
            blocks[i].append(block if k == 0 else block.split("\n", 2)[2] if block.count("\n") >= 2 else "")
    return ["\n".join(b) + "\n" for _, b in sorted(blocks.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="data/split.json")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="data/msas")
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16, help="sequences per server job")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(args.ids) as f:
        split = json.load(f)
    ids = [i for i in (split["val"] + split["train"])[:args.max]
           if not os.path.exists(os.path.join(args.out, i + ".a3m"))]
    print(f"{len(ids)} chains need MSAs", flush=True)
    for start in range(0, len(ids), args.batch):
        batch = ids[start:start + args.batch]
        seqs = []
        for i in batch:
            with np.load(os.path.join(args.processed, i + ".npz")) as d:
                seqs.append(str(d["sequence"]).replace("X", "A"))  # the server rejects X
        try:
            a3ms = fetch_a3m_batch(seqs)
        except Exception as e:  # noqa: BLE001
            print(" ".join(batch), "failed", e, file=sys.stderr, flush=True)
            continue
        for i, a3m in zip(batch, a3ms):
            with open(os.path.join(args.out, i + ".a3m.tmp"), "w") as f:
                f.write(a3m)
            os.replace(os.path.join(args.out, i + ".a3m.tmp"), os.path.join(args.out, i + ".a3m"))
            print(i, a3m.count(">"), "sequences", flush=True)


if __name__ == "__main__":
    main()
