#!/usr/bin/env python3
"""Downloads the two published ann-benchmarks files, checks their SHA-256 and writes fbin/ibin."""
import hashlib, json, struct, sys, urllib.request
from pathlib import Path
import h5py, numpy as np

SOURCES = {
    "glove-100-angular": "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4",
    "fashion-mnist-784-euclidean": "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
record = {}
for name, sha in SOURCES.items():
    src = out / f"{name}.hdf5"
    if not src.exists():
        # The site answers 403 to urllib's default User-Agent (observed 2026-12-31).
        req = urllib.request.Request(f"https://ann-benchmarks.com/{name}.hdf5", headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req) as r, src.open("wb") as w:
            while chunk := r.read(1 << 20):
                w.write(chunk)
    got = hashlib.file_digest(src.open("rb"), "sha256").hexdigest()
    if got != sha:
        raise SystemExit(f"{src}: sha256 {got} != {sha}")
    with h5py.File(src) as f:
        for part, dtype, fmt in (("train", "<f4", "fbin"), ("test", "<f4", "fbin"), ("neighbors", "<i4", "ibin")):
            data = np.asarray(f[part][:, :10] if part == "neighbors" else f[part][:], dtype=dtype)
            dst = out / f"{name}-{part}.{fmt}"
            with dst.open("wb") as w:
                w.write(struct.pack("<ii", *data.shape)); w.write(data.tobytes())
            record[dst.name] = {"shape": list(data.shape), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
    record[name] = {"source_sha256": sha, "source_url": f"https://ann-benchmarks.com/{name}.hdf5"}
print(json.dumps(record, indent=2))
