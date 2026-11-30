#!/usr/bin/env python3
"""Runs the pinned FAISS e-means reference on the EMeans parity fixtures.

Writes one Java properties file per fixture into vectors-core's test resources. Each file holds
the recipe FAISS resolved for that (n, k, d, nepochs) shape, the final MSE of the closing
centroids for several seeds, and the provenance of every component that produced them.
EMeansFaissParityTest reads these files; it never runs Python.

The e-means code is the pinned revision recorded in vectors-core's META-INF/NOTICE, fetched
from GitHub by commit SHA and checked against the SHA-256 digests below before it is imported.
FAISS itself (``faiss.knn``, the exact nearest-centroid assignment e_means.py calls) comes from
the faiss-cpu wheel in requirements.txt. That wheel (1.16.0, published 2026-11-10) ships its
own contrib/e_means; its base.py and __init__.py are byte-identical to the pinned revision,
and its e_means.py differs only by lacking ``_add_rows_at`` (the pinned revision's SciPy
sparse-product row sums, whose docstring states it equals np.add.at and which falls back to
np.add.at without SciPy). The wheel's copy is not used; the pinned files are.

The fixture data is not stored. Both this tool and the Java test generate it from the same
integer-only SplitMix64 stream and double arithmetic with no transcendental functions, so
the float32 matrix is bit-identical in both languages. The SHA-256 of its little-endian bytes
is written to the resource and checked by the Java test before it trains anything.

Usage (from the repository root):

    uv venv build/emeans-oracle-venv --python 3.12
    uv pip install --python build/emeans-oracle-venv/bin/python -r tools/emeans-parity/requirements.txt
    build/emeans-oracle-venv/bin/python tools/emeans-parity/emeans_oracle.py
"""

from __future__ import annotations

import hashlib
import importlib
import platform
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

FAISS_REVISION = "2b648f0605f2ef3d14c4705350f8a0b214463878"
PINNED_FILES = {
    "__init__.py": "ad196786de8eb8ab7a229908b86ad8548a72459ade95e9e9c3275943dd50bb78",
    "base.py": "bcffd7829ebfc25e1354308770b49e6f99d8566ba5e474a41a22e9ec414b17cd",
    "e_means.py": "b1710504fdbef21efdd33d8489a56f8e7fc6056182afbed3f355985302c2e77c",
}
RAW_URL = "https://raw.githubusercontent.com/facebookresearch/faiss/{rev}/contrib/e_means/{name}"

# (name, n, k, d, nepochs). Chosen to exercise both batch laws, the fractional-epoch path and
# the alpha0 clamp:
#   mixture-20k-256-64   d > 16  -> throughput law, the shape the issue proposes
#   mixture-20k-100-8    d <= 16 -> quality law
#   mixture-20k-16-32    d > 16, 5.5 epochs -> fractional epoch rows, and a step law above 1
#                        that clamps alpha0 to 1 (the replace-usage branch of the EMA update)
FIXTURES = [
    ("mixture-20k-256-64", 20_000, 256, 64, 5.0),
    ("mixture-20k-100-8", 20_000, 100, 8, 5.0),
    ("mixture-20k-16-32", 20_000, 16, 32, 5.5),
]
SEEDS = [1, 2, 3, 4, 5]

# Fixture generator constants; EMeansFaissParityTest repeats them.
DATA_SEED = 0x5EED_E3EA_0000_0191
MIXTURE_COMPONENTS = 64
SIGMA = 0.15
MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def splitmix64(indices: np.ndarray) -> np.ndarray:
    """SplitMix64 output for stream positions ``indices`` (state = seed + (i + 1) * golden)."""
    with np.errstate(over="ignore"):
        z = np.uint64(DATA_SEED) + (indices.astype(np.uint64) + np.uint64(1)) * np.uint64(GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def uniform(indices: np.ndarray) -> np.ndarray:
    """Doubles in [0, 1) from the top 53 bits; exact in both languages."""
    return (splitmix64(indices) >> np.uint64(11)).astype(np.float64) * (2.0**-53)


def fixture(n: int, d: int) -> np.ndarray:
    """Gaussian-like mixture: 64 centres in [-1, 1)^d, Irwin-Hall(4) noise with scale SIGMA."""
    c = MIXTURE_COMPONENTS
    centres = 2.0 * uniform(np.arange(c * d)).reshape(c, d) - 1.0
    stride = 1 + 4 * d
    base = c * d + np.arange(n, dtype=np.int64) * stride
    component = (splitmix64(base) % np.uint64(c)).astype(np.int64)
    noise_idx = base[:, None] + 1 + np.arange(4 * d)[None, :]
    u = uniform(noise_idx).reshape(n, d, 4)
    # Left-to-right sum, as the Java loop evaluates it.
    noise = (((u[:, :, 0] + u[:, :, 1]) + u[:, :, 2]) + u[:, :, 3]) - 2.0
    return (centres[component] + SIGMA * noise).astype(np.float32)


def load_pinned_emeans(cache: Path):
    package = cache / "faiss_emeans_pinned"
    package.mkdir(parents=True, exist_ok=True)
    for name, digest in PINNED_FILES.items():
        target = package / name
        if not target.exists():
            with urllib.request.urlopen(RAW_URL.format(rev=FAISS_REVISION, name=name)) as resp:
                target.write_bytes(resp.read())
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{name}: sha256 {actual} != pinned {digest}")
    sys.path.insert(0, str(cache))
    return importlib.import_module("faiss_emeans_pinned").NumpyEmeans


def scipy_version() -> str:
    try:
        import scipy  # noqa: F401

        return scipy.__version__
    except ImportError:
        return "absent (e_means._add_rows_at falls back to np.add.at)"


def main() -> int:
    import faiss

    repo = Path(__file__).resolve().parents[2]
    out_dir = repo / "vectors-core/src/test/resources/com/integrallis/vectors/core/cluster"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        NumpyEmeans = load_pinned_emeans(Path(tmp))
        for name, n, k, d, nepochs in FIXTURES:
            x = fixture(n, d)
            lines = [
                f"# Generated by tools/emeans-parity/emeans_oracle.py; do not edit by hand.",
                f"fixture.name={name}",
                f"fixture.n={n}",
                f"fixture.k={k}",
                f"fixture.d={d}",
                f"fixture.nepochs={nepochs!r}",
                f"fixture.dataSeed={DATA_SEED}",
                f"fixture.components={MIXTURE_COMPONENTS}",
                f"fixture.sigma={SIGMA!r}",
                f"fixture.sha256={hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()}",
                f"provenance.faissRevision={FAISS_REVISION}",
                *(f"provenance.sha256.{f}={h}" for f, h in PINNED_FILES.items()),
                f"provenance.faissCpu={faiss.__version__}",
                f"provenance.numpy={np.__version__}",
                f"provenance.scipy={scipy_version()}",
                f"provenance.python={platform.python_version()}",
                f"provenance.platform={platform.platform()}",
                f"seeds={','.join(str(s) for s in SEEDS)}",
            ]
            recipe = None
            mses = []
            for seed in SEEDS:
                model = NumpyEmeans(d, k, nepochs=nepochs, seed=seed)
                model.train(x)
                distances, _ = model.assign(x)
                mse = float(np.mean(distances.astype(np.float64)))
                mses.append(mse)
                if recipe is None:
                    recipe = model.recipe
                elif any(model.recipe[key] != recipe[key] for key in recipe if key != "seed"):
                    raise SystemExit(f"{name}: recipe changed with the seed")
                lines.append(f"mse.seed.{seed}={mse!r}")
            lines += [
                f"recipe.name={recipe['name']}",
                f"recipe.batchLaw={recipe['batch_law']}",
                f"recipe.batchSize={recipe['batch_size']}",
                f"recipe.alpha0={recipe['alpha0']!r}",
                f"recipe.stepsPerPass={recipe['steps_per_pass']}",
                f"recipe.totalSteps={recipe['total_steps']}",
                f"recipe.epochRows={','.join(str(r) for r in recipe['epoch_rows'])}",
                f"recipe.epochSteps={','.join(str(s) for s in recipe['epoch_steps'])}",
                f"recipe.alphaMinFactor={recipe['alpha_min_factor']!r}",
                f"recipe.checkUnusedEvery={recipe['check_unused_every']}",
                f"recipe.unusedThreshold={recipe['unused_threshold']!r}",
                f"recipe.splitEpsilon={recipe['split_epsilon']!r}",
                f"recipe.initUsage={recipe['init_usage']!r}",
                f"mse.mean={float(np.mean(mses))!r}",
                f"mse.min={min(mses)!r}",
                f"mse.max={max(mses)!r}",
            ]
            path = out_dir / f"emeans-faiss-{name}.properties"
            path.write_text("\n".join(lines) + "\n")
            print(f"{path.relative_to(repo)}: batch={recipe['batch_size']} "
                  f"alpha0={recipe['alpha0']:.6g} mse={np.mean(mses):.6g} "
                  f"[{min(mses):.6g}, {max(mses):.6g}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
