#!/usr/bin/env bash
# Box setup for the #274 protocol. Run as root on a fresh Ubuntu 24.04 Hetzner box.
# Usage: bootstrap.sh <git sha>
set -euo pipefail
sha="$1"
apt-get update -qq && apt-get install -y -qq git python3-venv >/dev/null
mkdir -p /opt/detpar && cd /opt/detpar
curl -fsSL --retry 3 -o jdk.tar.gz 'https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.3%2B9/OpenJDK25U-jdk_x64_linux_hotspot_25.0.3_9.tar.gz'
echo '69264a7a211bf5029830d07bc3370f879769d62ebc5b5488e90c9343a2da0e1f  jdk.tar.gz' | sha256sum -c -
mkdir -p jdk && tar xf jdk.tar.gz -C jdk --strip-components=1 --no-same-owner
git clone -q https://github.com/integrallis/vectors.git repo
git -C repo checkout -q "$sha"
python3 -m venv venv && venv/bin/pip -q install h5py numpy
venv/bin/python repo/benchmark-results/2026-12-31-deterministic-parallel-hnsw/prepare_data.py /opt/detpar/data > /opt/detpar/data-provenance.json
echo BOOTSTRAP-OK
