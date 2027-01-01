#!/usr/bin/env bash
# Box setup for the #224 host protocol. Run as root on a fresh Ubuntu 24.04 box.
# Usage: host-bootstrap.sh <git sha>
set -euo pipefail
sha="$1"
apt-get update -qq && apt-get install -y -qq git >/dev/null
mkdir -p /opt/reach && cd /opt/reach
curl -fsSL --retry 3 -o jdk.tar.gz 'https://github.com/adoptium/temurin25-binaries/releases/download/jdk-25.0.3%2B9/OpenJDK25U-jdk_x64_linux_hotspot_25.0.3_9.tar.gz'
echo '69264a7a211bf5029830d07bc3370f879769d62ebc5b5488e90c9343a2da0e1f  jdk.tar.gz' | sha256sum -c -
mkdir -p jdk && tar xf jdk.tar.gz -C jdk --strip-components=1 --no-same-owner
git clone -q https://github.com/integrallis/vectors.git repo
git -C repo checkout -q "$sha"
mkdir -p data
curl -fsSL --retry 3 -o data/glove-100-angular.hdf5 https://ann-benchmarks.com/glove-100-angular.hdf5
echo '544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4  data/glove-100-angular.hdf5' | sha256sum -c -
echo BOOTSTRAP-OK
