#!/usr/bin/env python3
"""Exercise the documented Compose stack with isolated, disposable storage."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = ROOT / "deploy/object-storage/docker-compose.yml"
ACCESS = "vectors-local"
SECRET = "vectors-local-password"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def request(base, path, method="GET", body=None, expected=200):
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path, data=payload, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        data = response.read()
        require(response.status == expected,
                f"{method} {path}: expected {expected}, got {response.status}: {data[:600]!r}")
        if not data:
            return None
        content_type = response.headers.get_content_type()
        if content_type == "application/json" or content_type.endswith("+json"):
            return json.loads(data)
        return data.decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/object-storage-smoke")
    args = parser.parse_args()
    output = args.output.resolve() / uuid.uuid4().hex[:12]
    output.mkdir(parents=True)
    project = "vectors-s3-smoke-" + output.name
    env = dict(os.environ, VECTORS_S3_PORT="0", VECTORS_SERVER_PORT="0",
               VECTORS_STUDIO_PORT="0", VECTORS_SERVER_IMAGE=project + "-server",
               VECTORS_STUDIO_IMAGE=project + "-studio")
    compose = ["docker", "compose", "--env-file", os.devnull, "--project-name", project,
               "--file", str(COMPOSE_FILE)]

    def run(*command, timeout=120):
        result = subprocess.run(command, env=env, cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        require(result.returncode == 0,
                f"Command failed ({result.returncode}): {command!r}\n{result.stderr[-3000:]}")
        return result.stdout.strip()

    def operation(name, *arguments, timeout=180):
        with (output / (name + ".log")).open("w") as log:
            subprocess.run([*compose, *arguments], env=env, cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True)

    def address(service, port):
        binding = run(*compose, "port", service, str(port))
        require(binding.startswith("127.0.0.1:"), f"Unexpected exposed address: {binding}")
        return "http://" + binding

    def s3(path, destination=None):
        options = [] if destination is None else ["--output", str(destination)]
        return run("curl", "--fail", "--silent", "--show-error", "--max-time", "15",
                   "--aws-sigv4", "aws:amz:us-east-1:s3", "--user", ACCESS + ":" + SECRET,
                   *options, address("object-store", 8333) + path)

    collection = {"name": "smoke", "dimension": 4, "metric": "COSINE", "indexType": "FLAT"}
    documents = [
        {"id": "north", "vector": [1, 0, 0, 0], "text": "northbound",
         "metadata": {"route": "A"}},
        {"id": "east", "vector": [0, 1, 0, 0], "text": "eastbound",
         "metadata": {"route": "B"}},
    ]
    query = {"queryVector": [1, 0, 0, 0], "k": 2, "includeVector": True}
    passed = False
    try:
        # Exercise pinned-image retrieval even when Docker has cached the image.
        operation("pull", "pull", "object-store", timeout=180)
        operation("startup", "up", "--build", "--detach", "--wait", "--wait-timeout", "180",
                  timeout=1500)
        api = address("vectors-server", 8287)
        request(api, "/v1/health")
        request(address("vectors-studio", 8288), "/health")
        # curl checks the status separately because the body is XML, not JSON.
        denied = run("curl", "--silent", "--show-error", "--max-time", "15", "--output",
                     os.devnull, "--write-out", "%{http_code}", address("object-store", 8333) + "/")
        require(denied == "403", f"Anonymous S3 access returned {denied}")
        request(api, "/v1/collections", "POST", collection, 201)
        request(api, "/v1/collections/smoke/documents", "POST", {"documents": documents})
        request(api, "/v1/collections/smoke/commit", "POST", expected=204)
        before = request(api, "/v1/collections/smoke/search", "POST", query)["hits"]
        require([hit["id"] for hit in before] == ["north", "east"], "Incorrect ranking")
        require([hit["text"] for hit in before] == ["northbound", "eastbound"], "Missing text")
        require([hit["metadata"]["route"] for hit in before] == ["A", "B"], "Missing metadata")

        committed = base64.b64decode(run(*compose, "exec", "-T", "vectors-server",
                                        "base64", "-w0", "/data/smoke/CURRENT"))
        deadline = time.monotonic() + 60
        while True:
            listing = s3("/vectors?list-type=2")
            keys = [node.text for node in ET.fromstring(listing).iter()
                    if node.tag.rsplit("}", 1)[-1] == "Key"]
            if "smoke/CURRENT" in keys:
                s3("/vectors/smoke/CURRENT", output / "remote-CURRENT")
                if (output / "remote-CURRENT").read_bytes() == committed:
                    break
            require(time.monotonic() < deadline, "No published CURRENT in S3 within 60 seconds")
            time.sleep(1)
        (output / "published-objects.xml").write_text(listing)

        # Shut down consumers, recreate S3 using its durable volume, then remove only
        # this test project's cache. Never select a shared volume by a broad prefix.
        operation("stop-consumers", "stop", "vectors-studio", "vectors-server")
        server_id = run(*compose, "ps", "--all", "--quiet", "vectors-server")
        mounts = json.loads(run("docker", "inspect", server_id))[0]["Mounts"]
        cache = next(m["Name"] for m in mounts if m["Destination"] == "/data" and m["Type"] == "volume")
        labels = json.loads(run("docker", "volume", "inspect", cache))[0]["Labels"]
        require(labels.get("com.docker.compose.project") == project, "Cache belongs to another project")
        require(labels.get("com.docker.compose.volume") == "vectors-cache", "Not the cache volume")
        operation("remove-server", "rm", "--force", "vectors-server")
        run("docker", "volume", "rm", cache)
        operation("recreate-storage", "up", "--detach", "--force-recreate", "--wait",
                  "--wait-timeout", "180", "object-store")
        require(s3("/vectors?list-type=2") == listing, "Object listing changed on storage recreation")
        operation("restore-startup", "up", "--detach", "--wait", "--wait-timeout", "180")
        api = address("vectors-server", 8287)
        request(api, "/v1/collections/smoke", expected=404)
        request(api, "/v1/collections", "POST", collection, 201)
        after = request(api, "/v1/collections/smoke/search", "POST", query)["hits"]
        require(after == before, "Cold restore changed IDs, vectors, scores, text or metadata")
        request(address("vectors-studio", 8288), "/health")
        (output / "result.json").write_text(json.dumps(
            {"status": "passed", "project": project, "published_keys": keys,
             "before": before, "after": after}, indent=2) + "\n")
        passed = True
        print(f"PASS: authenticated S3, API/Studio, publication and cold restore; evidence: {output}")
    finally:
        # Keep failure diagnostics before cleanup, including partially started stacks.
        try:
            operation("containers", "ps", "--all")
            operation("logs", "logs", "--no-color")
        finally:
            operation("cleanup", "down", "--volumes", "--remove-orphans", "--rmi", "local")
            for image in (env["VECTORS_SERVER_IMAGE"], env["VECTORS_STUDIO_IMAGE"]):
                present = subprocess.run(["docker", "image", "inspect", image], env=env,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         timeout=30)
                if present.returncode == 0:
                    run("docker", "image", "rm", image)
        if not passed:
            print(f"FAIL: retained diagnostics in {output}")


if __name__ == "__main__":
    main()
