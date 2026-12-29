# Local object-storage stack

From the repository root:

```bash
docker compose -f deploy/object-storage/docker-compose.yml up --build --wait
```

Open Studio at http://localhost:8288. The vector API is at http://localhost:8287;
the S3 endpoint is at http://localhost:9000. All published ports bind to loopback.
This development stack uses the fixed credentials `vectors-local` /
`vectors-local-password` and the `vectors` bucket. It is not a production
deployment configuration.

SeaweedFS is pinned by version and image digest. Its `mini` command creates the
bucket, so no separate bucket-creation image is needed. Startup waits for the
bucket and authenticated S3 endpoint before starting the vector server.

The `seaweed-data` volume holds both object payloads and filer metadata under
`/data`; `vectors-cache` holds the server's local cache. `docker compose down`
preserves these volumes. Adding `--volumes` deletes the local data. SeaweedFS does
not read old MinIO volumes: retain those separately and copy objects using an S3
client if migrating an existing stack. Merely changing this Compose file does not
migrate stored objects.

The server discovers collections from its local cache on startup. With an empty
cache, recreate a known collection using its original name and configuration to
hydrate its published generation from S3. This stack does not promise automatic
discovery of unknown collections from the bucket.

Optional port overrides are `VECTORS_S3_PORT`, `VECTORS_SERVER_PORT`, and
`VECTORS_STUDIO_PORT`. They default to 9000, 8287 and 8288. Removing fixed container
names also allows isolated Compose projects.

## Smoke test

```bash
python3 deploy/object-storage/smoke.py
```

Docker Compose, Python 3 and curl with AWS SigV4 support are required. The test
builds and starts this exact stack in a unique project with ephemeral host ports.
It checks Studio/API readiness, rejects anonymous S3 access, creates and queries
documents, waits for the published S3 generation, recreates the storage container,
and hydrates into an empty server cache before repeating the document/query checks.
It deletes only its own project resources, retaining logs in
`build/object-storage-smoke/`. CI runs the same command and retains those logs.
