# Shared-workstation diagnostic host

Observed 2026-12-27 before/during attempt-v2:

- `hw.model`: MacBookPro16,1
- `hw.memsize`: 34,359,738,368 bytes (32 GiB)
- `machdep.cpu.brand_string`: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
- Java: Temurin 25.0.3; exact version, executable hash and platform are in run.json.
- No other Java process appeared in `jps -l` at preflight.
- Initial load averages: 2.206, 2.376, 3.705. This was not an isolated host.
- Each fork: -Xms512m -Xmx2g -XX:ActiveProcessorCount=6; explicit scalar or SIMD.

These are heap-backed, warm-page-cache observations. They do not reproduce the
issue's i9-14900HX machine and do not qualify a dedicated-host speed claim.
The original sandbox denied `sysctl`; the same read succeeded with the approved
system-information command. No hardware or capacity was provisioned.
