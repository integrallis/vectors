# VPS control record (#274)

## Box 1: qualifying run (dedicated slot)

- Written before creation, 2026-12-31T06:48:43Z.
- Purpose: the frozen PROTOCOL.md run.
- Type: ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04, EUR 0.2612/h gross.
- Name: `detpar-274`; label `delete-by=2026-12-31-1200Z`.
- Firewall `detpar-274-ssh`: TCP/22 from the operator /32 only.
- Payload: `git clone` of the public repository at a6a9cfc3, plus the published ann-benchmarks
  files, downloaded on the box and checked against their SHA-256. Nothing is transferred from the
  laptop. No credentials go to the box.
- Teardown: the command that pulls the last artifact deletes the server and firewall in the same
  call, then a re-audit follows.
- No development box was used: both slots were busy until this one freed. The protocol's optional
  `dev/` runs did not happen.
