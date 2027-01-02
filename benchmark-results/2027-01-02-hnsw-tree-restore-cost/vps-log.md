# VPS control record (#294 sequential restore check)

## Box 1: qualifying run (dedicated slot), written before creation

- Purpose: PROTOCOL.md, 14 cells × 5 forks per arm (A = e89cecc8, B = this branch).
- Type: ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected under 1 h.
  The delete-by label is set to creation + 4 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: `git clone` of the public repository, then a checkout of this branch's freeze commit. Arms
  are built on the box from that clone's history. The GloVe-100 hdf5 is downloaded on the box from
  ann-benchmarks.com, and its SHA-256 is checked. JDK: Ubuntu openjdk-25, recorded in host.txt.
  Nothing is transferred from the laptop except shell commands, and no credentials go to the box.
- Teardown: the command that pulls the artifacts deletes the server in the same call; then the
  firewall is deleted and the inventory re-audited.

## Log
