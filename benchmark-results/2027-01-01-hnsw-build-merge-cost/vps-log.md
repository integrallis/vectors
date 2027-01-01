# VPS control record (#282 build/merge cost)

## Box 1: qualifying run (dedicated slot), written before creation

- Purpose: PROTOCOL.md, 16 cells × 5 forks per arm.
- Type: ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected 2–3 h.
  The delete-by label is set to creation + 6 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: `git clone` of the public repository at this branch's commit. Arms are built on the box
  from that clone's history. GloVe-100 and Fashion-MNIST hdf5 files are downloaded on the box from
  ann-benchmarks.com and their SHA-256 is checked. JDK: Ubuntu openjdk-25, recorded in host.txt.
  Nothing is transferred from the laptop except shell commands, and no credentials go to the box.
- Teardown: the command that pulls the artifacts deletes the server and the firewall in the same
  call, followed by a re-audit.

## Log
