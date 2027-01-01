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
- 2027-01-01T20:26:00Z inventory: 0 servers, 0 firewalls, 0 volumes, 0 floating IPs, 0 snapshots. Dedicated slot claimed.
- 2027-01-01T20:26:13Z server vectors-282 created: id 184266887, ccx33, fsn1, IPv4 138.199.149.116, firewall 12560045 (TCP/22 from the operator /32), delete-by=2027-01-02-0226Z. Identity guard: delete only 184266887 and 12560045.
- 2027-01-01T20:27:06Z OpenJDK 25 installed, public clone at 28f4d8f9 (runner), both datasets downloaded and SHA-256-verified on the box; run-arms.sh started: A=3dd5b659, B=0baad974, 5 forks per arm.
- 2027-01-01T21:19:49Z artifacts (out/, run.console) pulled with tar into raw/host/; server 184266887 deleted in the same command.
- 2027-01-01T21:19:53Z firewall 12560045 deleted. Re-audit: neither remains. Dedicated slot released.
