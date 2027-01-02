# VPS control record (#294 tree-persistence cost)

## Box 1: qualifying run (dedicated slot), written before creation

- Purpose: PROTOCOL.md, 14 cells × 5 forks per arm.
- Type: ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected under 2 h.
  The delete-by label is set to creation + 5 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: `git clone` of the public repository, then a checkout of this branch's commit. Arms are
  built on the box from that clone's history. The GloVe-100 hdf5 is downloaded on the box from
  ann-benchmarks.com, and its SHA-256 is checked. JDK: Ubuntu openjdk-25, recorded in host.txt.
  Nothing is transferred from the laptop except shell commands, and no credentials go to the box.
- Teardown: the command that pulls the artifacts deletes the server and the firewall in the same
  call, followed by a re-audit.

## Log
- 2027-01-02T01:59:46Z inventory: 0 servers, 0 firewalls, 0 volumes, 0 floating IPs, 0 primary IPs, 0 snapshots (each listing was empty; a line count of 1 was its trailing newline). Dedicated slot claimed.
- 2027-01-02T01:59:55Z server vectors-294 created: id 184309056, ccx33, fsn1, IPv4 138.199.149.116, firewall 12562614 (TCP/22 from the operator /32), delete-by=2027-01-02-0659Z. Identity guard: delete only 184309056 and 12562614.
- 2027-01-02T02:01:27Z OpenJDK 25.0.5.1 installed, public clone checked out at 106893d4 (runner), GloVe-100 downloaded and its SHA-256 (544af1d5…) verified on the box; run-arms.sh started (host.txt `started`): A=865348d2, B=106893d4, 5 forks per arm.
- 2027-01-02T02:09:15Z artifacts (out/, run.console) pulled with tar into raw/host/; server 184309056 deleted in the same command.
- 2027-01-02T02:09:16Z firewall 12562614 deleted. Re-audit: servers [ ], firewalls [ ]. Dedicated slot released.
