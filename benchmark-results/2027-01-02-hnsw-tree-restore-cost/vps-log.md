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
- 2027-01-02T12:50:31Z inventory: 0 servers, 0 firewalls, 0 volumes, 0 floating IPs, 0 primary IPs, 0 snapshots. Dedicated slot claimed.
- 2027-01-02T12:50:41Z server vectors-294r created: id 184388533, ccx33, fsn1, IPv4 138.199.149.116, firewall 12566874 (TCP/22 from the operator /32), delete-by=2027-01-02-1650Z. Identity guard: delete only 184388533 and 12566874.
- 2027-01-02T12:51:44Z OpenJDK 25 installed, public clone checked out at 3e2bfa1f (runner), GloVe-100 downloaded and SHA-256 (544af1d5…) verified on the box; run-arms.sh started: A=e89cecc8, B=3e2bfa1f, 5 forks per arm.
- 2027-01-02T12:59:34Z artifacts (out/, run.console) pulled with tar into raw/host/; server 184388533 deleted in the same command.
- 2027-01-02T13:00:40Z the firewall delete did not succeed in 6 tries (its error output was suppressed, so the cause is not recorded), and the re-audit showed firewall 12566874 still present with 0 servers. The slot lock had already been removed at this point, before the firewall was gone.
- 2027-01-02T13:00:57Z firewall 12566874 deleted. Re-audit: servers [ ], firewalls [ ]. Dedicated slot released.
