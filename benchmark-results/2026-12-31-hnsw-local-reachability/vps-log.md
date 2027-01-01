# VPS control record (#224 dedicated-host append qualification)

## Box 1: qualifying run (dedicated slot)

- Written before creation: after the 15:06Z audit, before the create call (server created
  2027-01-01T15:07:01Z). Inventory audit at 15:06Z found no servers,
  firewalls, volumes, primary IPs, floating IPs or snapshots.
- Purpose: the README's host protocol (warm B/A ≤ 1.10 per cell, or overlapping ranges).
- Type: ccx33 (8 dedicated vCPU, 32 GB), fsn1, ubuntu-24.04, EUR 0.2612/h gross.
- Name: `reach-224`; label `delete-by=2027-01-01-1900Z`.
- Firewall `reach-224-ssh`: TCP/22 from the operator /32 only.
- Payload: `git clone` of the public repository at 375e4357, the merge of #279. The box generates
  the baseline builder itself with `git show 3dd5b659`, since the clone has history.
  `glove-100-angular.hdf5` is downloaded on the box from ann-benchmarks.com and checked against
  SHA-256 `544af1d5…a953c4`. Nothing is transferred from the laptop except the shell commands. No
  credentials go to the box.
- Teardown: the command that pulls the last artifact deletes the server and the firewall in the
  same call. A re-audit follows.
- Created: server 184226473, IPv4 138.199.149.116, firewall 12557370.
- Run: bootstrap OK (JDK and GloVe hashes verified on the box); forks 1–2 via `run-probe.sh`,
  15:08:09–15:10:06Z. A third fork followed, as the host protocol requires when a cell's ranges
  overlap and its medians differ by more than 5% (the 8,192-record cells).
- Teardown: artifacts pulled with `tar`, then server 184226473 and firewall 12557370 deleted in the
  same call at 15:11Z. The re-audit found no servers, firewalls, volumes, primary IPs or floating
  IPs. Lifetime was about 5 minutes, billed as one hour: EUR 0.26.
