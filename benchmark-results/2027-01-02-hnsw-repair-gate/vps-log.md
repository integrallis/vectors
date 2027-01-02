# VPS control record (#282 correct-baseline gate)

## Box: gate runs (dedicated slot), written before creation

- Purpose: PROTOCOL.md, Run P (3dd5b659 vs candidate) then Run M (main vs candidate), 5 forks per arm each.
- Type: ccx33, fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected about 2 h. delete-by is set to creation + 5 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: a `git clone` of the public repository, checked out at the freeze commit. GloVe-100 and Fashion-MNIST are downloaded on the box and SHA-256-checked. OpenJDK 25 comes from Ubuntu. Only shell commands are sent, and no credentials.
- Teardown: the command that pulls the artifacts deletes the server and the firewall in the same call, followed by a re-audit.

## Log
- 2027-01-02T03:56:53Z inventory: 0 servers, 0 firewalls. Dedicated slot claimed.
- 2027-01-02T03:57:02Z server vectors-282-gate created: id 184323254, ccx33, fsn1, IPv4 138.199.149.116, firewall 12563370 (TCP/22 from the operator /32), delete-by=2027-01-02-0856Z. Identity guard: delete only 184323254 and 12563370.
- 2027-01-02T03:57:41Z OpenJDK 25 installed; public clone at 2689b734 (the freeze commit); datasets and harness SHA-256 verified on the box; Run P then Run M started (5 forks per arm each).
- 2027-01-02T05:46:37Z artifacts (runP/, runM/, consoles) pulled with tar into raw/; server 184323254 deleted in the same command.
- 2027-01-02T05:46:39Z firewall 12563370 deleted. Re-audit: neither remains. Dedicated slot released.
