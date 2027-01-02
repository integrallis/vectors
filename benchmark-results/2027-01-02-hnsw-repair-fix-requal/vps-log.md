# VPS control record (#282 repair-fix re-qualification)

## Box: re-qualification (dedicated slot), written before creation

- Purpose: PROTOCOL.md, Run 1 (3dd5b659 vs candidate) then Run 2 (0baad974 vs candidate), 5 forks per arm each.
- Type: ccx33, fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected about 2 h. delete-by is set to creation + 5 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: a `git clone` of the public repository, checked out at the freeze commit. GloVe-100 and Fashion-MNIST are downloaded on the box and SHA-256-checked. OpenJDK 25 comes from Ubuntu. Only shell commands are sent, and no credentials.
- Teardown: the command that pulls the artifacts deletes the server and the firewall in the same call, followed by a re-audit.

## Log
- 2027-01-01T23:21:05Z inventory: 0 servers, 0 firewalls. Dedicated slot claimed.
- 2027-01-01T23:21:29Z server vectors-282-requal created: id 184289529, ccx33, fsn1, IPv4 138.199.149.116, firewall 12561422 (TCP/22 from the operator /32), delete-by=2027-01-02-0421Z. Identity guard: delete only 184289529 and 12561422.
- 2027-01-01T23:22:23Z OpenJDK 25 installed; public clone at 16dd240d (the freeze commit); datasets and harness SHA-256 verified on the box; Run 1 then Run 2 started (5 forks per arm each).
- 2027-01-02T01:25:41Z artifacts (run1/, run2/, consoles) pulled with tar into raw/; server 184289529 deleted in the same command.
- 2027-01-02T01:25:43Z firewall 12561422 deleted. Re-audit: neither remains. Dedicated slot released.

## Box 2: attribution fork (dedicated slot), written before creation

- Purpose: the PROTOCOL.md attribution step for the five cells of Run 1 that are still material. One fork per arm (A = 3dd5b659, then B = 16dd240d) of the same frozen harness, with JFR (`settings=profile`) over all 16 cells.
- Type: ccx33, fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected under 30 min. delete-by is set to creation + 3 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: a public clone at 16dd240d, with the datasets downloaded on the box and SHA-256-checked. Only shell commands are sent, and no credentials.
- Teardown: the command that pulls the JFR files and out/ deletes the server and the firewall in the same call, followed by a re-audit.

## Log (box 2)
- 2027-01-02T01:28:55Z inventory: 0 servers, 0 firewalls (the listing prints only its header). Dedicated slot claimed.
- 2027-01-02T01:29:26Z server vectors-282-attr2 created: id 184305386, ccx33, fsn1, IPv4 138.199.149.116, firewall 12562391 (TCP/22 from the operator /32), delete-by=2027-01-02-0429Z. Identity guard: delete only 184305386 and 12562391.
- 2027-01-02T01:30:17Z datasets and harness SHA-256 verified on the box; run-arms.sh started with 1 fork per arm and JFR.
- 2027-01-02T01:44:51Z artifacts (out/, jfr/, run.console) pulled with tar into attribution/raw/; server 184305386 deleted in the same command.
- 2027-01-02T01:44:54Z firewall 12562391 deleted. Re-audit: neither remains. Dedicated slot released.
