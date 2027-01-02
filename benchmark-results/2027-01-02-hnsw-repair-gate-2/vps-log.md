# VPS control record (#282 correct-baseline gate, rerun)

## Box: gate runs (dedicated slot), written before creation

- Purpose: PROTOCOL.md, Run P (3dd5b659 vs candidate) then Run M (main vs candidate), 5 forks per arm each.
- Type: ccx33, fsn1, ubuntu-24.04, EUR 0.2612/h gross. Expected about 2 h. delete-by is set to creation + 5 h.
- Firewall: TCP/22 from the operator /32 only.
- Payload: a `git clone` of the public repository, checked out at the freeze commit. GloVe-100 and Fashion-MNIST are downloaded on the box and SHA-256-checked. OpenJDK 25 comes from Ubuntu. Only shell commands are sent, and no credentials.
- Teardown: the command that pulls the artifacts deletes the server and the firewall in the same call, followed by a re-audit.

## Log
