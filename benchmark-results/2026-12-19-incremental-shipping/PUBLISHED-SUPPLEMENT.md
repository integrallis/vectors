# Follow-up to the failed strict SIMD score-bit gate

The original published run at 82c610a5 failed at GloVe initial query 17. Retain it unchanged in
published-initial/. Every reconstructed generation file is byte-identical; the ordered IDs match,
but one returned score differs by one ULP. A separate diagnostic with no collection or transport
repeated the same native-memory vector pair 50,000 times and observed both score values:
1061243288 (13,752 calls), 1061243289 (36,248 calls). The unchanged query norm was stable.
The exact JIT cause is not established. This is not evidence of data changing in transport.

Register two additional arms before executing either, keeping the original failure visible:

1. Default SIMD: require every generation file to match byte-for-byte, every document field/vector
   to match and every ordered top-10 ID list to match. Record exact score bits for every arm/query,
   and report every difference separately, without numerical tolerance or claiming score-bit parity.
2. Force the existing scalar provider for producer and both followers. Retain the original strict
   file/document/ranked-ID/score-bit checks. This is a controlled scoring arm, not a production
   default change or a replacement for the failed original SIMD experiment.

Same pinned fixtures, subsets, mutations and queries as PUBLISHED-PROTOCOL.md. A complete result
requires both fixtures and all states; preserve incomplete runs and all raw rankings. Do not infer
full-dataset retrieval quality, default score determinism, latency or new byte savings from these
arms. The purpose is to separate transport reconstruction from the independently observed scoring
variation. Both arms have the same 15-minute execution ceiling and 2 GiB heap cap.
