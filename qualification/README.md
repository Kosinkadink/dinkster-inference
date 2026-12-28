# Pinned Qwen graph reclaim diagnostic

These are unchanged copies of the reviewed packet's two harness files.
This evidence branch records their identity; it does not replace the product
checkout or authorize a CUDA launch.

Product: c1ff453c1b90a2fa19ac4b085af2804d313ab62c, dinkster-inference.
Native: e76c0caccf6280e546e728225ef60eaab9684e9a, dinkster-aimdo.
Packet SHA256: eae2f0a35e63e5e91fe5b9d9b2ccf1b9c0ab85a60d79af1e1170de2cf6a33ced.
qualify-shared-unload.py SHA256: 456b775dc6a9f536f0bcae2bb4ba00b81342cdf0989d7b941116d844a2e8548b.
shared-harness-checks.py SHA256: f39e64420bd378144f112b4dfb5d0cd004c4d556e782b3580e9f519c63df2835.

Execute only the byte-identical .amp/in/ copies in the clean product checkout.
The harness deliberately resolves the checkpoint, probe and isolated native
installation relative to that original lane. CPU controls AST-extract harness
functions and never initialize a native device backend.

Clearance is conditional on the shared owner reporting all three generic GPU
checks PASS, approving this harness and consumer, and releasing both claims.
Only then may one exclusively claimed LesserRipperPC split process run.
The process-local private gate override applies only to that diagnostic and
must restore the shipped False value. All packet limits, UUID checks, loaded
binary identity checks, submission containment and cleanup rules still apply.
Changed pins, contention, mismatch, error or a ceiling breach stop the run;
there is no retry. Strict pre-unload and shared recovery remain separate
per-GPU verdicts. Record this evidence branch's commit before launch.
