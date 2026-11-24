# Sealed K confirmation observations

D-060 supersedes the earlier three-market design: only EWJ can be opened, after committed
freeze, completed A1a/A1b and the explicit K-EWJ-after-primary command. EWU/EWC remain sealed
and unused even after that command. Opaque hashes of all files may still be checked. No Stage2
implementation/control/calibration task authorizes an agent unseal or real walk-forward launch.

EWJ, EWU and EWC may be handled once during acquisition solely for serialization, hashes,
row counts and date bounds. Thereafter never decode prices, returns, calendars, actions or plots
until the entire Study 2 design is frozen, primary analysis is complete and the explicit human
unseal command produces a verified UTC receipt after the freeze commit and primary completion.
Only aatc.study2.seal.load_confirmation may decode them, revalidating all proofs on every call.
Opaque hashing and Git transport are allowed. Tests use synthetic fixtures, never these files.
Stage 1 does not authorize an unseal, training or test-period statistics.
