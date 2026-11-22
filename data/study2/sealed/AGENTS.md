# Sealed confirmation observations

EFA.parquet and EEM.parquet are real sealed confirmation data. Until a verified Study 2 freeze,
completed primary analysis and explicit human-authorized unseal command have produced the valid
timestamped receipt, never decode them with pandas/pyarrow or inspect their values, returns,
plots, corporate actions or full calendars. Use only manifest metadata and opaque byte hashing.
Git add/commit/push may transport the opaque bytes without decoding observations.

After authorization, use aatc.study2.seal.load_confirmation, which revalidates the Git freeze,
completion, receipt and hashes before decoding. Do not bypass the gate. Synthetic test fixtures
live under the workspace test temp directory; tests must never unseal these real files.

This acquisition has inspected only vendor-frame row counts and date bounds while serializing,
then raw hashes. Stage 1 human review does not authorize unsealing or research training.
