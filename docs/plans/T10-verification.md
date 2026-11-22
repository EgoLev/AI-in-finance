# T10 independent completion audit

1. Read the frozen design and launcher publication/resume implementation; do not train or
   alter any immutable run artifact.
2. Independently enumerate every fold/model/seed, verify SHA256 inventories and snapshot/source
   provenance, raw 2013 bytes against scratch, seed ensembles, targets, chronology and continuous
   simulator replay. Check that run bytes and modification times remain unchanged.
3. Reconstruct session boundaries from immutable starts/recoveries/ends and progress records;
   distinguish observed times from unknown crash times and avoid inventing a cause.
4. Save a separate committed T10 manifest summary, update HANDOVER, run quality/frozen checks,
   commit and tag m5, push; continue T11 only after this gate passes.
