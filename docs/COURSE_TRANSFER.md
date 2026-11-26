# Course branch transfer

Course development originally ran in a checkout reconstructed from a
GitHub ZIP. The local synthetic baseline was not related by Git history
to the upstream repository. The ZIP comment named upstream commit
`906d2748c6ac66bb5cd68fd1128a7bbc948b9faa`. On transfer, GitHub's default
branch still pointed to that commit, and `course/foundation` was vacant.

The sharing branch replays the twelve course commits after that genuine
upstream commit. The local replay verified all 655 ZIP file blobs against
upstream and verified all 73 course changes against the completed source
branch. Upstream tracked paths outside the course changes were preserved,
including an archived release receipt ignored by the ZIP import. The
course commits retain their original author records and subjects, with
new hashes because they have authentic upstream parents. Later
transfer-only commits record provenance and archive the earlier standalone
[presentation export](../course/presentation_export/README.md). Upstream history at the base has 80 commits.

The transfer used a blobless partial clone and a sparse working preview.
The committed tree still contains everything inherited from upstream.
No new market datasets, temporary training caches, virtual environments,
credential files or raw run archives were added. The local credentials
are separate from the committed tree. No repository branch was published
as part of the transfer.

The read-only course verifier passed after transfer, covering 52 archived
and 12 course historical paths and 48 economic validation paths. The
focused course suite passed 202 tests with one platform skip. The previous
archive audit records its results from the ZIP-only checkout separately.
