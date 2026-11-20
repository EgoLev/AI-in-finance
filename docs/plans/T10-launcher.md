# T10 launcher additions — status and process lifetime

Execution only; real T10 remains human-launched. No research/frozen-file changes.

1. Read-only ASCII PowerShell 5.1 status command: overall/per-fold counts, run/current fold,
   active process, known elapsed time, saved-measurement ETA and verified completion.
2. Keep OS-held locks authoritative, detect stale owner metadata using PID plus process birth
   time and clear it only while holding the exclusive launcher lock. Never unlink a live lock.
3. Windows supervisor places the controller in a kill-on-close Job Object before it can run;
   every descendant belongs to it. Ctrl+C closes dispatch and terminates the job; closing/killing
   the launcher also terminates all descendants. Print remaining jobs and safe-resume instructions.
4. Synthetic subprocess tests verify concurrency refusal, stale recovery, read-only status,
   interrupt/kill cleanup with no descendant processes, and retained complete output. Run fast,
   targeted execution tests and quality gates; update HUMAN ACTION and session log, commit/push.

## Acceptance and self-review

- Fast: 185 passed/23.02 s. Combined T10 guards, session/routing/process tests, full mini/golden
  and future poisoning: 36 passed/196.81 s; walkforward.py coverage 96%. The expected joblib warning
  records cancelled in-flight jobs in the explicit abort test; original pandas warnings unchanged.
- Native sleeper trees verify SIGINT/event stop, actual supervisor death, no surviving descendants,
  duplicate refusal and safe stale-owner recovery. PID reuse is never killed/trusted. Closing an
  actual GUI console was not required: killing its owner without finally is the stronger kernel
  lifetime regression; the console handler also prints/caches its stop summary.
- Windows sharing-violation regression failed before the fix; bounded retries now allow a status
  reader to overlap atomic owner replacement. A poll finishing concurrently with training keeps
  consistent counts and confirms newly published completion on its next call.
- Status was run directly in PowerShell: all results bytes/mtime unchanged. ASCII and native PS5.1
  parsers pass; format/lint/strict mypy/diff checks pass. Frozen tests/protocol/YAML/lock, timing
  evidence and golden untouched. R1-R10/TASKS self-review pass. No actual T10 run or new probe.
