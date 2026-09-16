# Preregistration records

Working records frozen during the held-out experiments, kept verbatim (in
Chinese, the team's working language). They use earlier terminology: 弃权
(abstain) means *defer*, `δ_safe` is `δ_acc`, 无损 (lossless) means *not
degraded*, and 崩溃 (collapse) is the earlier word for *degraded*.

| File | Content |
|---|---|
| `PREREGISTERED_HELDOUT.md` | Cosmos development set, thresholds, the first ten candidates with deviations and decisions, and the evaluation protocol |
| `PREREGISTERED_UVA.md` | UVA development set, thresholds, eight candidates, protocol |
| `PREREGISTERED_ROUND2.md` | the second Cosmos batch: candidate-generation rule, labelling rule, deviations, decisions under the original and the refit thresholds, replication rule |
| `round2_predictions.json`, `round2_anchors.json` | machine-readable round-2 deviations, thresholds, and replicate list |
| `SEEDSENS_analysis_output.txt` | output of the seed and bootstrap sensitivity analysis (reproduced by `scripts/reproduce_paper.py`) |

`python scripts/verify_evidence.py` checks the hash each record carries for its
frozen text: `PREREGISTERED_HELDOUT.md` and `PREREGISTERED_UVA.md` match their
first 68 and 33 lines. `PREREGISTERED_ROUND2.md` records that its status header
was revised while the batch was running, so its first recorded hash matches no
current prefix; its prediction table matches the later hashes. The hashes show
that the frozen text was not edited afterwards; they are self-recorded and are
not an external timestamp. `SHA256SUMS` covers the files as released.

Notes for readers comparing these records with the paper:

* The first-round and UVA records specify the degradation criterion
  (loss of at least 2 points and at least two standard errors) and call every
  other outcome not degraded. The split of non-degraded outcomes into
  *acceptable* (loss of at most 1 point) and *unresolved* first appears in the
  round-2 record, written after the first-round outcomes were known. It changes
  no threshold and no decision; it can only turn a match into an unresolved
  outcome.
* The first-round record's development-set table rounds the RTN W3 g128 loss to
  1.00 points; the exact value is 0.98.
