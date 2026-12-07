# Echo Phase 2 — Export the source-identity packet for Adam

## Do not move the audit preparation folder

`echo_phase2_audit_prep_v1` is the separate **report-label audit** preparation
and should remain intact. It does not contain the cross-system source
identifiers needed for Adam's EIMS/Epic timestamp verification. The new export
creates a separate sibling package from **read-only Mayo BigQuery queries**.
Nothing is copied out of the existing label-audit folder.

## Prerequisites

- Code merged from the fork `validation/echo-wm-mcp` into source
  `cardioailive1/cardioai_mcp_validation` branch `echo-wm-mcp`, then pulled
  into Mayo MCP (remain on the source branch).
- Authenticated Mayo MCP session with access to the Echo study and restricted
  source test data. No BigQuery writes are performed.
- An **existing, Mayo-approved shared directory** where Adam is explicitly
  authorized to access the restricted study data. The exporter does **not**
  make a directory an approved disclosure destination or grant his ACL.
- New name `echo_phase2_exam_identity_review_v1` not already present in that
  shared parent; exports are create-only and refuse overwrite.

## In a Mayo MCP terminal

```bash
git pull --ff-only
python -m pytest -q tests/test_adam_exam_identity_export.py \
  tests/test_eims_mayo_review_packet.py \
  tests/test_eims_timing_encounter_diagnostic.py
```

If the last test filename differs in your checked-out version, run the
first two tests and the corresponding existing timing diagnostic tests.

## In IPython inside Mayo MCP

Restart IPython after pulling new code to avoid stale imported modules.

```python
from pathlib import Path
from cardioai_mcp.config import load_study
from cardioai_mcp.engine import make_engine
from echo_wm_training.adam_exam_identity_export import run_adam_exam_identity_export

study = load_study()
eng = make_engine("bigquery", study)

# Set this to your ACTUAL existing, authorized MCP SHARED parent directory.
# Do not use a Git checkout or the label-audit snapshot directory.
approved_shared = Path("/YOUR/APPROVED/MCP/SHARED/DIRECTORY")
assert approved_shared.is_dir()

status = run_adam_exam_identity_export(
    eng, study, shared_root=approved_shared,
)
print(status)
```

Expected **status only**, not case data:

```text
MCP_RESTRICTED_ADAM_EXAM_REVIEW_PACKAGE_CREATED
```

Expected destination (under your actual shared parent):
`echo_phase2_exam_identity_review_v1/`

- `README.md` — Adam-specific methodology, caution and questions
- `01_review_queue.parquet` — screening cases, both FPKs and timestamps
- `02_source_test_records.parquet` — raw per-TTE identifiers and source fields
- `03_cross_source_pairs.parquet` — candidate and competing cross-source
  combinations, exact minute-rule result, accession/order/encounter evidence
- `04_same_source_sequences.parquet` — repeated same-source test pairs
- `05_day_topology.parquet` — number of source TTEs and review categories
- `provenance_manifest.json` — checksum and restricted status metadata

These are **restricted patient-level clinical records**, and Parquet files
must remain in the approved MCP area. Do not send the data files by email,
attach them to GitHub/ChatGPT, or print patient-level previews in chat. Use
the MCP browser/filesystem to inspect and verify that Adam has authorized
read access to the package. The exporter creates initially restrictive
permissions (directory 0700, files 0600); Mayo-approved ACL changes may be
needed to grant Adam access. Never use `chmod 777` as a workaround.

The export deliberately excludes reports, wall-motion auto labels, exact LV
volume measurements and clinical adjudication fields. It contains **screening
candidates**, not clinically verified matching exams. No existing cohort,
private snapshot, source database or reference is modified.

For repeat runs, do **not** delete/overwrite the review packet without a
reviewed versioning decision. Use a separately approved new version name.
