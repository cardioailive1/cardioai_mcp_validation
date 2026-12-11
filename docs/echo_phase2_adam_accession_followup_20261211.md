# Echo Phase 2 — Adam accession follow-up (2026-12-11)

**Status:** engineering evidence and suggested questions, not approval of a modified matching rule.

## Adam's comments

- Suggested testing `FACT_ECHO_TEST.ACCESSION_NUMBER` for EIMS ↔ Epic.
  He did **not** confirm its namespace, uniqueness, or physical-exam meaning.
- Said key data, including report, appear to flow EIMS → Epic; asked
  why EIMS is needed. We originally explored EIMS because structured
  LVEDV/LVESV candidates improve provisional extraction; it remains
  unverified whether Epic retains the same exam-specific values,
  method information and units.
- Said for modern (2019-present) Echo, source report text is primarily
  `FACT_ECHO_TEST.ECHO_NOTE`; older Cerner may use
  `FACT_CLINICAL_DOCUMENTS`. Neither statement certifies final-signature
  status of any individual note.
- On Epic clinical documents: `CLINICAL_DOCUMENT_REVISION_DTM` is
  described as an author update time; moving encounters or author edits
  may change it, but upgrades/reloads should not. The last revision ID
  is hardcoded 99999. Actual revision ID may be transformed/hashed and
  lacks confirmed cross-table linkage; status text may indicate an addendum.
  These answers do not establish Cerner revision semantics.

## Source packet findings (Mayo-only)

Existing restricted `03_cross_source_pairs.parquet` screened Epic–EIMS
pairs, normalized accession strings and checked same-day competing flags.

- Matching accessions exist with no competing source candidate and with
  minute-truncated timestamp agreement.
- Within the examined **packet**, no accession reuse across EIMS
  source FPKs, Epic source FPKs, or multiple people was observed, and
  no timestamp disagreement was observed among the normalized,
  noncompeting, accession-equal candidates.
- Earlier coarse threshold screens returned <11 for noncompeting
  differing-accession pairs; that does **not** mean zero.
- Packet-only evidence is **not** a full-source uniqueness guarantee,
  a source-owner confirmation, a physical-examination crosswalk,
  an LVEF agreement check, or a clinically accepted match.

No report text, patient IDs, source FPKs, aggregate counts, or rows from
the private packet should leave authorized Mayo MCP review.

## Decision still needed

Request Adam to document:

1. Is `ACCESSION_NUMBER` stable across EIMS→Epic ETL, scoped uniquely
   per physical TTE, and reliably non-null for conventional, limited,
   repeat, and amended examinations? Which source/system owns it?
2. Does Epic's `ECHO_PERFORMED_DTM` come from truncating the EIMS
   performed time to the minute? If not, what is its provenance?
3. Which structured EIMS LVEDV/LVESV values, method descriptors and
   units flow to Epic? Is a verified exam-specific source crosswalk
   available for results that exist only in EIMS?
4. Which 2019-present Echo report metadata proves the *final signed*
   version, and how are report amendments represented in `ECHO_NOTE`?
5. What verified linkage maps `ECHO_TEST_FPK` or accession to delivered
   DICOM `StudyInstanceUID`, and who approves the match?

Do not change signed `exam_match.py`, invoke it with
`timestamp_rule_confirmed=True`, construct `index_study` from unverified
report metadata, or launch the 50-pair clinical review until the source
answers and signed governance prerequisites are established.

Sampson's Section 5 LVEF tolerance, competing-exam exclusion, complete
TTE preference, independent clinical review and model-scoring gates
remain unchanged. Any accession-based policy replacing a signed
requirement needs a new clinical sign-off.

The distinct 5,000-patient `echo_wm_report_pool_20261211_v1` was
reported created in Mayo and passed seven source/provenance integrity
checks; all five **parser-only** audit quota screens passed. That is an
exploratory source report pool, not an exam-verified or clinically
adjudicated reference set. Original and provisional validation cohorts
remain separate.
