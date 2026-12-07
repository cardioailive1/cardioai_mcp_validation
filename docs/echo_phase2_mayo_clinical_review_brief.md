# Echo Phase 2 — Mayo clinical examination identity decision brief

**Prepared:** December 2, 2026; updated December 4, 2026  
**Study:** CA-AGENTS-VAL-PHASE2  
**Status:** **Engineering comparison candidate built with Sampson's authorization; clinical decisions pending**  
**Disclosure:** This document intentionally contains no patient identifiers, unsuppressed small-cell statistics, or unapproved examination-level evidence. Add quantitative exhibits only after Mayo's cumulative disclosure review.

## 1. Decision sought

Confirm whether a narrowly defined subset of conventional transthoracic echocardiograms (TTEs) recorded in EIMS and Epic can be treated as **two source representations of the same physical examination**. If not, establish how to distinguish true repeated acquisitions, separate examinations, and unresolved records. Define the evidence, clinician adjudication, method hierarchy, and source policy needed **before** incorporating EIMS LVEDV/LVESV results into a *clinically approved* Echo reference cohort.

**Authorization scope:** Sampson authorized creation of a separately named, provisional EIMS–Epic cohort **for engineering comparison only** (December 4, 2026 email). This is not clinical examination-identity sign-off, a validation reference, a scoring input, or permission to lock the cohort. The original saved cohort, completeness thresholds and clinical selection gates remain unchanged.

## 2. Background and observed evidence

The original conservative EIMS overlay excludes source-conflicted patient-days. A read-only investigation found that many EIMS and Epic tests recorded for the same saved patient/index-day share a very close performed timestamp, even when accession, order/procedure, and encounter identifiers are unequal.

An additional hypothesis test found a highly consistent recorded-time relationship:

**Epic recorded performed datetime = EIMS recorded performed datetime truncated down to the minute.**

This strongly motivates cross-system examination-identity review, but **cannot by itself prove physical exam identity**. It is not yet established whether the timestamps represent acquisition time, a shared administrative event, or an ingestion transformation.

The provisional crosswalk applies restrictive conditions to generate *adjudication candidates*, not approved matches. Its create-only engineering cohort, `echo_analytic_phase2_eims_epic_provisional_v1`, has been persisted separately in BigQuery's `temp_tables` dataset and independently verified against the unchanged original. The engineering candidate improves LVESV completeness but remains below the existing target. LVEDV completeness is disclosure-suppressed and must not be assumed to have failed or passed.

**Quantitative evidence:** Candidate counts, exact completeness, incremental LV volumes, rare exception counts, and any combination of these tables are **held for separate Mayo disclosure clearance**. The current program reports use a local small-cell/complementary screen, not an authorization to distribute data.

## 3. Technical selection currently proposed for clinical review

The unapproved rule considers a pair only when **all** conditions hold:

1. Same patient and saved index date, with one conventional EIMS TTE and exactly one conventional **Epic** TTE (ROW_SOURCE_ID 47918). EIMS ROW_SOURCE_ID 12315.
2. Unique EIMS and Epic ECHO_TEST_FPKs, with the EIMS FPK tied to staged EIMS measurements and their source provenance.
3. No additional same-day conventional TTE source records competing for that patient/day.
4. Both recorded test descriptions pass the conventional-TTE lexical filter; limited/focused cannot be paired with a full or unspecified examination. This is **only a text screen**, not clinical equivalence.
5. Epic ECHO_PERFORMED_DTM exactly equals EIMS ECHO_PERFORMED_DTM floored to the minute.

A pair passing these conditions is **PROVISIONAL_ADJUDICATION_CANDIDATE**, **not confirmed same exam**. Timestamp exceptions, missing metadata, other-source records, differing scope, and multiple studies remain withheld. If a matching recorded timestamp occurs in two physical studies, the clinical adjudicator—not the timestamp rule—must resolve it.

## 4. Specific decisions requested from Mayo

| Decision topic | Questions / required evidence | Requested outcome |
|---|---|---|
| Timestamp semantics | Do both ECHO_PERFORMED_DTM fields refer to the same acquisition/workflow event? Is the apparent minute truncation performed by Epic, EIMS, ingestion, or a shared upstream system? | Documented source-system interpretation |
| Cross-system identifiers | Are EIMS and Epic accession, ORDER_PROC_ID and ENCOUNTER_NUMBER values drawn from different namespaces? Is there an authoritative order or exam crosswalk? | Verified mapping hierarchy or statement that none exists |
| Multiple records | Which records are duplicate documentation, repeat acquisitions because of inadequate quality, and actually distinct clinical TTE studies? | Clinician-approved exam-level adjudication criteria |
| Image identity | How does each ECHO_TEST_FPK map to DICOM StudyInstanceUID, series and acquisition time? Which actual study is accepted? | Verified EIMS/Epic-to-DICOM linkage |
| TTE type / quality | Are the source descriptions clinically equivalent? How should limited, focused, rejected, repeated or incomplete exams be handled? | Explicit scope and quality acceptance rule |
| Measurements | For an accepted physical examination, may previously missing LVEDV and LVESV be supplied by EIMS explicit-mL measurements? Is the provisional biplane → 3D → single-plane hierarchy acceptable? | Signed unit/method/source precedence decision |
| Model exceptions | What model-specific completeness or label exceptions are valid, including imaging and wall-motion limitations pending Mayo data? | Signed model-by-model exception register |
| Governance | Which signatures are required before writing a separate cohort version, locking a reference set or running model validation? | Approved protocol and sign-off owners |

## 5. Restricted MCP review materials

The review packet builder produces an **in-memory** review queue for all EIMS-plus-other-source cases, with both provisional candidates and exceptions. It contains patient/index-day keys, source test FPKs, source IDs, recorded exam times, descriptions, screening disposition, and **boolean** indicators that an eligible numeric LV volume could fill a saved missing value. It does **not** place raw volume measurements in the reviewer queue.

The following are private and remain **inside authorized Mayo MCP**:

- Case-level adjudication queue, including exceptions and competing-study situations.
- EIMS/Epic test record pair evidence and exact screening reason tallies.
- Saved-versus-conservative-versus-provisional LVEDV/LVESV impacts and completeness details.
- Signed timestamp offset, minute-boundary, source provenance and same-source repeat-record diagnostics, when clinical review requires them.

Clinical decisions should distinguish:

| Clinical disposition | Consequence |
|---|---|
| **Confirmed same physical examination** | Document crosswalk evidence and accepted DICOM study before considering measurements |
| **Repeat acquisition during one assessment** | Preserve each acquisition and have a clinician select the accepted imaging/measurements |
| **Confirmed separate examinations** | Retain distinct examinations; no source merge |
| **Unresolved** | Withhold measurements pending additional evidence |

For each adjudicated case, the reviewer should record the disposition, accepted examination/study identifier (if any), evidence, reviewer, review date, and rationale. The decision fields in the generated queue are **blank by design**.

## 6. Approval gates and next actions

**Before any clinical reference, policy change, lock or scoring operation:**

- Confirm source-system timestamps and identifier namespaces with Mayo data stewards.
- Receive the remaining DICOM/image data and verify image linkage to the proposed records.
- Clinically adjudicate a documented sample covering provisional candidates **and** timestamp exceptions, competing studies, and potential repeats; review how the method would behave outside this saved cohort.
- Record signed policy for source selection, repeat acquisitions, accepted TTE scope, EIMS volume method hierarchy, and model-specific exceptions.
- Complete cumulative disclosure review of any aggregate tables proposed for distribution.
- Preserve the original cohort and Sampson-authorized **engineering comparison** version. Once clinical authorization is recorded, build a separate **clinically approved version** using the signed, tested matching rules; do not silently relabel or overwrite the provisional engineering table.

**Still withheld:** wall-motion reference adjudication, DICOM-linked model image validation, locking the validation reference and scoring agent/model outputs.

The existing create-only versioned cohort workflow currently implements the **conservative** single-EIMS-only selection rule. It must **not** be assumed to implement or authorize this provisional cross-source policy.

## 6A. December 4 priority and ownership decision

Sampson directed that the engineering comparison may continue but further
completeness-extraction tuning is **deprioritized**. Deficiencies below
target are candidate **model-specific exceptions**, not accepted exceptions
until Dr. Tamanna signs the register. Each register entry must contain
the affected data element, observed value (kept inside Mayo MCP pending
disclosure clearance), individual target, affected endpoint, limitation
wording, reviewer, and signed decision.

**Immediate priority: wall-motion reference feasibility.** Evaluate usable
`ref_wma`, LAD/RCA/LCx territory and global-hypokinesis references on
the provisional candidate cohort, first as unverified reference
availability, then as *exam-matched* references once the source and DICOM
linkage has been established. Sensitivity and specificity denominators
must be split into abnormal and normal classes respectively. The existing
`scripts/sample_size_report.py` does **not** cover the wall-motion
extension (no configured Phase 1 estimate), so its default Echo results
must not be represented as wall-motion power. If usable reference
counts are insufficient, a cardiologist reading step is needed.

**Adam / Mayo data stewards:** confirm EIMS/Epic recorded-time semantics,
accession/order/encounter identifier namespaces and any authoritative
crosswalk, `ECHO_TEST_FPK`-to-DICOM `StudyInstanceUID` linkage, and whether
the existing 1,600-study de-identification approval (or a separate
approval) covers Echo.

**Dr. Tamanna / clinical sign-off:** determine accepted EIMS
LV-volume source and biplane > 3D > single-plane method order
(with conflicts withheld), physical-study vs repeat-acquisition
policy, applicability of the timestamp rule after source confirmation,
and sign the model-specific exception register / Echo sign-off sheet.

Until these dependencies are resolved, the engineering candidate remains
**non-scoring and unlocked**. Non-image validation preparation can continue
without asserting clinical reference readiness.

**Engineering handoff prepared December 7, 2026:** See
[the non-PHI source/clinical handoff checklist](echo_phase2_mayo_review_handoff.md)
for the designated decision owners, requested source evidence, clinical
reference rules, and unresolved governance gates. The restricted Mayo
packet has a populated screening queue and deliberately blank clinical
decision fields; no clinical approval is implied by those structural
checks.

## 7. Decision record (to be completed by Mayo)

| Required decision | Outcome / conditions | Reviewer / signed record |
|---|---|---|
| Timestamp semantics and source crosswalk | Pending | Pending |
| Same physical study vs repeat acquisition policy | Pending | Pending |
| EIMS volume measurement precedence | Pending | Pending |
| DICOM study crosswalk and clinical image identity | Pending | Pending |
| Model-specific completeness exceptions | Pending | Pending |
| Engineering candidate comparison build only | **Authorized by Sampson (email, December 4, 2026)**; provisional cohort built and independently verified; no clinical approval implied | Sampson's email; formal sign-off not claimed |
| Authorization for clinically adjudicated reference cohort / policy adoption | **Not authorized** | Pending |
| Authorization for model validation scoring | **Not authorized** | Pending |

**Requested meeting outcome:** Mayo confirms the evidence required for an acceptable examination crosswalk, determines which decisions require clinician adjudication, and identifies owners for the source, imaging, and exception approvals. The engineering comparison is already saved; no clinical promotion, lock or scoring is requested.

---

**Internal implementation reference:** The in-memory packet is generated using the helper under echo_wm_training/eims_mayo_review_packet.py. Its safe-shaped summaries are not automatically releasable; the restricted case queue must not be sent outside Mayo MCP.
