# Failure log

Every failure we found, why it happened, and what now guards against it. Add new
entries at the bottom of the right section; give each an ID, and keep the cause
category to one of the list below so the counts stay meaningful.

**Cause categories**

| Category | Meaning |
|---|---|
| layout | the document's structure (tables, headers, logos, page breaks) hid or split the data |
| units | numbers, units, ranges or rounding were read wrongly |
| ambiguity | the document supports more than one answer; a convention has to decide |
| misreading | a model read the text wrongly (wrong column, wrong arithmetic, two things taken as one) |
| unsupported | a model stated something the text does not say (inference, invented evidence) |
| model behaviour | the model did not follow the prompt, looped, padded, or ran out of room |
| overfitting | rules or prompts built on one document failed on the next |
| preprocessing | our own text handling created the problem |
| tooling | a library or environment default lost or garbled data without an error |
| evaluation | the evaluator, an answer key or the test data was wrong |

**Status:** fixed (a code change, guarded by a test where noted), guarded (not fixed at
the source, but caught and flagged), open.

**Counts (2026-12-03):** 30 entries. evaluation 6, model behaviour 6, misreading 4,
unsupported 3, ambiguity 3, layout 2, overfitting 2, tooling 2, units 1, preprocessing 1.
21 fixed, 6 guarded, 3 open.

## Excel

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| X1 | messy catalogue | read | tooling | pandas turned merged cells into empty values and kept the hidden cost column, with no error | naive reading ignores sheet structure | openpyxl with a merged-range map, header detection, hidden columns skipped; `test_extraction_regression` (144/144, 21/21) | fixed |
| X2 | messy catalogue | parse | units | "962-970" was read as -970 | the minus sign rule did not look behind | look-behind in the number regex; `test_value_parser` | fixed |
| X3 | messy catalogue | answer key | evaluation | max speed had kind "up_to", Ergo Lite 450 width was 56 instead of 61 cm | bugs in our own synthetic data generator | generator fixed; key validated before scoring | fixed |

## PDF rules

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| R1 | SW | classify tables | overfitting | the size table was not recognised | the rule expected the size in the first column, as in Hartmann | look for sizes in any column | fixed |
| R2 | SW, Ansell | classify tables | overfitting | rules found 44% of the table fields on the next two documents (100% on Hartmann) | rules were built on one layout | hybrid step: the LLM fills the gaps (91–98%) | fixed |
| R3 | all PDFs | tables | layout | manufacturer and other facts were not in any table | they live in prose, footers and logos | prose extraction with an LLM (Stage 7) | fixed |

## LLM extraction of prose facts

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| P1 | all | extract | model behaviour | gemma4 returned an empty answer (done_reason "length") | thinking used up the whole output budget | thinking off for extraction; empty-answer diagnostics and retries; `test_llm_extract` | fixed |
| P2 | Hartmann | extract and review | model behaviour | the thinking looped and rechecked endlessly | contradictory rules in one prompt; "find everything" with no end | separate extract and review calls; a fixed procedure; loop detection | fixed |
| P3 | all | extract | model behaviour | yes/no facts came back null | the value came before the evidence in the schema | evidence first (quote, page, value) | fixed |
| P4 | Hartmann | preprocessing | preprocessing | the review reported "nonsterile" vs "non-sterile" | we joined hyphenated line breaks, creating the word | real hyphens kept; `test_llm_extract` | fixed |
| P5 | SW, Ansell | extract | unsupported | "Nitrile" given as evidence for latex-free; "CAT III" for device class; "Non Latex" for powder-free | the model inferred facts the quote does not state | support check: the quote must contain the key word or value; `test_hybrid_regression` | fixed |
| P6 | SW | extract | ambiguity | product name "PF-95BK" vs the key's "PowerForm PF-95BK" (5 points lost, once per size) | PowerForm is the product line, PF the code for it; both are fair | answer key accepts both; product facts scored once | fixed |
| P7 | Ansell | extract | ambiguity | manufacturer "Ansell Healthcare Europe NV" vs "Ansell Limited" (6 points lost) | neither is labelled as the manufacturer in the PDF | answer key accepts both; a convention is needed for real data | fixed |
| P8 | SW | extract | unsupported | Haiku's product name added words not in its quote | the model described instead of copying | rejected by the support check; the file-name fallback is used (empty and flagged beats wrong) | guarded |

## LLM extraction of tables

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| T1 | Ansell | tables | misreading | "900 gloves per case (Size XXL)" stored as 900 boxes per case | gloves and boxes per case confused | plausibility check across sizes (5x the median); `test_ansell_misread_packaging_is_not_stored` | guarded |
| T2 | SW | tables | model behaviour | REACH, EU 2016/425 and FDA 21 CFR listed as standards | the model ignored the prompt's instruction | code filter: only EN/ISO/ASTM/ANSI/IEC codes; `test_sw_regulations_are_not_standards` | fixed |
| T3 | Hartmann | tables | unsupported | gemma made up quotes such as "palm 0.07 mm" (14 rejected values) | the model paraphrased the table into a quote | quote existence check; invisible in the score because the rules had the values | guarded |
| T4 | SW, Hartmann | tables | layout | correct row quotes were rejected: the label was only in the column header | the label-in-quote check assumed prose | accept the size's own row (item number, value, label on the page); `test_llm_tables` | fixed |
| T5 | SW, Ansell | tables | ambiguity | every model's standards list differs from the key (10/11 facts) | which listed codes count as "standards" is a judgement call | none yet | open |

## LLM review

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| V1 | SW | review | misreading | gemma claimed REACH 1907/2006 is outdated | wrong general knowledge | the verify step drops claims the document refutes; precision measured (`review_eval.py`) | guarded |
| V2 | all | review | misreading | Sonnet: lot-number digits, AQL norm vs own target, JKT codes, a storage instruction read as a warning | over-reading; 28 of 80 judged problems false | Haiku verifier against the document: precision 57% to 90%, recall 66% to 62% | guarded |
| V3 | all | review | model behaviour | Sonnet always filled the limit of 10, twice wrote 11 and broke the schema (a paid retry) | "up to 10" read as a target; the API cannot enforce the list length | retry on validation; could truncate in code | open |
| V4 | all | verify | misreading | gemma as verifier confirmed false claims, even after working out the arithmetic with thinking on | a small model defers to the claim it checks | keep Haiku as verifier (90% vs 69%) | guarded |

## Evaluation

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| E1 | all | evaluator | evaluation | an expected null ("not in the document") was scored wrong even when left empty | the evaluator compared null as a value | null is correct only if empty; `test_extraction_regression` | fixed |
| E2 | Ansell | evaluator | evaluation | Sonnet looked like the worst model (60/66) | one naming choice was counted once per size | product-level facts scored once; alternatives in keys | fixed |
| E3 | all | report | evaluation | the review column showed 0 or 1 | the report matched the limit note, not the problems | match "[model review, ..."; checked against the files | fixed |
| E4 | SW, Hartmann, Ansell | review labels | evaluation | five labels were wrong or too loose (PowerForm, manufacturer details, EN 455, expiry example, D5526) | labels drafted before the verify step showed counter-evidence | corrected only where the PDF text proves it, with the reason in the note; every model rescored | fixed |
| E5 | SW, Ansell | answer keys | evaluation | model-drafted keys are weaker evidence than the hand-made Hartmann key | drafted from text and page images, judgement calls checked by hand | `_label_source` note in each key | open |

## Environment

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| N1 | all | output | tooling | UnicodeEncodeError and mojibake in PowerShell | the Windows console code page (cp1252) | write output files as UTF-8 from Python; PYTHONUTF8=1 | fixed |
| N2 | all | verify | model behaviour | the gemma verifier would have been cut off mid-answer | Ollama caps answers at 2048 tokens by default | num_predict 8000 (12000 with thinking) | fixed |
