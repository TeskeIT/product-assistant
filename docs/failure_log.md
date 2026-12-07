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

**Counts (2026-12-07):** 64 entries. layout 10, evaluation 10, preprocessing 10, model behaviour 7,
misreading 7, ambiguity 6, unsupported 5, overfitting 4, units 3, tooling 2.
41 fixed, 18 guarded, 5 open.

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

## Layout: the Karma Medical catalogue (ruled tables across facing pages)

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| L1 | Karma | tables | layout | Docling squashed each product's rows into one (9 of 46 rows on page 1), put values in wrong columns and lost the merges on the right pages | a layout model guesses structure from appearance; dense merged cells defeat it | read ruled tables by their drawn lines (PyMuPDF `find_tables`, `ruled_tables.py`); Docling kept for its clean headers | fixed |
| L2 | Karma | tables | layout | facing pages have different row lines (Min./Max. sub-rows, lines at other heights), so row numbers do not match | the halves were drawn separately | join by geometry: each seat-width cell is a band, every column contributes the cell(s) in it; unused cells reported; `test_ruled_tables` | fixed |
| L3 | Karma | tables | layout | KM-5000: no row lines inside the seat-width column (one cell "460 425 460") and a line through the caster cell | lines missing or misplaced in the PDF | split a key cell whose lines are single numbers; flag the whole product block for review (2 caster values still wrong, both flagged) | guarded |
| L4 | Karma | tables | layout | stray lines cut merged cells in about 20 places; the cut-off pieces came out empty, silently | a line drawn across a merged cell | an empty piece joins its neighbour in the same product block (missing values are printed "-"); a note on the row | fixed |
| L5 | Karma | tables | evaluation | my first repair for L4 always took the cell above, and gave Flexx and AGILE the values of the product above them | assumed cuts only happen at the bottom of a merged cell | caught by the sampled answer key (457 to 460 of 462); fixed with the product-block rule; `test_a_cut_merged_cell_joins_the_neighbour_in_the_same_product` | fixed |
| L6 | Karma | values | ambiguity | "/" means caster / wheel, mm / inch, options, without / with, or is never explained; Q and F codes are never defined | the catalogue assumes the reader knows its conventions | keep printed conditions as printed, read a bare "/" as options, note every assumption (318 notes); `test_karma_values` | guarded |
| L7 | Karma | values | units | `value_parser` read "400 (15.7 in)" as 400 inches = 10,160 mm | it applies a unit found anywhere in the text to the first number | the Karma layer removes bracketed inch conversions first (the header gives the unit); `value_parser` itself still has the flaw | open |
| L8 | Karma | values | ambiguity | the manufacturer is not in the text or metadata; only our file name says "Karma Medical" | a catalogue excerpt without cover or footer | manufacturer "unknown" with a warning, as for the gloves | guarded |

## Specification sheets (label | value, the Quickie Q6 Edge 3)

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| S1 | Quickie | values | misreading | "B (Group 3)", "Mid-wheel 6® drive", "Two 12-volt ...", "8-amp" became the numbers 3, 6, 12 and 8 | a number in a line of words was taken as the value | a number only counts with a unit; otherwise the line stays text; `test_numbers_without_a_unit_stay_text` | fixed |
| S2 | Quickie | values | units | "Up to 19 miles (31 km)" became 19 with no unit | `value_parser` knew neither miles nor km | km and miles added as a distance unit, kept apart from mm | fixed |
| S3 | Quickie | footnotes | layout | "Component Weights" refers to footnote 7; the sheet prints only 1-6 | a defect in the document | a warning per missing footnote | guarded |
| S4 | Quickie | metadata | layout | product name and manufacturer only in the logo | the logo is a drawing, not text | file name and "unknown", each with a warning (a page image would be needed) | guarded |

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

## Unseen document: the RS Pro (Detectamet) glove sheet

First scored before any change, with an answer key written before any extractor ran:
0/24 per-size values for both gemma4:12b and Haiku 5.5; prose facts 7/9 and 8/9. After the
fixes below, replaying the same model answers: 23/24 and 22/24; prose 8/9 and 9/9. A fresh
gemma run after the fixes confirmed 23/24 and 8/9.

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| U1 | RS Pro | tables | overfitting | both models read all four item numbers; the hybrid step ignored them, so 0/24 | the hybrid step only filled variants the rules found; on the three known PDFs the rules always found them | when the rules find no variants, LLM rows create them if the item number is printed in the document; `test_llm_rows_create_variants_only_when_the_rules_found_none_and_the_item_is_printed` | fixed |
| U2 | RS Pro | extract | preprocessing | "Non-sterile" was rejected as evidence for sterile = false | `normalise` makes it "nonsterile", and the key word had to start a word (P4 again, in another check) | key words are also tried with in-word hyphens as spaces; `test_non_sterile_supports_sterile_false` | fixed |
| U3 | RS Pro | tables | overfitting | "BS EN 1186-9:2002" was filtered out as "a regulation?" | the standards filter knew only codes starting with EN, ISO, ASTM, ANSI, IEC | national prefixes (BS, DIN, NF, SS ...) accepted; `test_national_prefixes_are_standards_regulations_are_not` | fixed |
| U4 | RS Pro | review | preprocessing | gemma's correct quotes were "not found in the document" | the PDF prints curly quotes (9.56”), the model wrote straight ones | `normalise` unifies “ ” ″ ‘; `test_straight_and_curly_quotes_match` | fixed |
| U5 | RS Pro | answer key | evaluation | my key had "EN 1186-9:2002" where the document prints "BS EN 1186-9:2002" | not recorded as printed | corrected with a note; the evaluator now compares codes as codes (dash spacing, reapproval year) | fixed |
| U6 | RS Pro | document | ambiguity | palm widths 85/95/105 in the feature lists, 94/105/113 +/- 3 in the specification table | the document contradicts itself | both reviews (gemma, Haiku) reported it; the key accepts either value | guarded |
| U7 | RS Pro | extract | misreading | gemma gave the manufacturer as "detectamet.global", the web address | the company name is only in a disclaimer at the end | none; Haiku found "Detectamet Ltd" | open |
| U8 | RS Pro | review | layout | three real palm-width problems were marked "quote not found: check by hand" | the comparison quote "M 94 +/- 3" joins a table row, but the PDF text lists the table column by column ("M L XL 94 +/- 3 ...") | none; the problems stay, flagged for a manual check (table-aware quote checking would fix it) | guarded |

## Retrieval and answers (Stages 4-6)

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| R1 | Karma | chunking | layout | questions on user weight, folded width and total mass (k1, k2, k5, a5) had no answerable fixed or structure chunk | the tables run across facing pages: the product name is on the left page, those values on the right | records chunks (from the joined rows) answer them; fusing fixed with records reaches them | guarded |
| R2 | Q6 Edge 3, all | keyword search | preprocessing | BM25 on structure chunks found 2 of 7 paraphrase questions, and hybrid search dropped structure's recall@5 from 95% to 80% | every table row repeats the product name in its header, so a question sharing only that name matches every row and the shortest wins | the re-ranker restores the order (structure:hybrid/rerank 95%) | guarded |
| R3 | all | fusion | preprocessing | fixed + records fused worse than fixed alone on the hard set | the fusion merged only the top 5 of each list, so a chunk 6th in both never counted | each list goes into the fusion 20 deep (FUSE_DEPTH) | fixed |
| R4 | all | caches | preprocessing | the embedding and re-ranker caches were named `---.json` and `-------.json` | a regex inside an f-string picked up an extra backslash and replaced every character but w | regex outside the f-string; the two files renamed, so no cache was lost | fixed |
| R5 | Karma | retrieval | preprocessing | "What seat height does the Flexx have?" (k3, g17): the plain Flexx ranked 11th; both models answered for the Flexx Tall, HD and Junior | one records chunk per variant: near-identical variant chunks of other Flexx models fill the top five | `/diverse` lifted the evidence to rank 3, but the chunk was the page text, where the table reads column by column: Haiku could not use it, gemma misread it (A6). Now `/product`: when the question names a product exactly, that product's records chunk goes first; both models then answer 390-530 mm, 22/22 correct; `test_named_product_comes_first_end_to_end` | fixed |
| A1 | SW | answer eval | evaluation | u8 (is the PF-95BK latex-free?) was scored "invented" for both models, though both said the sources do not state it | my prompt told the model to answer the part it could and my scoring read any found = true as an answer | a three-way status (answered, partly, not_in_sources); partly counts as a refusal on unanswerable questions; `test_scoring_outcomes` | fixed |
| A2 | all | answer | model behaviour | 8 of gemma's 69 quotes had an "unknown source": labels like "S1, S2" or "N/A" | the schema allowed any string as the source label | the label is an enum S1..S5; `test_source_labels_are_limited_by_the_schema` | fixed |
| A3 | RS Pro | answer | unsupported | gemma quoted "made from 100% nitrile"; the source says "manufactured from 100% nitrile" | a paraphrase presented as a quote | the quote check in code marks it "quote not in source" | guarded |
| A4 | SW | answer | unsupported | asked whether the PF-95BK is latex-free, gemma answered "it is a nitrile examination glove" with status answered; Haiku said the sources do not say | an implied answer: the model answered a nearby question it could quote, and let the reader infer the rest | none in code (every quote was real); the answer key scores it as invented, so the eval shows it | guarded |
| A5 | Hartmann, RS Pro | retrieval | evaluation | "Which gloves have a shelf life of three years?" lost the Hartmann chunk under `/diverse`, and both models named only RS Pro; the retrieval eval still scored it rank 1 | the eval counted any right document's evidence; and the first diversity measure (word overlap) took records of different products as copies, since they share field names | the eval now needs every right document (`first_full_rank`); diversity counts only same product or same page as a copy; `test_several_right_documents_count_only_when_all_have_shown_up`, `test_diversify_does_not_treat_records_of_different_products_as_copies` | fixed |
| A6 | Karma | answer | misreading | gemma answered "the Flexx (KM-1500) is 410-460 mm", quoting "410 - 460" from the page text of the Karma table | the page text lists the table column by column, so a real quote sat next to the wrong product name | none in code: the quote is real. The quote check cannot catch a value attributed to the wrong row; `/product` now puts the records chunk (row joined) first, so the page text is no longer the only source | guarded |

## Classification (EMDN)

| ID | Document | Step | Category | What happened | Cause | Fix and guard | Status |
|---|---|---|---|---|---|---|---|
| C1 | Karma | product text | preprocessing | KM-5000 got "WHEELCHAIRS - OTHER"; Haiku said the text gave no wheel size | the product text held only the first variant, and KM-5000's first two variants have empty wheel cells | the product text holds every distinct value line over all variants; `test_product_text_takes_values_from_every_variant` | fixed |
| C2 | Ansell | candidates | preprocessing | no glove code among the 15 candidates; laboratory and surgical-glove codes instead | the raw product text (standards, chemicals, food approvals) was the search query; the code list uses nomenclature words | the model writes a short generic description first and search uses it (`describe`); right code in the candidates 10/12 → 12/12 | fixed |
| C3 | Karma | candidates | preprocessing | Ergo Lite (14 in wheels): PUSH WHEELCHAIRS was not among the candidates; Haiku reasoned "push" and had to pick "OTHER", gemma picked an accessory code | search found the right group but not that sibling | the other codes of the best candidates' groups are added (`expand_by_branch`); `test_expansion_adds_the_siblings_of_the_best_groups` | fixed |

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
