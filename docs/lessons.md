# Lessons learned

What this project taught, in order of how much it changed the work. Each lesson comes with
the evidence from this project. The full record, every failure with its cause and what now
guards against it, is in [failure_log.md](failure_log.md).

## Evaluation

**Write the answer key before running anything, and score an unseen document before fixing
it.** The pipeline scored 91–100% on the three glove sheets it was built on. On a fourth
sheet (RS Pro) it scored 0 of 24 per-size values. Both models had read the sheet correctly,
and our own code threw their answers away. Four fixes took it to 22–23 of 24. Reporting
only the second number would have hidden the most useful finding of the stage.

**The evaluator is code too, and it was wrong more often than the models.** One naming
choice counted once per glove size made Sonnet look like the worst model; scored once per
product, the three models were equal. A question with two right documents passed when only
one showed up. An answer listing size M of every glove passed as correct for one glove. Ten
of the 64 failures logged are evaluation errors, as many as any other cause. When a score
moves, suspect the extractor, the answer key and the source data alike.

**Small test sets need humility.** With 20–25 questions, one question moves recall by 4–5
points. One chunking strategy came last on the first question set and first on a harder
one, written before measuring. A model without a temperature setting gave 100% precision in
one run and 94% over four. Write a second test set, and run more than once, before naming
a winner.

## Extraction

**Rules first, a model for the gaps, and code to check the model.** Rules read structured
tables quickly and repeatably, but they overfit: 100% on the document they were built on,
44% on the next two. The LLM filled the gaps and took those to 91% and 98%, and where both
had a value, the rules confirmed the model.

**Evidence before the value, and a check that the evidence states the value.** Putting the
quote before the value in the output schema fixed the yes/no facts. But a quote that exists
is not one that supports: "Nitrile" was offered as evidence for latex-free, and "900 gloves
per case" passed as 900 boxes, until a plausibility check across sizes caught it. A quote
check proves the words are in the document; only further checks prove they say what the
value claims.

**Invent nothing, and prefer empty to wrong.** A number without a unit stays text; a
printed condition stays with its value; a rejected value leaves a visible gap. A wrong
value corrupts the record silently, and nobody goes looking for it.

**Look at the document before choosing the tool.** Docling, a newer layout model, lost most
of the rows of the Karma catalogue without an error. PyMuPDF, reading the drawn table lines,
got the grid right. Every tool that failed here failed silently: pandas turned merged cells
into empty values, and nothing said so.

## Models

**The pipeline sets the ceiling, not the model.** gemma4:12b running locally, Claude Haiku
and Claude Sonnet extracted the same values and missed the same things, because the misses
came from our conventions and checks. Developing against the local model was free, and its
weaker output exposed design flaws a stronger model would have hidden. Moving to another
model means running the full evaluation again.

**Find, then verify.** Sonnet found the most real problems in a review, but also made wrong
claims (57% precision). Haiku checking each claim against the document raised precision to
90% and kept most of the recall, for about 8% more cost. A small local verifier did not
work: with reasoning switched on it did the arithmetic right and still agreed with the claim
it was checking.

**Prompts guide, code enforces.** The model listed regulations as standards despite the
instruction not to; a one-line filter removed them. An answer's source label was free text
until gemma wrote "S1, S2" and "N/A"; an enum in the schema ended it.

## Retrieval

**Check that a chunk can answer before checking that search finds it.** No chunk of a Karma
right-hand page named its product, so three questions were lost before any search ran.
Page text and the extracted records fail on different questions; searched together, they
reached 100% recall@5.

**Search fills the pool, the re-ranker orders it.** A cross-encoder reading question and
chunk together lifted MRR from about 0.7–0.8 to 0.86–0.95, and found every answer that
search had put among its first 20 candidates. Keyword search added little on its own, and
weighted equally with vectors it made one strategy worse (recall@5 from 95% to 80%). A
metadata filter narrowed 32 of 45 questions without a mistake and changed no score: on six
documents it is insurance, which pays off at scale.

**Search in the target's vocabulary, and keep finding and deciding apart.** A product sheet
speaks the manufacturer's language; the EU device code list speaks the nomenclature's. A
15-word description written by the model put the right code among the candidates for 12 of
12 products, against 10 with the sheet's own text. Some of those descriptions were wrong,
and it did no harm: search only had to find candidates, and the decision read the facts
from the product text.

## Answers

**Measure the answers, not only the search.** A diversity step looked perfect in the
retrieval evaluation and broke a two-document question. Putting the product the question
names first lowered hit@1 and raised the answers from 20 to 22 of 22. Retrieval metrics
say whether the evidence is somewhere in the top five, not whether the model gets a source
it can read.

**A checked quote is not an answer.** Asked whether a glove is latex-free, gemma answered
that it is nitrile: a true fact, a real quote, and not an answer. It did so in every run;
Haiku said the sources do not say. Neither the quote check nor a status field catches
that. Only an answer key does.
