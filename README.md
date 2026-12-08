# Product assistant

Turns messy medical product documents (supplier Excel sheets, manufacturer PDFs, a
wheelchair catalogue with tables split across facing pages) into structured product
records. Then it answers questions about them with a checked quote behind every claim,
and assigns each product its EU medical device code (EMDN).

Everything runs locally on one PC (Ollama, Qdrant, an RTX 5080). The same pipeline can
also call Claude through the Anthropic API, so local and hosted models can be compared
on the same tests. Every result below was measured against an answer key written
before the code was run on that data.

A learning project in AI engineering: document intelligence, LLM extraction, retrieval
and RAG, built in eight stages. What it taught is in [docs/lessons.md](docs/lessons.md);
every failure along the way, with its cause and what now guards against it, is in
[docs/failure_log.md](docs/failure_log.md) (64 entries).

## Results

| Task | Measured on | Result |
|---|---|---|
| Excel extraction (rules) | synthetic messy catalogue, 2 sheets | 144/144 and 21/21 values |
| PDF table extraction (rules) | Hartmann glove sheet | 50/50 table fields |
| PDF tables, rules + LLM for the gaps | SW and Ansell glove sheets | 44% of fields with rules alone; 91% and 98% with the hybrid step |
| Catalogue tables split across pages (geometry, no LLM) | Karma Medical, 33 products, 169 variants | 460/462 sampled cells, 3,660 measurements |
| Specification sheet with footnotes | Quickie Q6 Edge 3 | 31/31 values |
| Unseen document, key written first | RS Pro glove sheet | 0/24 per-size values as is; 22-23/24 after fixing four gaps in our code |
| LLM review of an extraction (precision / recall) | 3 glove sheets, labelled findings | Haiku 94% / 44%, Sonnet 57% / 66%, Sonnet + Haiku as verifier 90% / 62% |
| Retrieval, recall@5 | 25 questions; 20 harder ones | 100% on both |
| Answers with citations | 22 answerable, 8 unanswerable questions | 22/22 correct with gemma4:12b and Haiku; refusals 8/8 Haiku, 7/8 gemma |
| Follow-up questions in a chat | 8 conversations, 10 follow-ups | 10/10 with query rewriting; 6/10 without |
| EMDN classification | 13 products | 13/13 with both models; 11/13 when searching with the sheet's own words |

Cost and speed, Claude Haiku 5.5: about $0.004 per document for extraction, $0.013 for 30
questions answered, $0.009 for 13 products classified. Locally, gemma4:12b answers a
question in about 4 s and re-ranking takes 0.07 s per question on the GPU.

These are small test sets: 6 documents and 13–30 questions per task. They show that the
methods work and where they break, not production accuracy.

## How it works

```mermaid
flowchart LR
    subgraph Extract
        X[Excel sheets] --> R[rules: headers, merged cells, units]
        P[PDFs] --> T[table geometry and layout rules]
        T --> H[LLM fills the gaps, every value quoted and checked]
        R --> REC[(product records)]
        H --> REC
    end
    subgraph Search
        REC --> C[chunks: page text and records]
        P --> C
        C --> Q[(Qdrant: bge-m3 vectors and BM25)]
    end
    subgraph Answer
        U[question] --> W[rewrite a follow-up into a full question]
        W --> F[filter by the named product, hybrid search]
        Q --> F
        F --> RR[re-rank, one variant per product, named product first]
        RR --> A[LLM answer: status, claims, quotes]
        A --> V[quotes checked in code]
    end
    REC --> E[EMDN: describe, search 6,773 codes, pick, check]
```

**Extraction.** Rules first, an LLM only for what the rules miss.

- Excel and table-shaped PDFs are read by rules: header detection, merged cells,
  sideways tables, units, ranges and tolerances.
- Ruled tables are read by geometry (PyMuPDF), not by a document converter. Docling lost
  most of the Karma rows.
- The LLM (gemma4:12b locally, or Claude) extracts facts written in prose and fills gaps
  in tables. Every value must come with a quote, and code checks that the quote is in the
  document and states that value.
- A separate review step reports problems with the extracted data. A second model can
  check each problem against the document.

**Search.** Two kinds of chunks are indexed together: page text, and the extracted
records written out as text. They fail on different questions. A query is processed in
order:

1. Hybrid search: bge-m3 vectors and BM25 keywords, merged with Reciprocal Rank Fusion.
2. A metadata filter, when the question names a product.
3. A cross-encoder re-ranker (bge-reranker-v2-m3) on the top 20.
4. A diversity step, so variants of one product don't fill the list.
5. The product the question names exactly goes first.

**Answers.**

- The model gets five numbered sources.
- It must return a status (answered, partly, or not in the sources) and each fact as a
  claim with a source label and an exact quote.
- Code checks every quote against the source it cites.
- In a chat, a follow-up like "Are they sterile?" is first rewritten into a standalone
  question. The answer step never sees the history, so everything it says must still come
  from the sources.

**EMDN classification.**

1. The model writes a short generic description of the product.
2. Search finds the 15 closest terminal codes, and the other codes in their groups are
   added.
3. The model decides whether the product is a medical device at all, quoting the
   product text, and then picks one of the codes.

## Documents

| Document | Kind | Used for | Source |
|---|---|---|---|
| Hartmann Peha-soft nitrile fino | glove data sheet | extraction, hand-made answer key | [moh.gov.gr](https://moh.gov.gr/articles/epitroph-promhtheiwn-ygeias/diaboyleyseis-texnikwn-prodiagrafwn/texnikes-prodiagrafes-kai-protypa-apo-promhtheytes-kai-enwseis-aytwn/3773-yg-yliko-gantia-xeiroyrgika-aposteirwmena-amp-eksetastika-mh-aposteirwmena-mias-xrhsews?fdl=9426) |
| SW EcoTek PF-95BK | glove data sheet | extraction, review | [PDF](https://cdn.shopify.com/s/files/1/0073/1797/9225/files/236521_Product_Data_Sheet.pdf) |
| Ansell Microflex 92-134 | glove data sheet | extraction, review | [RS Online](https://docs.rs-online.com/7d8f/A700000013142326.pdf) |
| RS Pro 455-A265 (Detectamet) | glove data sheet | unseen-document test | [RS Online](https://docs.rs-online.com/f4a1/A700000014283255.pdf) |
| Quickie Q6 Edge 3 | power wheelchair specification sheet | spec-sheet reader | [PDF](https://ilsau.com.au/wp-content/uploads/2019/11/Q6-EDGE-3-Specifications.pdf) |
| Karma Medical wheelchair specifications | catalogue, tables across facing pages | layout, records, retrieval | [Karma Medical](https://www.karmamedical.com/wp-content/uploads/2021/05/2025-Karma-Medical-Global-Manual-Wheelchair-Specification.pdf) |
| `data/synthetic/messy_catalogue.xlsx` | generated supplier catalogue with an answer key | Excel extraction | in this repository |
| EMDN v.2026 | the EU code list | classification | [European Commission](https://health.ec.europa.eu/medical-devices-topics-interest/european-medical-devices-nomenclature-emdn_en) |

The manufacturer PDFs are not in this repository: the content is not ours to publish.
Download them from the links above into `data/raw/`, with these names (the code and the
tests find them by name):

```
data/raw/Hartmann Peha-soft nitrile fino.pdf
data/raw/SW EcoTek PF-95BK glove.pdf
data/raw/Ansell Microflex 92-134 glove.pdf
data/raw/RS Pro 455-A265 nitrile gloves.pdf
data/raw/Quickie Q6 Edge 3 power wheelchair.pdf
data/raw/Karma Medical wheelchair specifications.pdf
```

The EMDN list goes in `data/emdn/emdn.xlsx`. The links were checked in December 2026;
manufacturers move their files, so one may have changed since.

## Running it

Requirements:

- Windows or Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/).
- [Ollama](https://ollama.com/) with `gemma4:12b` and `bge-m3`.
- Docker for Qdrant.
- An NVIDIA GPU for the re-ranker: on Windows, `pyproject.toml` pulls PyTorch's CUDA 13.2
  build. It runs on the CPU too, at 3–9 s per question.
- For the Claude models, an `ANTHROPIC_API_KEY`.

```
uv sync
ollama pull gemma4:12b
ollama pull bge-m3
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
uv run pytest                      # no Ollama, Qdrant or API calls needed
```

The tests need no model and no database: the model's answers are saved as fixtures. With
the six PDFs in `data/raw/`, all 264 run; without them, the 11 that need the documents are skipped
and the other 253 pass.

Every step is a command (declared in `pyproject.toml`); `uv run <command> --help` shows its options.

Extraction:

```
uv run extract-excel data/synthetic/messy_catalogue.xlsx Gloves
uv run extract-pdf "data/raw/Hartmann Peha-soft nitrile fino.pdf"           # tables by rules
uv run extract-prose "data/raw/Hartmann Peha-soft nitrile fino.pdf" --model claude-haiku-5-5
uv run extract-tables "data/raw/SW EcoTek PF-95BK glove.pdf"                # rules + LLM for the gaps
uv run extract-karma
uv run extract-spec-sheet "data/raw/Quickie Q6 Edge 3 power wheelchair.pdf"
uv run compare-models run gemma4:12b claude-haiku-5-5 claude-sonnet-5-5
```

Search and answers:

```
uv run retrieval-eval build                                        # index the chunks in Qdrant
uv run retrieval-eval eval --strategies fixed:hybrid+records:hybrid/filter/rerank/diverse/product
uv run rag "Is the PF-95BK glove latex-free?"
uv run rag                                                         # a chat in the terminal
uv run streamlit run src/product_assistant/answer/app.py           # the chat in a browser
uv run rag-eval run --model claude-haiku-5-5
uv run rag-eval chat
```

Classification:

```
uv run emdn build                                                  # index the EMDN codes
uv run emdn classify "Karma Medical wheelchair specifications" "KM-2500"
uv run emdn-eval --model claude-haiku-5-5
```

## How it is evaluated

- **Answer keys are written before the code runs on that data.** They are in
  `answer_keys/`. For the RS Pro sheet, which was unseen, both scores are reported: before
  and after fixing what it exposed.
- **Record and replay.** The model's real answers are saved once as fixtures, so the
  regression tests replay them through our code in seconds, without a model.
- **What each eval checks:**
  - Extraction: per field and per value kind.
  - Retrieval: whether a chunk holding the evidence is in the top 5. Evidence is defined
    independently of chunking, so chunking strategies can be compared.
  - Answers: correct, cites the source that holds the answer, refuses what the documents
    don't say, and stays on the product being discussed.
- **The evaluators were wrong several times.** For example, an answer listing size M of
  every glove passed as correct for one glove. Each case is in the failure log, under
  "evaluation".

## Key decisions

- **Rules first, LLM for the rest.** Tables with a clear structure are read by code:
  it's faster, free and repeatable. The LLM handles prose and gaps.
- **Evidence before the value.** In every schema the model writes the quote first, then
  the value. Code checks the quote; the model's word is not enough.
- **Invent nothing.** A number without a unit stays text. A printed condition is kept
  with its value. Missing is better than guessed.
- **Measure the answers, not just the search.** Some retrieval changes looked good on
  recall and still made the answers worse. Only the answer eval caught that.
- **Local first.** gemma4:12b matched Claude on extraction and answers. Claude Haiku was
  better at refusing, and at reviewing when paired with a second model as verifier.

## Repository

The code is one package, `src/product_assistant/`, grouped by the steps of the pipeline:

| Path | What |
|---|---|
| `schema.py` | the product record: product → variants → measurements, with sources and issues |
| `values.py` | parsing values: units, ranges, tolerances, decimal commas |
| `text.py` | document text: pages of a PDF, normalising, finding a quote |
| `llm.py` | calling a model (Ollama or Claude) with a schema, retries, token and cost counts |
| `extract/` | Excel (`excel`, `excel_rows`), PDF tables by rules (`pdf_tables`, `pdf_product`), ruled tables by geometry (`ruled_tables`, `karma`, `karma_values`), spec sheets (`spec_sheet`), the LLM steps (`llm_prose`, `llm_tables`) |
| `search/` | chunking, BM25 (`keywords`), the metadata router, the re-ranker, and `pipeline`: indexing and retrieval |
| `answer/` | `rag`: answers with checked quotes, follow-up rewriting; `app`: the Streamlit page |
| `classify/` | `emdn`: EMDN classification |
| `evaluate/` | one module per evaluation: `extraction`, `models`, `review`, `retrieval`, `answers`, `emdn` |

Outside the package:

| Path | What |
|---|---|
| `answer_keys/` | every answer key and question set |
| `tests/` | 264 tests, with model answers saved as fixtures |
| `tools/` | the synthetic catalogue generator, the fixture saver, the Docling survey, quick inspection scripts |
| `docs/lessons.md` | what the project taught, with the evidence |
| `docs/failure_log.md` | every failure, its cause and its guard |

## Known gaps

- **Replaced regulations:** the review relies on the model's memory to spot a regulation
  that has been replaced. A list in code would be more reliable.
- **Product variants in Excel:** some are listed as separate products (Ergo Lite seat
  width 400 and 450) and are not merged.
- **Karma EMDN coding:** models whose variants mix 14 in and 24 in rear wheels would need
  one code per variant. They are not in the key.
- **gemma's implied answers:** asked whether the PF-95BK is latex-free, gemma answers that
  it is nitrile. That's true, but it doesn't answer the question, and the quote check
  cannot catch it.
- **No OCR:** a scanned page or a barcode on a product photo is not handled.
- **Small test sets:** 6 documents. With hundreds of similar products, the metadata filter
  and the product routing would matter far more than they do here.
