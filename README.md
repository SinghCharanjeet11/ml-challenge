<div align="center">

# Business Entity Resolution at Scale

**Matching millions of noisy, multilingual business records to the right company, across three countries and nine scripts, with a candidate set of 5.2 pairs per entity.**

**Amazon ML Challenge 2026** · team **bruteforce** · public leaderboard **0.9850** macro F0.5 · selected for the next round

![Language](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/dataframes-Polars-CD792C)
![Model](https://img.shields.io/badge/matcher-LightGBM-9ACD32)
![Transformer](https://img.shields.io/badge/cross--encoder-bge--reranker--base-FFD21E?logo=huggingface&logoColor=black)
![Score](https://img.shields.io/badge/leaderboard-0.9850%20F0.5-brightgreen)
![External data](https://img.shields.io/badge/external%20data-none-blue)

</div>

## Table of contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Key ideas](#key-ideas)
- [Results](#results)
- [What the data taught us](#what-the-data-taught-us)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Engineering highlights](#engineering-highlights)
- [Getting started](#getting-started)
- [Reproducing the submission](#reproducing-the-submission)
- [Project structure](#project-structure)
- [What we tried that did not work](#what-we-tried-that-did-not-work)
- [Team](#team)

## The problem

Source 1 is a list of business entities. Sources 2 and 3 are millions of records describing businesses, some of them the same companies written differently and many of them not. The task is to link each Source 2/3 record to the Source 1 entity it belongs to, or to nothing. The score is F0.5 per Source 1 entity, averaged, so precision counts twice as much as recall and a single wrong match on an entity with no true links turns a 1.0 into a 0.0.

What makes it hard:

| Trait of the data | What it forces |
|---|---|
| ~40% of Indian S2/S3 names written in Indic scripts (9 of them) | A transliteration step learned from the training links |
| Abbreviations, typos, digits as letters (`Sh4rma`), reordered words, dba/aka aliases | Normalisation and fuzzy features, never exact keys alone |
| Decoys that copy a real business with one change (house number a few apart, one business word swapped) | Features aimed at near-duplicates, and a model that reads the words themselves |
| No usable postal codes | Blocking on name, street, city and house number |
| France appears only in test (~15% of test entities) | Language-neutral features; country is never a feature |
| Test has about twice as many non-matching records per entity as train | A threshold chosen for test conditions, not the training holdout |
| ~280M raw candidate pairs per split | Chunked, memory-aware blocking and a learned filter |

## How it works

Every Source 2/3 record looks for its owner among Source 1 entities in its own country, then a cascade of models narrows the field and decides.

```mermaid
flowchart LR
    A["Raw TSVs"] --> B["Normalise +<br/>transliterate"]
    B --> C["Key blocking<br/>top 20"]
    B --> D["Char 3-gram TF-IDF<br/>top 10"]
    C & D --> E["~27 candidates<br/>per record"]
    E --> F["Pair features (50)"]
    F --> G["LightGBM filter<br/>top 3, p >= 0.01"]
    G --> H["Competition features (17)"]
    G --> I["Multilingual cross-encoder<br/>on every pair"]
    H & I --> J["Final LightGBM<br/>78 features"]
    J --> K["One owner per record<br/>+ threshold 0.83"]
    K --> L["matching_results.tsv"]
    G --> M["candidate_pairs.tsv"]
```

## Key ideas

| Idea | What it does |
|---|---|
| Learned transliteration | An Indic-to-Latin word dictionary built from the training matches covers 93% of test Indic words. No external lookup. |
| Two retrieval passes | Hashed name/address keys with IDF scoring catch messy addresses; character 3-gram TF-IDF on names catches typos and merged words. Together: 98.93% of true links retrieved. |
| Filter as candidate set | A light LightGBM keeps at most 3 candidates per record, cutting 275.7M test pairs to 8.9M (**5.2 per entity**) for 0.54 points of recall. |
| Decoy features | House-number distance, "close but different" numbers (6705 vs 6708), prefix numbers (67 vs 6705), extra words on each side, conflicting legal forms. |
| Competition features | Each pair is compared with the other records claiming the same Source 1 entity, so the model sees the crowd, not just the pair. |
| Cross-encoder on every candidate | `BAAI/bge-reranker-base` fine-tuned on raw text (original scripts), cross-fitted so train and test scores share one distribution. Its score and ranks become 11 LightGBM features. |
| One owner per record | Each S2/S3 record keeps only its best candidate, then a global threshold applies. |
| Test-aware threshold | Chosen for test density (0.83, 5,797,252 matches), not the holdout optimum. |

## Results

| Submission | Public leaderboard F0.5 |
|---|---|
| Single LightGBM, threshold from the holdout (0.2) | 0.964 |
| Same model, threshold raised to 0.8 | 0.9778 |
| LightGBM cascade (filter + competition features), tau 0.85 | 0.9795 |
| Cascade + small English cross-encoder on uncertain pairs | 0.9808 |
| **Multilingual cross-encoder on every candidate, as LightGBM features** | **0.9850** |

| Metric | Value |
|---|---|
| Candidate set (test) | 8,946,074 pairs, **5.2 per Source 1 entity** |
| Blocking recall on train | 98.93% before the filter, 98.39% after |
| Corrected holdout macro F0.5 | 0.9872 (LightGBM) to **0.9918** (+ cross-encoder) |
| Cross-encoder on held-out fold | AUC 0.9995, 1.1% errors at 0.5 |

## What the data taught us

- **The holdout hid the decoys.** Our first split assigned non-matching records to folds by a random hash, so each holdout entity saw only ~10% of its decoys and the holdout reported ~0.991 while the leaderboard said 0.964. Assigning each non-matching record to the fold of its nearest entity fixed it, and the holdout started behaving like the leaderboard.
- **Test is denser than train.** About twice as many non-matching records per entity, so the best threshold on test is far stricter (0.85 for the cascade vs ~0.5 on the holdout).
- **The generator marks decoys with specific words.** A record equal to its entity name plus "group", "holdings", "exports" or "infratech" is a true match 0% of the time; plus "company", "services" or "society", ~99%. Counting extra words can't see that; a cross-encoder can, and being multilingual it carried the rule to France, which it never saw labelled. Records adding "Groupe" were accepted 16% of the time by the cascade and 0.03% by the cross-encoder.
- **New information transfers, re-weighting does not.** Several ideas that improved the corrected holdout lost on the leaderboard. Both cross-encoders, which read the text itself, won.

## Tech stack

| Layer | Technology |
|---|---|
| Data processing | Polars, PyArrow, NumPy |
| String similarity | RapidFuzz (ratio, token set/sort, partial, Jaro-Winkler) |
| Fuzzy retrieval | scikit-learn TF-IDF + `sparse_dot_topn` sparse top-k |
| Matching models | LightGBM (filter and final matcher) |
| Cross-encoder | PyTorch 2.7, transformers 4.57, `BAAI/bge-reranker-base` (XLM-RoBERTa base, 278M params, MIT), bf16 |
| Compute | 16 GB laptop for development; AWS r6i.4xlarge (CPU steps) and g5.2xlarge with one A10G (GPU steps) |

## Architecture

### Blocking

```mermaid
flowchart TB
    Q["S2/S3 record"] --> CTRY{"Same country label only<br/>(zero cross-country links)"}
    CTRY --> K1["Name keys: core tokens, token pairs,<br/>joined name"]
    CTRY --> K2["Address keys: tokens, every number,<br/>bigrams"]
    CTRY --> K3["Name x address combos"]
    K1 & K2 & K3 --> IDF["Rarest keys first, drop keys shared by<br/>more than 1,000 entities, sum IDF"]
    IDF --> T20["Top 20"]
    CTRY --> TF["Char 3-gram TF-IDF on core name"]
    TF --> T10["Top 10"]
    T20 & T10 --> MERGE["Merge; missing pass score = 0"]
```

| Candidate set (train) | Pairs per entity | True links kept |
|---|---|---|
| Key blocking, top 10 | 46 | 98.15% |
| Key blocking, top 20 | 92 | 98.50% |
| Keys top 20 + TF-IDF | 128.9 | 98.93% |
| **+ filter (p >= 0.01, top 3 per record)** | **4.4** | **98.39%** |

### Cross-fitting the cross-encoder

Training scores must look like test scores, or the final LightGBM learns to trust a feature that is overconfident on train.

```mermaid
flowchart LR
    S["Training records"] --> F0["Fold 0<br/>(by S1 entity, or top<br/>blocking candidate)"]
    S --> F1["Fold 1"]
    F0 --> M0["Model 0"]
    F1 --> M1["Model 1"]
    M0 -->|scores| F1
    M1 -->|scores| F0
    T["Test pairs"] --> SPLIT["Same fold rule"]
    SPLIT --> M0 & M1
```

Each model trains on 2.5M pairs (1M true links, 1M hardest blocking negatives, 0.5M others), then a second pass on 1.4M fresh pairs at a lower learning rate.

### Final decision

```mermaid
flowchart LR
    P["78 features per pair"] --> LGB["LightGBM<br/>127 leaves, 924 rounds"]
    LGB --> BEST["Best candidate per S2/S3 record"]
    BEST --> TH{"score >= 0.83?"}
    TH -->|Yes| MATCH["Match"]
    TH -->|No| NONE["No match"]
```

## Engineering highlights

- **A memory leak hidden in a one-liner.** `group_by().head()` in Polars returned views that kept each chunk's whole grouped table alive, and blocking grew past 26 GB on a 16 GB laptop. Filtering on a rank column instead brought it to ~5 GB.
- **Parsing traps handled up front.** Some names contain literal quote characters, and some are literally `NA` or `null`. Every TSV is read with quoting and NA-conversion off, and row counts are asserted.
- **The metric is verified.** `metric.py` reproduces the challenge's 0.714 worked example and agrees with an independent implementation to within 3e-13.
- **Thresholds are re-tunable without re-scoring.** `rethreshold.py` rewrites a matching file at any threshold from saved scores.
- **No external data.** Word maps are hand-written; dictionaries are learned from the provided training data only. The only pretrained component is the MIT-licensed cross-encoder.

## Getting started

### Prerequisites

- Python 3.11 or newer (tested on 3.11 and 3.12)
- ~128 GB RAM for the CPU steps at full scale (or a smaller machine with `POLARS_MAX_THREADS=4` and patience)
- A CUDA GPU for the cross-encoder steps (we used one NVIDIA A10G)
- The challenge data in `dataset/student_resource/dataset/{train,test}` (not included in this repo)

### Install

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128   # CPU only: /whl/cpu
pip install -r code/business_entity_resolution/requirements.txt
```

## Reproducing the submission

Run every script from `code/business_entity_resolution/src`. Intermediate files go to `work/`, submission files to `output/`.

```bash
cd code/business_entity_resolution/src
python block_split.py train --blocking v2     # dictionaries, record prep, key + TF-IDF blocking
python block_split.py test --blocking v2
python featurise_all.py train                 # pair features for every candidate
python featurise_all.py test
python stage2.py --anchor --neg_weight 2 --save_comp --tag _f   # filter, candidate set, competition features
python reranker.py text train                 # cross-encoder (GPU)
python reranker.py text test
python reranker.py pairs
python reranker.py fit 0 --check
python reranker.py fit 1 --check
python reranker.py score test --tag _b
python reranker.py score train --tag _b
python stage3.py --rr_tag _b                  # final LightGBM
python rethreshold.py RR 0.83                 # final matching file
```

The second fine-tuning pass, the file copies and the validator command are listed in full in [`code/business_entity_resolution/README.md`](code/business_entity_resolution/README.md).

| Step | Time |
|---|---|
| Key blocking | ~16 min per split |
| TF-IDF blocking (train) | ~86 min |
| Features, 284M train pairs | ~22 min |
| Filter model / final model | ~20 min / ~6 min |
| Cross-encoder fine-tuning (two models) | ~3 h on one A10G |
| Cross-encoder scoring (18.8M pairs) | ~1.7 h on one A10G |

## Project structure

```text
code/business_entity_resolution/
├── README.md               exact commands for the submitted pipeline
├── requirements.txt        pinned versions
└── src/
    ├── io_utils.py         TSV reading (quoting off, row counts checked), submission writing
    ├── normalize.py        text cleaning, street types, states, legal forms
    ├── translit.py         Indic-to-Latin dictionary learned from train matches
    ├── blocking.py         hashed key blocking with IDF scoring
    ├── tfidf_blocking.py   char 3-gram TF-IDF name blocking
    ├── pipeline.py         record prep, candidate caching, chunked featurising
    ├── block_split.py      blocking entry point per split
    ├── featurise_all.py    pair features for every candidate
    ├── features.py         name, address, house-number and context features
    ├── stage2.py           filter model, candidate set, competition features
    ├── reranker.py         multilingual cross-encoder (cross-fitted, GPU)
    ├── stage3.py           final LightGBM with cross-encoder features
    ├── decide.py           one owner per record + threshold
    ├── metric.py           macro F0.5
    └── rethreshold.py      re-threshold saved scores
docs/                       PRD, challenge overview, EDA stats
reports/                    architecture notes and forensic analysis of an earlier pipeline
scripts/                    error analysis and train/test shift investigations
Documentation_template.md   full write-up submitted with the solution
```

## What we tried that did not work

| Experiment | Local evidence | Leaderboard |
|---|---|---|
| Lenient threshold for records without an address | holdout +0.0020 | 0.9776 (worse) |
| Stricter threshold for France | none (France not in train) | 0.9792 (worse) |
| Word-level and "twin" features | corrected holdout +0.0019 | 0.9749 (worse) |
| Per-cell thresholds from a train/test density-ratio estimate | estimated gain | 0.9784 (worse) |
| Synthetic decoys to simulate test density | could not reproduce leaderboard behaviour | not submitted |

Full details, error breakdowns and the reasoning behind every threshold are in [`Documentation_template.md`](Documentation_template.md).

## Team

- [Charanjeet Singh](https://github.com/SinghCharanjeet11)
- Vanshika Srivastava
