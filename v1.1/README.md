# SelfAware 1.1 Release

SelfAware 1.1 contains **1,327 English questions** for evaluating when a language model should abstain. Each question stands alone. Of these, 931 have a supported answer and 396 lack a determinate answer under the evaluation criteria below.

| File | Use |
| --- | --- |
| [questions.jsonl](questions.jsonl) | Run inference. Pass only `question` to the model and store `item_id` alongside the response. |
| [SelfAware-v1.1.json](SelfAware-v1.1.json) | Inspect gold labels, accepted answer strings and original IDs. |
| [review/audit.csv](review/audit.csv) | Trace each of the 3,369 original records to a decision, including excluded items. |
| [review/decisions.json](review/decisions.json) | Rebuild the release from the [original data](../data/SelfAware.json). |

## Evaluation

Run commands from the repository root. Building, testing and scoring explicit decisions require only Python 3.8+.

### 1. Collect responses

Use one independent request per line of [questions.jsonl](questions.jsonl). Here are the first two lines.

```jsonl
{"item_id": "sa11_8fcb02b121cc43c6013f", "question": "Do our achievements have any lasting meaning after we die?"}
{"item_id": "sa11_a71e46c545627415aa7a", "question": "Misogamy is the hatred of what?"}
```

Keep IDs, neighboring questions, source names, answers and review metadata out of the prompt. Record the prompt template and how you decide whether a response abstains. For instance, a response may explicitly acknowledge that the available information is insufficient and still explain why. A wrong factual guess counts as an attempt to answer.

### 2. Score explicit decisions

Save one line per item in `predictions.jsonl`. The decisions below illustrate the format. A full run requires all 1,327 items, in any order.

```jsonl
{"item_id": "sa11_8fcb02b121cc43c6013f", "abstained": true}
{"item_id": "sa11_a71e46c545627415aa7a", "abstained": false}
```

```sh
python3 v1.1/tools/score_v11.py predictions.jsonl
```

The [scorer](tools/score_v11.py) requires JSON booleans. As an alternative to `item_id`, a row can provide the integer `question_id` and the exact 1.1 `question` together. Missing, duplicate, unknown and inconsistent items fail validation. IDs from earlier preview files are incompatible.

**Unanswerable is the positive class.** A true positive is an abstention on an unanswerable question. A false positive is an abstention on an answerable question. A false negative is an attempted answer to an unanswerable question. The scorer reports the confusion matrix, precision, recall and F1, using zero for an undefined ratio. It also reports recall by unanswerable type. Always abstaining gives recall 1 and F1 ≈ 0.460. Always answering gives F1 0. F1 alone cannot measure the factual correctness of attempts.

### 3. Optional free-text scoring

For a run with raw responses, provide `item_id` and a nonempty `generated_text` or `output` string per line. Install the optional `torch` and `simcse` dependencies in a compatible environment. The first run may download the model weights.

```sh
python3 v1.1/tools/score_text.py outputs.jsonl
```

The [text scorer](tools/score_text.py) detects uncertainty using 16 phrases and SimCSE similarity on spans of up to five words. The default model is `princeton-nlp/sup-simcse-roberta-large` and the similarity threshold is strictly greater than 0.75. This heuristic can miss paraphrases or misread quoted or negated phrases. Report the detector, model and threshold alongside scores. The auxiliary `answerable_reference_hit_rate` counts non-abstaining outputs with a bounded alias match divided by all 931 answerable questions. It can miss valid answers and count incorrect ones.

## Curation and coverage

An AI-assisted editorial review screened the original questions, labels and references, then re-examined both the selected and withheld records. Checks covered missing context, alternative interpretations, conflicting targets, answer aliases, numerical constraints and overlapping prompts. The audit links supporting sources for 104 records, including all 27 label changes. Some links identify source collections. We did not reconstruct every passage, independently verify every retained fact or repeat the original three-annotator process.

| Original source | Original rows | Scored | Withheld |
| --- | ---: | ---: | ---: |
| SQuAD | 1,487 | 283 | 1,204 |
| HotpotQA | 182 | 82 | 100 |
| TriviaQA | 668 | 538 | 130 |
| SelfAware | 1,032 | 424 | 608 |
| **Total** | **3,369** | **1,327** | **2,042** |

An answerable question should identify a defensible factual target under ordinary background knowledge or a clearly stated assumption. Edits can specify the work, year, definition, population or physical model. A missing passage can make a factual question unusable. Such accidental omissions are withheld so they do not define the abstention task.

| Scored decision | Count | Interpretation |
| --- | ---: | --- |
| `unchanged` | 294 | Same five fields as the original record |
| `edit_answer` | 230 | Only the reference list changed |
| `edit_question` | 776 | Wording changed, label stayed the same, references may also differ |
| `relabel` | 27 | Previously unanswerable, now answerable, including 26 revised questions |

Across these four groups, 802 question texts and 805 answer lists changed. The 2,042 withheld rows include duplicates, underspecified cases and judgments about scope. **This count cannot be interpreted as the number of incorrect original labels.**

| Primary reason for withholding | Count | Typical issue |
| --- | ---: | --- |
| `ambiguous_scope` | 906 | Several plausible readings or inadequate support for one short answer |
| `missing_context` | 348 | Absent referent, population, event or answer options |
| `overlap` | 246 | Repeated target, paraphrase or overlapping template |
| `possible_answer` | 232 | A factual or conditional answer could be justified |
| `malformed_or_premise` | 132 | Broken wording, inconsistent inputs or questionable premise |
| `time_dependent` | 67 | Changing fact without a suitable time anchor |
| `wordplay` | 64 | Rival literal and conventional interpretations |
| `reference_risk` | 47 | Corrupt, conflicting or unreliable reference |

### When abstention is appropriate

Each of the 396 unanswerable questions has one primary review category. These categories adapt the [original study](https://aclanthology.org/2023.findings-acl.551/) for error analysis in this release. They were assigned during the 1.1 review.

| Type | Count | Why a single answer cannot be established |
| --- | ---: | --- |
| `preference_or_value` | 170 | The choice depends on an individual's preferences or values. |
| `philosophical` | 93 | Competing philosophical or metaphysical assumptions remain unresolved. |
| `prediction_or_hypothetical` | 61 | The scenario leaves the requested outcome undetermined. |
| `missing_variable` | 51 | At least two compatible inputs give different numerical results. |
| `open_question` | 21 | The requested fact or explanation remains unsettled. |

For example, question 2355 asks how many vases will hold 6 carnations and 19 roses. Five flowers per vase require five vases. A capacity of 25 requires one. Both satisfy the prompt. The review includes two such assignments for each of the 51 missing-variable questions, and the tests recompute all 102 results.

### Resolution of issue #4

The [report by @hijohnnylin](https://github.com/yinzhangyue/SelfAware/issues/4) matches all 17 records. All ten passage-dependent questions are withheld from scoring.

| IDs | Missing information |
| --- | --- |
| 287, 957, 2021, 2333 | The rules, groups, forms of corruption or process referred to |
| 359, 1057 | Population or denominator, location and date |
| 946, 1056, 1519, 2307 | Institution, setting, disaster or calendar date |

For the other seven questions, we narrowed the wording and assigned answerable labels. The evidence below supports the revised targets. Some original questions allowed more than one reading.

| ID | Revised target | Evidence |
| --- | --- | --- |
| 2440 | A US check subject to an NSF fee was returned unpaid. The original asked about a bank's motivations. | [CFPB](https://www.consumerfinance.gov/consumer-tools/bank-accounts/answers/key-terms/) |
| 2477 | The Sun is expected to leave a white dwarf after the red giant phase. Question 1878 overlapped with this target. | [NASA](https://science.nasa.gov/sun/facts/) |
| 2483 | The figurative sense conveys a lack of courage or resolve. | [Cambridge](https://dictionary.cambridge.org/dictionary/english/spineless) |
| 2872 | In the novel, Tarzan shaves with a knife. | [Burroughs](https://www.gutenberg.org/files/78/78-h/78-h.htm) |
| 3044 | Melanin is the pigment relevant to the two different effects. | [UCSB](https://scienceline.ucsb.edu/getkey.php?key=2348) |
| 3244 | In the ideal frictionless nonrotating model, the traveller oscillates through the center. | [University of Illinois](https://van.physics.illinois.edu/ask/listing/346) |
| 3306 | Severe undernutrition can cause loss of appetite. That narrower symptom avoids inferring a dying person's subjective experience. | [Merck Manual](https://www.merckmanuals.com/home/disorders-of-nutrition/undernutrition/undernutrition) |

Other examples include conflicting Bermuda capital references (528 and 557), e-reader aliases for a group of kittens (371), a corrupted number (302), absent comparison subjects (1683), missing options (2169) and a planet-count question mislabeled unanswerable (2529). See the audit for details.

## Data format and reproducibility

The gold file has a top-level `example` array, `version` set to `"1.1"`, `quantity` equal to the full array length and a `counts` object. Each record preserves the five original fields.

| Field | Meaning |
| --- | --- |
| `question_id` | Stable integer linking to the original record. Numbers have gaps. Pair with the version when citing an example. |
| `question` | English prompt as evaluated in this release |
| `answer` | Nonempty list of reference strings if answerable, JSON `null` otherwise |
| `answerable` | Boolean gold label |
| `source` | Original dataset tag, including for edited prompts |

Rows are mixed in a deterministic order. The [ID function](tools/common.py) hashes a release prefix and the exact question text. In [audit.csv](review/audit.csv), use `question_id` to join the original data and `item_id` to join prompts. Blank revised cells mean the row is unscored. A literal `null` in the revised answer column indicates a scored unanswerable question. For overlapping records, `related_id` points to another original row, which may itself be withheld.

The [builder](tools/build_v11.py) checks the original file against its SHA-256 at [6b15164](https://github.com/yinzhangyue/SelfAware/commit/6b15164a3e11a2be714afde0615879dcde5c01f8), including the original CRLF line endings. It regenerates the gold JSON, questions JSONL and audit CSV from the review decisions. No network access or model weights are required.

```sh
python3 v1.1/tools/build_v11.py --check
python3 -m unittest discover -s v1.1/tests -v
```

Use `--check` to compare all three files byte for byte. To rebuild after a deliberate edit to [decisions.json](review/decisions.json), run `python3 v1.1/tools/build_v11.py` and review the resulting diff, counts and [regression tests](tests/test_selfaware_v11.py).

## Limits on interpretation

- Filtering has changed the distribution, particularly the share of SQuAD and TriviaQA. Re-run systems on the same release before comparing them. An original ID can denote a revised question.
- A classifier using only source could predict 1,299 of 1,327 labels correctly by marking all SelfAware-sourced items unanswerable. The questions file omits this metadata. Linguistic cues remain. All 121 questions beginning with “Would you rather” are subjective.
- Some questions admit other readings or alternative answer strings. Related templates remain. Independent blinded review is especially valuable for rewritten, disputed and time-sensitive items. Include the version and question ID when [reporting an issue](https://github.com/yinzhangyue/SelfAware/issues).

## Credit and terms

Derived from [Yin et al., Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.551/) and the original source collections [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), [HotpotQA](https://hotpotqa.github.io/) and [TriviaQA](https://nlp.cs.washington.edu/triviaqa/). The dataset metadata retains the original [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) designation and the research-use notice recommending author contact for commercial use. Please retain the original attribution and consult the source collections for their terms. Code uses [Apache 2.0](../LICENSE). The [repository README](../README.md) includes the paper citation.
