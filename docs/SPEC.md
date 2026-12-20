# homebelief: spec v1 (one-night run)

## 0. What we test

A robot remembers where household objects are. People move things while it is away.
Existing predictors (EvolvingNav and others) keep **one belief per object**: they predict the
target's current place from the target's own history and the clock.

Our claim: keep **one belief per home**. What the robot sees *now* about other objects tells it
what happened today (an event: breakfast was made, the table was cleared), and that tells it
where the unseen target went.

The one-night run produces three things:

1. **Job 1 (small models):** on HOMER+, compare SELF vs HOME vs +ACT (oracle) under partial observation.
2. **Job 2 (LLMs):** same comparison with an open LLM, zero-shot and LoRA fine-tuned.
3. **Job 3 (stretch):** a large corpus of LLM-imagined homes for later pretraining.

Everything must run unattended on one node with 8 large GPUs, submitted by someone who did
not write the code. So: no interactive steps, incremental outputs, a time budget per job,
and a `--smoke` mode for every entry point.

## 1. Data: HOMER+

Source: `https://github.com/Maithili/HOMER_PLUS` (MIT), commit `7b368b3`. Downloaded by
`scripts/get_data.sh` into `data/raw/HOMER_PLUS` (7.4 GB unpacked).

Layout: `Household{A,B,C}/routines_{train,test}/NNN.json`, 65 train days and 10 test days per
household. One file is one day:

- `times`: list of T floats, minutes from midnight (starts at 360).
- `graphs`: list of T scene graphs. `nodes`: `{id, class_name, category, ...}`; categories include
  `placable_objects`, `Furniture`, `Appliances`, `Props`, `Decor`, `Rooms`. `edges`:
  `{from_id, relation_type, to_id}` with `relation_type` in `INSIDE`, `ON`, `CLOSE`.
- `activities` (fine) and `activities_coarse`: T-1 labels, one per interval between snapshots.
  Coarse examples: `breakfast`, `brushing_teeth`, `wash_dishes_breakfast`, `None`.
- `Household*/scripts_*/NNN.txt`: the day's schedule header (`breakfast (08:05 - 08:48)`) and actions.

There is no character node and no HOLDS relation.

### 1.1 Preprocessing (`hb/data/homer_plus.py`)

For each household and split, write `data/processed/homer_plus/{A,B,C}/{train,test}.npz` and
`meta.json`.

- **Location of an object at a snapshot:** the node it is `ON` or `INSIDE`, ignoring rooms. If it
  has two such parents, use the rule of the dataset's own `process_data.py` (read it; if unclear,
  prefer `INSIDE` a non-room container over `ON`, and document the choice). If it has none, its
  location is the room it is `INSIDE`.
- **Objects:** nodes of category `placable_objects`. **Dynamic objects:** those whose location
  changes at least once in any train day of that household.
- **Location vocabulary:** every node that is ever a location of any object in that household
  (train and test), indexed `0..L-1`.
- Arrays per day: `times[T]`, `loc[T, O]` (int16), `act_coarse[T]`, `act_fine[T]` (int, with the
  label repeated for the last snapshot). `meta.json`: object names, location names and categories,
  activity names, the list of dynamic objects, each object's modal (usual) location over train days.
- Print and save statistics (`stats.json`): objects, dynamic objects, locations, moves per day,
  fraction of time each dynamic object is away from its usual location, and for each coarse
  activity the number of distinct objects moved during it (this is the "one event moves several
  objects" check).
- Must finish in a few minutes per household. Must not load a whole household into memory as
  Python dicts (one day at a time).

## 2. Robot model and queries (`hb/data/queries.py`)

The robot knows a household's habits only through training days (model weights or count tables).
On the query day:

- **Earlier visits:** `n_visits` uniform in {0,1,2,3}, at uniform random times in `[360, t_q)`.
  Each visit looks at a random subset of locations (each included with probability 0.3) and sees
  every object that is at those locations at that time.
- **Fresh glimpse at query time `t_q`:** each location included with probability `p`, with `p`
  drawn per query from {0.1, 0.25, 0.5}. The glimpse never includes the target's true location.
- `t_q` uniform in `[360, 1440)`.
- **Query types:** `any`: target uniform among dynamic objects. `missing`: target is a dynamic
  object whose true location differs from its usual location, and the usual location is forced
  into the glimpse (the robot sees it is not where it usually is). Training samples 50/50.
  Test sets are built separately per type.

A query is a plain dict (this is the shared interface, do not change field names):

```python
{
  "qid": "A-test-003-000123", "household": "A", "split": "test", "day": 3, "t_q": 512.4,
  "qtype": "any" | "missing", "p_glimpse": 0.25,
  "target": 17, "target_name": "mug",
  "truth": 42, "truth_name": "sink",
  "usual": 8, "usual_name": "cupboard",
  "candidates": [8, 42, 9, ...],          # see 2.1; letters A, B, C follow this order
  "truth_in_candidates": true,
  "visits": [                               # earlier visits first, the fresh glimpse last
    {"t": 400.0, "fresh": false, "locs": [3, 8, 9], "seen": [[17, 8], [5, 9]]},
    {"t": 512.4, "fresh": true,  "locs": [8, 12],  "seen": [[21, 12]]}
  ],                                        # "seen" = [object, location] pairs; anything not listed was not at "locs"
  "acts": [{"t0": 360.0, "t1": 370.0, "name": "wake_up"}, ...],   # oracle: coarse activity segments up to t_q
  "act_now": "breakfast",                  # oracle: coarse activity at t_q
  "last_seen": {"t": 400.0, "loc": 8} | null,                      # target's latest sighting today
  "flags": {"moved_from_usual": true, "moved_since_last_seen": true}
}
```

`iter_queries(household, split, qtype, n, seed, ...)` yields such dicts deterministically.
`dump_queries(...)` writes them as JSONL. Test sets: 10,000 `any` and 10,000 `missing` per
household, fixed seed, written once to `data/processed/homer_plus/{H}/queries_test_{qtype}.jsonl`.
A fixed LLM training set of 60,000 queries per household (50/50) goes to `queries_train.jsonl`.

### 2.1 Candidates (same for every method)

`candidates` = locations where this object was found at least once in the household's training
days, minus the glimpsed locations, sorted by training frequency, capped at 25. Every method is
scored on this list (probabilities renormalised over it). If the truth is not in the list the
query counts as wrong for every method; report coverage.

### 2.2 Conditions (what a model may read)

| Name | Reads |
|---|---|
| `SELF` | For every visit: its time, which locations were looked at, and whether and where the **target** was seen. Clock time. Household. |
| `HOME` | `SELF` plus every **other** object's sightings in every visit. |
| `SELF+ACT`, `HOME+ACT` | plus the oracle `acts` and `act_now`. Upper bounds. |
| `HOME+AUX` | `HOME` at test time. In training, an extra head predicts `act_now` and the multi-label set of activities done so far today. |

The only difference between `SELF` and `HOME` is information about other objects.

## 3. Job 1: small models (`hb/train_small.py`)

- **Baselines** (`hb/baselines.py`), all scored on the candidate list: `LastSeen` (target's latest
  sighting today, else usual), `ObjFreq` (training frequency), `TimeFreq` (training frequency in
  30-minute time-of-day bins, backing off to `ObjFreq`).
- **Model** (`hb/models/transformer.py`), one architecture for all conditions. Tokens:
  one per visited location (`loc` + time + fresh flag + "target seen here / not seen here"),
  one per other-object sighting under `HOME` (`object` + `loc` + time + fresh flag), one per
  activity segment under `+ACT`, and one query token (`target` + time of day + household).
  Transformer encoder, width 256, 4 layers, 4 heads, dropout 0.1. Output: scores over the
  candidate locations (pointer over location embeddings), cross-entropy on the truth.
  Under `SELF` this mirrors EvolvingNav's predictor (target-only history, time features, pointer).
- **Training:** queries sampled on the fly from training days (last 5 train days held out for
  validation and early stopping). AdamW 3e-4, batch 256, mixed precision, at most 30,000 steps.
- **Splits:** (a) within household (train days vs test days), one model per household;
  (b) leave-one-household-out (train on two, test on the third; objects and locations are
  embedded by class name so that they are shared across homes).
- **Grid:** conditions {SELF, HOME, SELF+ACT, HOME+ACT, HOME+AUX} x households {A,B,C} x seeds
  {0..4}, plus LOSO for {SELF, HOME, HOME+AUX} x 3 seeds.
- **Metrics** (`hb/metrics.py`): Top-1, MRR, NLL, on: all, `missing`, `moved_since_last_seen`,
  each `p_glimpse`, and `act_now != None`. 95% bootstrap CI over queries, mean and sd over seeds.
  For `HOME+AUX` also the accuracy of the inferred activity.
- **Outputs:** one JSON per run in `results/job1/runs/`, appended as soon as the run ends, and
  `results/job1/TABLE.md` rebuilt after every run. Runs already finished are skipped on restart.

## 4. Job 2: LLMs (`hb/llm/`)

- `text.py` renders a query as a prompt for a condition. The candidates are listed with letters
  A, B, C, ... in the order of `candidates`. The model answers with one letter.
- **Scoring:** one forward pass; read the next-token logits of the candidate letters after the
  chat template's generation prompt (thinking disabled if the template supports it). That gives a
  distribution over candidates, so Top-1, MRR and NLL are computed as for small models.
- `zeroshot.py`: for each model and condition, score the test sets. The prompt also gets a short
  habit summary from training counts (the target's most frequent places by time of day), so the
  zero-shot model has the same statistics as `TimeFreq`.
- `lora.py`: fine-tune with LoRA on `queries_train.jsonl` (loss on the answer letter only), one
  adapter per condition, then score the test sets. No habit summary (habits go into the weights).
  Also a LOSO run.
- Conditions: `SELF`, `HOME`, `HOME+ACT`.
- Outputs under `results/job2/`, written incrementally; resumable.

## 5. Job 3 (stretch): imagined homes (`hb/imagine/`)

An LLM writes, for each imagined home: rooms and furniture, residents, 15 to 25 daily activities
with typical time windows, and for each activity 1 to 3 script variants as ordered object moves
(`object: from -> to`). A validator checks the JSON against a schema (objects and places exist,
moves are consistent). A sampler (no LLM) turns a home into any number of simulated days in the
same array format as section 1.1. Output: `data/imagined/homes.jsonl` (valid homes only),
appended as generated, with a running count of valid and invalid homes in the log.

## 6. Rules for all jobs

- Every entry point has `--smoke`: tiny inputs, finishes in under 3 minutes on CPU. The LLM smoke
  uses `Qwen/Qwen3-0.6B`.
- Every job takes `--max-hours` and stops cleanly when the budget is used, keeping partial results.
- Every job writes results incrementally and skips finished work on restart.
- No job may need the internet at run time: data and models are fetched beforehand by
  `scripts/get_data.sh` and `scripts/prefetch_models.sh`.
- Paths come from `configs/tonight.env` (data root, results root, HF cache, GPU assignment).
- Dependencies: `torch`, `numpy`, `transformers`, `peft`, `accelerate`, `tqdm`. Nothing else
  without a strong reason. Code must work with transformers 4.57 and 5.x.
- `third_party/EvolvingNav/` is unmodified upstream code. Do not edit it.

## 6b. Pinned details (shared by all code)

- **Processed day arrays:** `{train,test}.npz` holds, for each day `d`, the keys
  `day{d:03d}_times` (float32 `[T]`), `day{d:03d}_loc` (int16 `[T, O]`),
  `day{d:03d}_act_coarse` (int16 `[T]`), `day{d:03d}_act_fine` (int16 `[T]`).
- **`meta.json` keys:** `objects` and `locations` (unique display names; a repeated class name
  gets `#2`, `#3`), `object_classes` and `location_classes` (raw class names, may repeat),
  `location_categories`, `activities_coarse`, `activities_fine`, `dynamic_objects` (object
  indices), `usual_location` (location index per object), `n_days` (`{"train": 65, "test": 10}`).
- **Uncovered queries:** if the truth is not in `candidates`, Top-1 = 0 and reciprocal rank = 0
  for every method; NLL is averaged over covered queries only; coverage is reported.
- **Speed:** small models train from pre-tensorised query sets (`hb/data/tensors.py`), built once
  per household and shared by all conditions. Conditions are masks applied at batch time.
- **Imagined homes** use the same processed format, one directory per home.

## 6d. Status at 18:25 (what tonight's code actually does)

- **Jobs 3 and 4 (imagined homes) are NOT in tonight's run.** They were dropped for lack of time
  before the code existed. GPUs 6 and 7 go to the job 2 queue instead. Sections 5 and the job 3/4
  parts of 6c describe a plan, not code.
- **A data check changed the evaluation.** On HOMER+ an object has 2.6 training locations on
  average and is at its usual place 92% of the time, so the most frequent candidate is right on 94%
  of `any` and 96% of `missing` queries. The informative question is whether an object has LEFT its
  usual place. A linear check (minutes of CPU, per-object logistic regression, AUC of "away from
  usual" on test days): clock only 0.89 to 0.93 in a known home and 0.60 to 0.76 in a home never
  seen; with other objects seen at p = 0.25 it is 0.95 to 0.96 (known home) and 0.81 to 0.86 (new
  home). Other objects also beat the oracle current activity (0.94 to 0.96 with the clock).
  Hence: a third query type `balanced` (pairs on the same object, half away and half at the usual
  place, the glimpse shows neither the truth nor the usual place), the metric `auc_away`, prompt
  modes `cold` (no habit line: a home whose schedule is unknown) and `habits`, and
  leave-one-household-out as a headline setting.

## 6c. A full night: queue order and extra runs (added 12/19, 18:10)

The node is ours for one night only, so the GPUs must never sit idle.

- **Queues.** `scripts/gpu_queue.py` runs a priority-ordered command list on a set of GPUs.
  `{HOURS_LEFT}` in a command becomes the hours left to the deadline when the command starts.
  With `--claim-dir`, several queues share one list: a GPU whose own job ends (job 1, job 4)
  starts another job 2 queue and takes the next unclaimed run.
- **Job 1 extras:** per-query probabilities saved for every run; a data-efficiency curve
  (`--train-days` 5, 10, 20, 40 for SELF and HOME).
- **Job 2 order:** zero-shot 8B; LoRA 8B within-household (one adapter per condition over A+B+C,
  90,000 examples); zero-shot 32B; LoRA 8B leave-one-household-out for SELF and HOME (habit line
  in the prompt in training and testing, because the held-out home's habits cannot be in the
  weights); LoRA 32B; zero-shot on more models (`ZS_MODELS_EXTRA`: Qwen3 14B, 4B, 1.7B, 0.6B and
  `microsoft/phi-4`) for a model-size curve; more seeds; a train-size curve.
- **Job 3:** two generation workers with their own shard files; one runs all night, the other for
  `JOB3_SHARE` of the night.
- **Job 4 (new): train on imagined homes, test on HOMER+.** When the second worker stops:
  sample days for the homes generated so far, build queries on them with the same query code,
  render prompts with the habit line, fine-tune `TRANSFER_MODEL` with LoRA under HOME and under
  SELF, and score both on the HOMER+ test sets (habit line on). No HOMER+ data is used for
  training. Compare with zero-shot (same prompt, no training) and with leave-one-household-out
  (trained on real HOMER+ homes).

## 7. Predictions written before any run

On `missing` queries at `p_glimpse = 0.25`, Top-1: `TimeFreq` 25 to 35, `SELF` 35 to 45,
`HOME` 55 to 70, `HOME+ACT` 70 to 85. On `any` queries everything is above 75 and the gaps are
small. If `HOME - SELF` is under 5 points on `missing`, the cross-object story does not hold on
the friendliest dataset we have. LLMs: zero-shot `SELF` is about `TimeFreq`; LoRA approaches the
small Transformer within a household and beats it by 5 to 15 points on the held-out household.

Added 12/19 18:15, before any run, for the extra runs:

- **Model-size curve (zero-shot):** `HOME - SELF` on `missing` grows with size: about 0 below 4B,
  3 to 8 points at 32B. If it is flat at every size, general knowledge alone does not give
  cross-object inference and it has to be learned.
- **Leave-one-household-out LoRA:** `HOME - SELF` keeps at least half of its within-household size.
- **Imagined homes to HOMER+ (job 4):** the chain runs end to end with odds of about one in two.
  If it runs: the adapter beats zero-shot with the same prompt by 3 to 10 points on `missing`
  under HOME, and stays below leave-one-household-out. Above leave-one-household-out would be a
  surprise worth a paper section; below zero-shot would mean the imagined homes teach the wrong
  habits.

Added 12/19 19:15, before any run, for group (i) at the end of the job 2 list: 63 runs that fill
the night if the first 51 finish early (see `scripts/job2_llm.sh`). All statements are about
`balanced` queries, the metric `auc_away` and the held-out home. One AUC point is 0.01.

- **One training home instead of two** (`lora8_one_*`, same number of training lines): under HOME,
  two homes beat one by at least 2 AUC points in at least 4 of the 6 (training home, test home)
  pairs; under SELF the difference stays within 2 points. Reason: a second home shows a second
  schedule, which pushes the model from the clock towards the other objects.
- **Smaller models fine-tuned** (`lora4`, `lora17`, `lora06`): `HOME - SELF` at 0.6B is at least
  half of `HOME - SELF` at 8B. Fine-tuning makes size matter much less than zero-shot does.
- **Less training data** (`lora8n20k`, `lora8n6k`): with 6,000 lines, `HOME - SELF` is still at
  least half of what it is with 60,000.
- **Three passes over the data** (`lora8ep3`): within 1.5 AUC points of one pass under HOME.
- **Seeds 3 and 4:** over the five seeds, the standard deviation of `auc_away` is under 1 point.

Note on the first paragraph of this section: its Top-1 numbers were written before the data check
of section 6d, which showed that the first candidate is right on about 95% of `any` and `missing`
queries. They no longer apply. The statements about `HOME - SELF` carry over to `balanced` and
`auc_away`.
