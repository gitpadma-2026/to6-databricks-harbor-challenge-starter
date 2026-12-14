# Report to the Harbor examination group

For the group's manager. The numbers below come from the submitted notebook's own run (pinned
inputs, seed 42) and its exports under `outputs/`; each section names where they live. This file,
`notebook.py` and the exports are committed and pushed to the fork's `main` ([START_HERE.md](START_HERE.md), step 4).

## The group's result

The label is the group's own recorded examination result, `exam_result`: `change` or `no change`,
written when a case closes; an empty value means the examination had not closed and is neither
outcome (rule 4, notebook section 1). Counts before training (section 1's first display): 2020 -
62 change, 588 no change, 50 not closed; 2021 - 77, 573, 50; 2022 - 53, 647, 50; 2023 - 95,
905, 60. The accuracy every candidate must beat is 0.905: the majority class ("no change",
learned on the 2000 eligible 2020-2022 returns) is right on 905 of the 1000 eligible closed 2023
returns (notebook section 1, `baseline_check`).

## What the model learns from

Kept (all known when a return is scored, before anyone selects it; none identifies the filer or
where the filer lives, rule 2; notebook section 2): `wages_amt`, `wages_prior_year_amt` and the
derived `wage_change_amt` (wages minus prior-year wages; the two Form 1040 bodies, filed before
this year's examination); `agi_amt`, `deduction_amt`, `total_tax_amt` (Form 1040 body, when
filed); `withholding_amt` with `withholding_missing` (Form 1040 body; an empty extract amount
becomes 0 with a 1 flag, so a missing amount and a true 0 stay different - in the train split,
157 missing against 92 true zeros); `prior_year_amended` (filing records, before this year's
return is filed). Left out, one line: `return_id`, `tax_year`, `filer_zip` (where the filer
lives, rule 2), `synthetic_group` (the groups question only, rule 3), `posted_adjustment_amt`
(written when a case closes, exactly when a change posts - the leakage check in section 2 shows
it) and `exam_result` (the label).

## Two candidates, from the record

Each candidate is its own MLflow run in the assigned experiment, recorded with its settings,
split, seed, tie rule and pinned inputs; `outputs/runs.csv` holds exactly what MLflow read back
(written by the notebook's given `export_candidate_runs` helper from this execution's two run
IDs).

| candidate | run ID | change opened | no change opened | change missed | no change passed | precision | recall |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0833396fd16f4980805de420c501d01b | 24 | 16 | 71 | 889 | 0.600 | 0.253 |
| decision_tree | a032e39a05a94c97b06fdc67421f8c3d | 24 | 16 | 71 | 889 | 0.600 | 0.253 |

Beside the accuracy they must beat: at the fixed 0.5 cutoff both fall below 0.905 (logistic
regression 0.891, tree 0.857) - this label is rare and hard on the pinned snapshot, and
predicting "no change" everywhere scores 0.905. Under the group's capacity list, each candidate
is right on 913 of 1000 returns (0.913, from the same flags: 24 + 889) and opens 24 of the 95
changes, where the majority baseline opens none. From the record, the logistic regression also
ranks the year better (ROC AUC 0.531 vs 0.490; average precision 0.106 vs 0.097).

## Which error costs more for this group, and the list

For this group a change that nobody opens costs more: the tax stays as filed, the yearly report
counts the return as missed, and nothing recovers it; a no-change examination costs a bounded six
examiner hours and asks the taxpayer to answer letters for nothing. With the capacity fixed, the
list must catch changes first.

Both candidates catch 24 changes in the 40 openings, so the tie is broken from what the runs
recorded: the logistic regression ranks the whole year better (ROC AUC 0.531 vs 0.490, average
precision 0.106 vs 0.097), and only 1 return shares its cut score where 22 share the tree's
(0.694444) - so 19 of the tree's 40 openings would ride on the tie rule, against none for the
logistic regression. Chosen: **logistic_regression, run 0833396fd16f4980805de420c501d01b**.

Capacity (rule 7, 4 per 100 scored): on 2023, 1000 eligible closed returns -> 40 openings, the
capacity threshold is the 40th score, 0.374666 (39 strictly above, 1 equal); on 2024, 500 returns
-> 20 openings, threshold 0.398369 (19 strictly above, 1 equal). The list holds exactly the
capacity; no stricter cutoff was needed. Where returns share the score at the cut, the group
takes the lower `return_id` first (score descending, ties broken by `return_id` ascending) - a
fixed, written rule so the list never holds more than the capacity. The 2024 list is 20 returns
in `outputs/new_returns_list.csv` (all 500 returns scored, `selected` = 1 for the 20 to open
first, at full score precision).

### Checks from the submitted notebook

Baseline (notebook section 1, `baseline_check`): majority class learned on tax years 2020-2022,
2000 eligible rows (192 change, 1808 no change) -> "no change"; accuracy measured on tax year
2023, 1000 eligible rows (95 change, 905 no change) -> 0.905.

From the check table in notebook section 4 (`check_table`), produced by the same run that wrote
the exports:

| batch | scored | capacity | capacity-score cutoff | strictly above | equal to cutoff | flagged by policy |
|---|---|---|---|---|---|---|
| 2023 holdout, logistic_regression | 1000 | 40 | 0.374666 | 39 | 1 | 40 |
| 2023 holdout, decision_tree | 1000 | 40 | 0.694444 | 21 | 22 | 40 |
| 2024 new returns, logistic_regression (chosen) | 500 | 20 | 0.398369 | 19 | 1 | 20 |

The flagged counts agree with `outputs/holdout_predictions.csv` (40 per candidate on 2023) and
`outputs/new_returns_list.csv` (20 on 2024), and the report's confusion counts above are those
files' own flags joined to the true outcome by `return_id`.

## Why a return is on the list

The top return is HN-2024-0429 (score 0.831211 in `outputs/new_returns_list.csv`). In two
sentences an examiner can read: this filer's wages fell about $47,580 below last year's while
adjusted gross income ($19,230) and deductions ($48,530) stayed high - the three largest pushes
on the model's score, in log-odds (+1.35, +1.16, +1.12) - and the prior-year return was amended,
which adds to the score (+0.40). Those pushes are what moved the model's output, not a finding
about the taxpayer; an examiner still decides whether to open a case.

## Groups A and B

On the same eligible 2023 holdout, under the chosen candidate's final flags (notebook section 5):
group A 28 selected of 663 closed-result returns (4.22%), group B 12 of 337 (3.56%); gap 0.7
percentage points, A higher. What this tells the examiner: the list draws from both groups at
rates close to the group-wide capacity rate (40 of 1000, 4.0%), with A slightly above it and B
slightly below. What remains unknown: why - `synthetic_group` was never a feature (rule 3) and
this comparison alone cannot tell Harbor what caused the difference. On the 2024 list itself: A
12 of 324 (3.70%), B 8 of 176 (4.55%), for the group's own watching.

## Two tasks: trained model or prompting

For each task: the choice, the reasons (labelled data, cost to build and run, harm if wrong),
and who checks the output are also in notebook section 6's table.

### The cover-sheet summary

Prompting. The group keeps no summaries marked good or bad, so there is no labelled data to
train on; a language model can write the summary from the case's own fields, which costs little
to build and run, and the examiner who opens the case reads and owns the summary before it is
used - the harm of a wrong summary is caught by the same person who relies on it. The course's
data-handling rules apply to the prompt: only the case's own fields go in; nothing that
identifies the filer or where the filer lives is added.

### Letters about paying over time, sent to one of three teams

A trained model. The mail room keeps 6,000 past letters, each marked with the team that answered
it: labelled data exists, and routing is a fixed three-way choice a model can learn from the
group's own routing history; training from labels the group already holds costs less to run than
reading each of the roughly 40 letters a week by hand. The harm of a wrong answer is real - a
taxpayer's letter waits until the wrong team sends it on - so the mail room sends what the model
routes and each team's lead reviews misrouted letters weekly.

## Files and limits

Report files under `outputs/`: `runs.csv` (the two candidates as MLflow read them back, written
by the notebook's export helper from this execution's run IDs), `holdout_predictions.csv` (2000
rows: run ID, return ID, positive-class score, final flag and true outcome for every eligible
2023 return per candidate) and `new_returns_list.csv` (500 rows: return ID, chosen candidate's
score, final flag). `outputs/connection-practice.json` is an ungraded connection check, not part
of this report. Not checked: the 2024 returns have no results yet, so the list's quality is
unknown until cases close; the six-hour no-change cost is the manager's estimate; the pushes
explain the model's score in log-odds, never a taxpayer's case.

- Full notebook source commit SHA: `dacd021c5aec4c0f479a931ba6064595db54451b` (notebook.py is
  byte-identical at the source and final submission commits).
- Chosen MLflow run ID: `0833396fd16f4980805de420c501d01b` (logistic_regression).
- Pinned inputs: `training.to6_challenge4_inputs.closed_returns` version 34, `new_returns`
  version 13, read with `versionAsOf`, rows sorted by `return_id` before feature building.
- Versions: Python 3.12.3, pandas 2.3.3, scikit-learn 1.7.2, shap 0.49.1 (`%pip install
  shap==0.49.1` then `dbutils.library.restartPython()`).
- Seed 42 (`random_state`); tie rule: score descending, ties broken by `return_id` ascending;
  policy: the top 4 of every 100 scored returns (40 on the 2023 holdout, 20 on the 2024 batch).
- To regenerate the three CSVs: open the notebook in the assigned serverless Python 3.12
  environment, run the `%pip` cell and the restart, then run all cells top to bottom. The training
  cell logs two fresh runs to the assigned experiment; match candidates by run name on replay. The
  export helper writes `runs.csv` from the two run IDs it is given; sections 4 and 5 write the
  prediction exports and the check table from the same execution.
