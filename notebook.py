# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")
else:
    print(f"Python version OK: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# DBTITLE 1,Connection check: row count (ungraded)
# MAGIC %sql
# MAGIC -- Ungraded connection check (START_HERE.md step 2): expect 500
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

# DBTITLE 1,Connection check: practice file (ungraded)
from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)
print((task_root / "outputs/connection-practice.json").read_text())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# 1. Know the group's result: pinned inputs, label counts, majority baseline
import numpy as np
import pandas as pd

CLOSED_VERSION = 34   # Delta version of closed_returns used for this run (DESCRIBE HISTORY)
NEW_VERSION = 13      # Delta version of new_returns used for this run
SEED = 42
TRAIN_YEARS, HOLDOUT_YEAR, NEW_YEAR = [2020, 2021, 2022], 2023, 2024

closed_pd = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
             .toPandas().sort_values("return_id").reset_index(drop=True))
new_pd = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
          .toPandas().sort_values("return_id").reset_index(drop=True))
assert closed_pd["return_id"].is_unique and new_pd["return_id"].is_unique
assert set(new_pd["tax_year"]) == {NEW_YEAR} and len(new_pd) == 500

# Rule 4: the label is a closed examination's result; an empty exam_result is neither outcome.
print("exam_result values by tax year, before training (empty = not closed):")
display(closed_pd.assign(exam_result=closed_pd["exam_result"].fillna("(empty, not closed)"))
        .pivot_table(index="tax_year", columns="exam_result", values="return_id", aggfunc="count", fill_value=0))

eligible = closed_pd[closed_pd["exam_result"].isin(["change", "no change"])].copy()
eligible["y"] = (eligible["exam_result"] == "change").astype(int)
train_df = eligible[eligible["tax_year"].isin(TRAIN_YEARS)].reset_index(drop=True)
hold_df = eligible[eligible["tax_year"] == HOLDOUT_YEAR].reset_index(drop=True)

# Majority baseline: class learned on 2020-2022 eligible rows, accuracy measured on 2023 eligible rows.
majority_class = int(train_df["y"].mode()[0])
baseline_accuracy = float((hold_df["y"] == majority_class).mean())
baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": len(train_df),
     "change": int(train_df["y"].sum()), "no_change": int((1 - train_df["y"]).sum()),
     "value": "change" if majority_class else "no change"},
    {"step": "measure baseline accuracy", "tax_years": "2023", "eligible_rows": len(hold_df),
     "change": int(hold_df["y"].sum()), "no_change": int((1 - hold_df["y"]).sum()),
     "value": round(baseline_accuracy, 4)},
])
display(baseline_check)
print(f"Every candidate must beat accuracy {baseline_accuracy:.3f} on the {len(hold_df)} closed 2023 returns.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# 2. Choose what the model may learn from (rules 1-3)
# Kept, all known when a new return is scored (filed return or filing records before filing):
#   wages_amt, agi_amt, deduction_amt, total_tax_amt  - Form 1040 body, when filed
#   wages_prior_year_amt                             - previous year's Form 1040, before this filing
#   wage_change_amt = wages_amt - wages_prior_year_amt (derived from the two above)
#   withholding_amt (empty -> 0) + withholding_missing (1 where the extract holds no amount),
#     so a missing amount and a true 0 stay different
#   prior_year_amended                               - filing records, before this year's return
# Left out: return_id, tax_year, filer_zip, synthetic_group, posted_adjustment_amt, exam_result.
FEATURES = ["wages_amt", "wages_prior_year_amt", "wage_change_amt", "agi_amt", "deduction_amt",
            "total_tax_amt", "withholding_amt", "withholding_missing", "prior_year_amended"]
EXCLUDED = ["return_id", "tax_year", "filer_zip", "synthetic_group", "posted_adjustment_amt", "exam_result"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt"]:
        out[c] = df[c].astype(float)
    out["wage_change_amt"] = out["wages_amt"] - out["wages_prior_year_amt"]
    out["withholding_missing"] = df["withholding_amt"].isna().astype(int)
    out["withholding_amt"] = df["withholding_amt"].fillna(0.0).astype(float)
    out["prior_year_amended"] = df["prior_year_amended"].astype(int)
    return out[FEATURES]


X_train, y_train = make_features(train_df), train_df["y"].to_numpy()
X_hold, y_hold = make_features(hold_df), hold_df["y"].to_numpy()
X_new = make_features(new_pd)
assert not set(FEATURES) & set(EXCLUDED)
assert not X_train.isna().any().any() and not X_hold.isna().any().any() and not X_new.isna().any().any()

# Leakage check: posted_adjustment_amt is written when a case closes and is nonzero exactly for "change".
print(pd.crosstab(eligible["exam_result"], eligible["posted_adjustment_amt"] != 0,
                  colnames=["posted_adjustment_amt != 0"]))
print("Missing vs true-zero withholding (train):",
      {"missing": int(X_train["withholding_missing"].sum()),
       "true_zero": int(((X_train["withholding_amt"] == 0) & (X_train["withholding_missing"] == 0)).sum())})
print("Shapes:", X_train.shape, X_hold.shape, X_new.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# 3. Train and record two candidates (outcome 3, rules 5 and 6).
# Both learn only from the 2020-2022 eligible rows (X_train, y_train); every fitted step sits inside
# the pipeline, so the 2023 holdout never fits anything (rule 5). Each candidate is its own MLflow
# run. The final policy for every candidate is the group's capacity (rule 7): flag the top 4 of
# every 100 scored returns, ties broken by return_id ascending.
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

CAPACITY_PER_100 = 4  # rule 7: the group can open 4 of every 100 scored returns
TIE_RULE = "score descending, ties broken by return_id ascending"

def order_and_flag(df, score, capacity):
    """Order by score (highest first), break ties by return_id ascending, flag the top `capacity`.
    The list never holds more returns than the capacity."""
    ordered = (df.assign(change_score=np.asarray(score, dtype=float))
                 .sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort")
                 .reset_index(drop=True))
    selected = np.zeros(len(ordered), dtype=int)
    selected[:capacity] = 1
    return ordered.assign(selected=selected)

hold_capacity = len(hold_df) * CAPACITY_PER_100 // 100  # 1000 closed 2023 returns -> 40 openings

candidates = {
    "logistic_regression": (
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        {"model_type": "logistic_regression", "scaler": "standard", "max_iter": 1000}),
    "decision_tree": (
        lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED),
        {"model_type": "decision_tree", "max_depth": 4, "min_samples_leaf": 20}),
}

mlflow.set_experiment(EXPERIMENT)
CANDIDATES = {}
rows = []
for name, (make_model, settings) in candidates.items():
    model = make_model()
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        score = model.predict_proba(X_hold)[:, 1]
        flagged = order_and_flag(hold_df, score, hold_capacity)
        actual, picked = flagged["y"].to_numpy(), flagged["selected"].to_numpy()
        tp = int(((picked == 1) & (actual == 1)).sum())  # change, opened
        fp = int(((picked == 1) & (actual == 0)).sum())  # no change, opened anyway
        fn = int(((picked == 0) & (actual == 1)).sum())  # change, missed
        tn = int(((picked == 0) & (actual == 0)).sum())  # no change, passed over
        metrics = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                   "holdout_accuracy_at_0_5": accuracy_score(actual, (score >= 0.5).astype(int)),
                   "holdout_roc_auc": roc_auc_score(actual, score),
                   "holdout_average_precision": average_precision_score(actual, score),
                   "baseline_accuracy": float(baseline_accuracy)}
        mlflow.log_params({**settings, "features": ",".join(FEATURES),
                           "train_split": f"tax_years 2020-2022, eligible rows ({len(train_df)})",
                           "holdout_split": f"tax_year 2023, eligible rows ({len(hold_df)})",
                           "policy": f"top {hold_capacity} of {len(hold_df)} by score",
                           "tie_rule": TIE_RULE, "seed": SEED,
                           "closed_returns_version": CLOSED_VERSION, "new_returns_version": NEW_VERSION})
        mlflow.log_metrics(metrics)
        CANDIDATES[name] = {"run_id": run.info.run_id, "model": model, "holdout": flagged}
        rows.append({"candidate": name, "run_id": run.info.run_id,
                     "change_opened": tp, "no_change_opened": fp, "change_missed": fn,
                     "no_change_passed": tn, "precision": round(metrics["precision"], 3),
                     "recall": round(metrics["recall"], 3),
                     "roc_auc": round(metrics["holdout_roc_auc"], 3),
                     "average_precision": round(metrics["holdout_average_precision"], 3)})
candidate_table = pd.DataFrame(rows)
display(candidate_table)
print(f"Every candidate must beat accuracy {baseline_accuracy:.3f} (majority class learned on "
      f"2020-2022, measured on the {len(hold_df)} closed 2023 returns).")

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# 4. Set the group's list (outcome 4, rule 7).
# Which error costs more for this group: a change that nobody opens. The tax then stays as filed,
# the yearly report counts the return as missed, and nothing recovers it; a no-change examination
# costs a bounded six examiner hours and asks the taxpayer to answer letters for nothing. With
# the capacity fixed, the list must catch changes first: choose the candidate that finds more
# changes in the openings the group has, not the one that merely wastes fewer of them.
import pandas as pd

# Export this execution's two runs exactly as MLflow recorded them (given helper above).
_run_ids = [c["run_id"] for c in CANDIDATES.values()]
export_candidate_runs(_run_ids[0], _run_ids[1])
print(f"Wrote outputs/runs.csv for runs {_run_ids[0]}, {_run_ids[1]}.")

# Holdout predictions, from the arrays used to evaluate each candidate: one row per eligible
# 2023 return per candidate.
holdout_predictions = pd.concat([
    c["holdout"].assign(run_id=c["run_id"], actual_change=c["holdout"]["y"])
                [["run_id", "return_id", "change_score", "selected", "actual_change"]]
    for c in CANDIDATES.values()], ignore_index=True)
OUTPUTS.mkdir(exist_ok=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False)
print(f"Wrote outputs/holdout_predictions.csv: {len(holdout_predictions)} rows "
      f"({len(CANDIDATES)} candidates x {len(hold_df)} eligible 2023 returns).")

# Choose by the sentence above: the candidate that catches more changes in the 40 openings. They
# tie there, so the tie is broken from what the runs recorded: the candidate that ranks the whole
# year better (ROC AUC, average precision) and whose cut score fewer returns share, so fewer of
# the group's openings ride on the tie rule.
cutoffs = {name: float(c["holdout"].iloc[hold_capacity - 1]["change_score"]) for name, c in CANDIDATES.items()}
CHOSEN = (candidate_table
          .sort_values(["change_opened", "recall", "average_precision"], ascending=False)
          .iloc[0]["candidate"])
chosen = CANDIDATES[CHOSEN]
HOLD_CUTOFF = cutoffs[CHOSEN]

# The group's list from 2024: 500 scored returns -> 20 openings, same candidate and tie rule.
new_capacity = len(X_new) * CAPACITY_PER_100 // 100
new_scores = chosen["model"].predict_proba(X_new)[:, 1]
new_flagged = order_and_flag(new_pd, new_scores, new_capacity)
NEW_CUTOFF = float(new_flagged.iloc[new_capacity - 1]["change_score"])
new_list = new_flagged[["return_id", "change_score", "selected"]].reset_index(drop=True)
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False)
print(f"Wrote outputs/new_returns_list.csv: {len(new_list)} returns, "
      f"{int(new_list['selected'].sum())} on the list.")

# Check table for the report, from this run's own flags: batch, capacity-score cutoff, strictly
# above, equal, flagged - each candidate on 2023 and the chosen candidate on 2024.
def cutoff_row(label, flagged, capacity, cutoff):
    scores = flagged["change_score"]
    return {"batch": label, "scored": len(flagged), "capacity": capacity,
            "capacity_score_cutoff": round(cutoff, 6),
            "strictly_above_cutoff": int((scores > cutoff).sum()),
            "equal_to_cutoff": int((scores == cutoff).sum()),
            "flagged_by_policy": int(flagged["selected"].sum())}

check_table = pd.DataFrame(
    [cutoff_row(f"2023 holdout, {name}", c["holdout"], hold_capacity, cutoffs[name])
     for name, c in CANDIDATES.items()] +
    [cutoff_row(f"2024 new returns, {CHOSEN}", new_flagged, new_capacity, NEW_CUTOFF)])
display(check_table)
print(f"Chosen candidate: {CHOSEN} (run {chosen['run_id']}). 2023 capacity cutoff {HOLD_CUTOFF:.6f} "
      f"(score of the {hold_capacity}th return); 2024 capacity cutoff {NEW_CUTOFF:.6f}. "
      f"Tie rule: {TIE_RULE}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# 5. Make the list defensible (outcome 5, rules 3 and 8).
# The top of the 2024 list: what moved its score. Rule 8: a push is evidence of what moved the
# score, never a finding about a taxpayer.
top_id = new_flagged.iloc[0]["return_id"]
top_pos = int(new_pd.index[new_pd["return_id"] == top_id][0])
X_top = X_new.iloc[[top_pos]]
top_pushes = pushes(chosen["model"], X_train, X_top)
display(top_pushes)
print(f"Top 2024 return {top_id}, score {new_flagged.iloc[0]['change_score']:.4f}.")

# Groups A and B (outcome 5, the challenge's guide): synthetic_group was never a feature (rule 3),
# so the shares come from the return amounts alone. Rates on the same eligible 2023 holdout the
# list was judged on; the comparison alone cannot tell Harbor what caused a difference.
groups = (chosen["holdout"].groupby("synthetic_group")
          .agg(eligible_closed=("return_id", "count"), selected=("selected", "sum")).reset_index())
groups["rate"] = (groups["selected"] / groups["eligible_closed"]).round(4)
gap_pp = round((groups["rate"].max() - groups["rate"].min()) * 100, 1)
display(groups)
print(f"Gap between the groups' rates: {gap_pp} percentage points. A result that needs a reason "
      f"the group supplies: nothing in the model knows a return's group.")

# Groups A and B on the 2024 list itself, for the group's own watching.
new_groups = (new_flagged.groupby("synthetic_group")
              .agg(total_2024=("return_id", "count"), selected=("selected", "sum")).reset_index())
new_groups["rate"] = (new_groups["selected"] / new_groups["total_2024"]).round(4)
display(new_groups)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# 6. Two tasks: trained model or prompting (outcome 6). The reasons in full are in SUBMISSION.md.
import pandas as pd
choices = pd.DataFrame([
    ("Cover-sheet summary", "prompting",
     "the group keeps no summaries marked good or bad, so there is nothing to train on; a language model "
     "can write the summary from the case's own fields, cheaply, and the examiner who opens the case "
     "reads and owns it before it is used",
     "the examiner who opens the case; the group's manager spot-checks"),
    ("Letters about paying over time", "trained model",
     "the mail room keeps 6,000 past letters, each marked with the team that answered it: labelled data "
     "exists, and routing is a fixed three-way choice a model can learn from the group's own routing "
     "history; a wrong team makes a taxpayer's letter wait",
     "the mail room sends what the model routes; each team's lead reviews misrouted letters weekly"),
], columns=["task", "choice", "reason (labelled data, cost, harm)", "who checks the output"])
display(choices)
