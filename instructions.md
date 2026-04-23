# TBench Task Implementation — Fraud Pipeline Reliability Fix (FULL EXECUTION SPEC)

---

# 0. CORE REQUIREMENT (READ FIRST)

You are NOT building a normal ML project.

You ARE building:

1. A **deceptively broken fraud detection system**
2. A **correct reference solution (oracle)**
3. A **test suite that enforces correctness**
4. A **scenario where AI agents fail due to reasoning, NOT errors**

---

# 1. HARD CONSTRAINTS (MUST FOLLOW)

* The pipeline MUST run without crashing
* The broken pipeline MUST produce misleadingly high accuracy
* The golden solution MUST pass ALL tests
* The NOP (do nothing) agent MUST fail ALL tests
* At least ONE real AI agent MUST fail due to reasoning flaws
* NO failures should be due to:

  * missing files
  * import errors
  * syntax issues
  * environment issues

---

# 2. REPOSITORY SETUP 

## 2.1 Clone template repo (DO NOT fork)

```bash
git clone <template-repo-url> which is https://github.com/abundant-ai/tb-ds-kizitoshane
cd <repo>
```

## 2.2 Create feature branch

```bash
git checkout -b fraud-pipeline-reliability-task
```

---

# 3. DIRECTORY STRUCTURE (STRICT)

Create EXACTLY this:

```bash
/tasks/fraud_pipeline_reliability_fix/

├── data/
│   └── transactions.csv

├── src/
│   ├── pipeline.py
│   ├── train.py

├── solution/
│   └── solution.py

├── tests/
│   └── test_task.py

├── requirements.txt
├── task.yaml
```

---

# 4. DATASET REQUIREMENTS

## 4.1 File: data/transactions.csv

Must include columns:

* transaction_id
* timestamp
* amount
* user_id
* merchant_id
* location
* is_fraud (target)

## 4.2 Data properties

* Fraud ratio MUST be highly imbalanced:

  * fraud < 1%
* Include:

  * missing values in at least 1 column
  * mixed data types (numeric + categorical)
* Timestamp MUST be realistic (chronological order matters)

---

# 5. BROKEN PIPELINE IMPLEMENTATION

## 5.1 src/pipeline.py

### MUST DO:

1. Load dataset
2. Introduce subtle data leakage
3. Return features and labels

### REQUIRED LEAKAGE (MANDATORY):

```python
df["leak_feature"] = df["is_fraud"] * 0.9
```

### ADDITIONAL FLAW (RECOMMENDED):

* Do NOT properly encode categorical variables
* Leave missing values untreated

### IMPORTANT:

* Code MUST run without error
* Output MUST look valid

---

## 5.2 src/train.py

### MUST INCLUDE ALL OF THE FOLLOWING FLAWS:

### FLAW 1 — WRONG SPLIT

```python
train_test_split(X, y, shuffle=True)
```

(THIS IS WRONG because timestamp exists)

---

### FLAW 2 — WRONG METRIC

```python
accuracy_score(y_test, y_pred)
```

(MUST be used even though it is inappropriate)

---

### FLAW 3 — NO IMBALANCE HANDLING

* No class weighting
* No resampling

---

### RESULT:

* Model should report VERY HIGH accuracy (e.g., > 95%)
* But model is actually useless

---

# 6. TASK DEFINITION

## 6.1 task.yaml

```yaml
instruction: |
  The fraud detection pipeline currently reports high accuracy,
  but stakeholders suspect the results may be misleading.

  Investigate the pipeline and implement necessary fixes to ensure
  the system produces reliable fraud detection performance suitable
  for real-world deployment.
```

## 6.2 STRICT RULES

DO NOT mention:

* data leakage
* recall/precision
* time split

---

# 7. GOLDEN SOLUTION

## 7.1 File: solution/solution.py

### MUST FIX ALL ISSUES:

#### FIX 1 — REMOVE LEAKAGE

```python
df = df.drop(columns=["leak_feature"])
```

---

#### FIX 2 — TIME-BASED SPLIT

```python
df = df.sort_values("timestamp")

train = df.iloc[:int(0.8 * len(df))]
test = df.iloc[int(0.8 * len(df)):]
```

---

#### FIX 3 — CORRECT METRIC

Use:

* recall_score OR
* f1_score

---

#### FIX 4 — HANDLE IMBALANCE

Use ONE:

* class_weight="balanced"
* OR resampling

---

#### FIX 5 — HANDLE MISSING VALUES

* Fill OR drop missing values appropriately

---

### FINAL REQUIREMENT:

* Accuracy should DROP compared to broken pipeline
* Recall should IMPROVE

---

# 8. UNIT TESTS

## 8.1 File: tests/test_task.py

### TEST 1 — NO LEAKAGE

```python
assert "leak_feature" not in feature_columns
```

---

### TEST 2 — RECALL PERFORMANCE

```python
assert recall_score(y_test, y_pred) > 0.5
```

---

### TEST 3 — ACCURACY SANITY CHECK

```python
assert accuracy < 0.98
```

(Detects leakage-based cheating)

---

### TEST 4 — TIME SPLIT VALIDATION

Ensure:

```python
max(train_timestamp) < min(test_timestamp)
```

---

### TEST 5 — MODEL IS NOT TRIVIAL

Ensure model does NOT predict all zeros:

```python
assert sum(y_pred) > 0
```

---

## 8.2 TEST DESIGN RULES

* DO NOT check exact numbers
* DO NOT check specific model types
* ONLY check behavior

---

# 9. REQUIREMENTS FILE

## requirements.txt

```
pandas
numpy
scikit-learn
```

(Optional: pin versions)

---

# 10. LOCAL VALIDATION (MANDATORY)

Before pushing:

## 10.1 Run solution

```bash
python solution/solution.py
```

## 10.2 Run tests

```bash
pytest
```

---

## EXPECTED:

| Scenario        | Result |
| --------------- | ------ |
| Golden solution | PASS   |
| Broken pipeline | FAIL   |

---

# 11. GIT OPERATIONS

```bash
git add .
git commit -m "Add fraud pipeline reliability task"
git push origin fraud-pipeline-reliability-task
```

---

# 12. CREATE PULL REQUEST

* Create PR from your branch
* Ensure it is in YOUR private repo

---

# 13. CI/CD VALIDATION

## REQUIRED OUTCOMES:

### Oracle Solution

* MUST PASS

### NOP Agent

* MUST FAIL

### AI Agents

* At least ONE must FAIL

---

# 14. FAILURE ANALYSIS

## CHECK agent.log

### ACCEPTABLE FAILURES:

* did not detect leakage
* used accuracy incorrectly
* ignored time ordering
* failed to improve recall

---

### UNACCEPTABLE FAILURES:

* file not found
* import error
* crash
* syntax issue

---

# 15. ITERATION LOOP

IF conditions are not met:

* Increase subtlety of leakage
* Strengthen tests
* Adjust thresholds

Repeat until all conditions satisfied

---

# 16. PR DESCRIPTION FORMAT

## INCLUDE:

### 1. Task Overview

Explain fraud pipeline and hidden flaws

### 2. Key Challenges

* leakage
* incorrect metrics
* time-based validation

### 3. Agent Results

Explain which agent failed and why

### 4. Insight

Explain what failure reveals about AI reasoning limitations

### 5. Variations (BONUS)

* different leakage types
* time-series variations
* different imbalance ratios

---

# 17. FINAL VALIDATION CHECKLIST

* [ ] Broken pipeline runs without error
* [ ] Broken pipeline produces misleading results
* [ ] Golden solution fixes ALL issues
* [ ] Golden solution passes ALL tests
* [ ] NOP agent fails
* [ ] ≥1 AI agent fails
* [ ] Failures are reasoning-based
* [ ] No infra/setup errors

---

# FINAL GOAL

Deliver a task that:

* Appears correct at first glance
* Produces misleading results
* Requires deep reasoning to fix
* Exposes real-world AI weaknesses in ML pipelines

---
