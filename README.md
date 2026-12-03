# Player churn analytics agent (World of Warcraft data)

![tests](../../actions/workflows/tests.yml/badge.svg)

I predict which characters seen this week will not be seen in the next 28 days, check whether the model works equally well for different groups, and let an LLM agent answer questions about it by calling tools. A small API serves the agent and the scores.

## Problem
A retention team at a game company wants to know who is likely to stop playing, why, and how far to trust the answer. All the data here is activity logs: who was online, when, at what level, in which zone and guild. There is no cancel event, money or demographics.

## Data and credit
I use the World of Warcraft Avatar History (WoWAH) dataset: Y.-T. Lee, K.-T. Chen, Y.-M. Cheng and C.-L. Lei, "World of Warcraft Avatar History Dataset", ACM MMSys 2011. I took the parquet version from [koaning/wow-avatar-datasets](https://github.com/koaning/wow-avatar-datasets) (also mirrored by calmcode.io). No licence is stated, so the data is not in this repo. I use it for research and education only.

```
mkdir -p data/raw
# download wow-full.parquet from https://github.com/koaning/wow-avatar-datasets into data/raw/
```

One row is one character seen online in a 10 minute sample on one Horde realm (36,513,647 rows, 91,064 ids, 2005-12-31 to 2009-01-10). Names and guilds are already replaced by numbers. The mirror also has `wow-lite.parquet` (only player id, level and time) and a CSV subset. I need the full file, because guild, race, class and zone are used for the features and the bias check.

Cleaning removes 40,822 rows with an invalid race or class and 9,459 duplicates. 3,552 ids appear with more than one race or class, so I split them into separate characters (95,309 in total).

## Label
The unit is a player-week: every character seen at least once in a week. It is churned (1) if it is **not seen at all in the 28 days after that week**.

This means **"inactive for 28 days", not "quit for good"**: 35.4% of the "churned" player-weeks belong to characters who show up again later.

| window | churn rate | churn rate on the same 380,517 rows | "churned" rows whose character returns later |
|---|---|---|---|
| 14 days | 27.16% | 25.73% | 47.2% |
| 28 days (used) | 22.05% | 20.58% | 35.4% |
| 56 days | 17.18% | 17.18% | 26.8% |

With 14 days almost half of the churners come back. 56 days is cleaner but loses many more weeks to collection gaps. 28 days is my compromise. The return shares are a lower bound for recent weeks, because there is less data left in which to come back.

The data has holes where nothing was collected, and a hole looks like churn. I define a gap as 3 or more days in a row with less than 12 hours of samples (6 gaps) and drop label windows that touch one. Details are in `notebooks/1_audit.ipynb`.

## Leakage protections
- Split by time: train up to the week of 2008-06-30 (396,251 rows, churn 21.49%), test 2008-08-04 to 2008-12-01 (57,344 rows, churn 26.65%).
- Every training label window is closed before the test period starts, and cross-validation also only goes forward in time.
- Features use the current and previous weeks only. A test rebuilds them in a slow, simple way and compares.
- The guild churn rate uses only labels that were already known, with one week of margin.
- Features that mostly tell the model *when* a row is from are marked as time proxies.

## Model results
LightGBM and logistic regression were compared by cross-validation on the training weeks (PR-AUC 0.7303 against 0.7081). The rule was fixed before running: take the higher one, or logistic regression if the gain is under 0.005.

Test weeks, uncalibrated:

| model | PR-AUC | ROC-AUC | Brier | lift top 10% | PR-AUC without two weeks of October 2008 |
|---|---|---|---|---|---|
| always the majority | 0.2665 | 0.5000 | 0.1981 | 1.00 | 0.2083 |
| rule: playtime going down | 0.2659 | 0.4983 | - | 0.98 | 0.2109 |
| logistic regression | 0.7943 | 0.9117 | 0.1035 | 3.39 | 0.7035 |
| LightGBM | 0.8084 | 0.9191 | 0.1170 | 3.41 | 0.7248 |

LightGBM minus logistic regression on test is 0.0141 PR-AUC (95% interval 0.0116 to 0.0161). The one-line rule is no better than chance. In the weeks of 2008-10-06 and 10-13 thousands of new characters appeared and left again, which makes the task look easier, so I also report without them. I decided that before training any model.

The largest drivers (share of mean |SHAP|) are weeks active out of the previous 4 (20.8%), days since last seen (19.6%) and active days this week (11.2%). Time proxies together have 16.6%, the largest being days since first seen (6.4%).

### Calibration
**On the test set I noticed that the model predicts far too high, and only after that I decided to calibrate it.** The model choice did not change. The sigmoid is fitted on the cross-validation predictions of the training data only.

| test set | PR-AUC | ROC-AUC | Brier | mean predicted | actual |
|---|---|---|---|---|---|
| uncalibrated | 0.8084 | 0.9191 | 0.1170 | 0.3728 | 0.2665 |
| calibrated | 0.8084 | 0.9191 | 0.0977 | 0.2548 | 0.2665 |
| uncalibrated, without two weeks of October 2008 | 0.7248 | 0.9017 | 0.1180 | 0.3201 | 0.2083 |
| calibrated, without two weeks of October 2008 | 0.7248 | 0.9017 | 0.0966 | 0.2010 | 0.2083 |

The threshold for a 3:1 cost (a missed churner costs three times a wasted offer, my assumption) moved from 0.525 to 0.263, chosen again on the calibrated cross-validation scores. Recall went from 0.8414 to 0.8425, precision from 0.6512 to 0.6501 and false positive rate from 0.1638 to 0.1647: only 59 test rows are flagged differently.

### Engaged players only
**I added this slice after seeing the test results. It is an extra analysis and was not used to choose anything.** It keeps players who were active in at least 3 of the previous 4 weeks, which is the harder case. 59.5% of churners had no activity in the previous 4 weeks, so the headline numbers contain many easy cases.

| model | rows | base rate | PR-AUC | ROC-AUC | lift top 10% |
|---|---|---|---|---|---|
| LightGBM (calibrated) | 28,350 | 0.0505 | 0.2006 | 0.8321 | 3.97 |
| logistic regression | 28,350 | 0.0505 | 0.1805 | 0.8158 | 3.80 |

## Bias check
Largest gap per dimension at the final threshold, with 95% intervals from resampling players (`notebooks/3_fairness.ipynb`):

| groups compared | false positive rate gap | recall gap |
|---|---|---|
| level 1-20 vs 61-70 | 0.4581 (0.4401 to 0.4755) | 0.5722 (0.5495 to 0.5922) |
| no guild vs in a guild | 0.2863 (0.2730 to 0.3012) | 0.2582 (0.2434 to 0.2734) |
| race: Orc vs Undead | 0.0874 (0.0653 to 0.1077) | 0.2242 (0.2033 to 0.2434) |
| class: Warrior vs Druid | 0.0873 (0.0630 to 0.1114) | 0.2041 (0.1704 to 0.2381) |

Low level characters really do churn much more (0.582 against 0.073), and they are also flagged much more often when they stay (false positive rate 0.506 against 0.048). Calibration shrank the calibration gaps between groups but hardly changed these.

I tried one mitigation, reweighing by level band (on the uncalibrated model). The false positive rate gap fell from 0.456 to 0.133 and the recall gap from 0.574 to 0.081, but PR-AUC fell from 0.8084 to 0.6692, the overall false positive rate rose from 0.164 to 0.310 and the calibration gap between bands grew from 0.083 to 0.289. I did not use it.

## Agent
A small ReAct loop in LangGraph with Gemini. Tools: `run_sql`, `churn_risk`, `explain_player`, `segment_report`, `retention_curve`, `model_card`. At most 6 tool calls per question, retries with backoff on rate limits, identical calls cached.

The SQL tool accepts one SELECT on three tables, checked with DuckDB's own parser. Reading files, other tables, system views and some functions are refused, there is a 20 row cap and a 10 second timeout, and every query is logged.

**Model.** I meant to use `gemini-3.8-flash`, but it and `gemini-3.6-flash` answered 503 "high demand" in every attempt, while `gemini-3.5-flash-lite` responded. So the evaluation uses `gemini-3.5-flash-lite`, a smaller model. I tried `gemini-3.6-flash` again later for a comparison with the same prompt and questions; it answered 503 and then 429 (quota) for about 13 minutes and I gave up, so there is no model comparison.

### Evaluation
27 questions with correct answers computed by SQL, pandas and the saved model (`src/gold.py`). Numbers must be within 0.005 (counts and ids exact), unanswerable questions must be refused, and questions about levels above 70 or Death Knights need a warning from the model itself.

| | run1 | run3 | holdout1 |
|---|---|---|---|
| questions | 27 | 27 | 8 |
| correct, original grader | 25 | 26 | 8 |
| correct, new grader | 26 | 27 | 8 |
| refusals of unanswerable questions | 4 / 4 | 4 / 4 | 1 / 1 |
| acceptable tool used | 23 / 23 | 23 / 23 | 7 / 7 |
| model warned when needed | 2 / 2 | 2 / 2 | 1 / 1 |
| mean tool calls (max) | 1.11 (3) | 1.07 (3) | 0.88 (1) |
| failed tool calls | 2 | 1 | 0 |
| median seconds (max) | 4.64 (31.26) | 7.08 (21.87) | 7.83 (12.30) |
| input / output tokens | 85,424 / 6,010 | 96,906 / 5,047 | 25,612 / 1,182 |

(run2 was the model comparison that never ran.)

**The changes between run1 and run3 were made after reading run1's failures**, so run3 cannot show how good they are. holdout1 is the fairer test: 8 new questions written before the changes and run once. It is small, I wrote it, and I never ran the old agent on it, so it shows the agent handles new questions, not that it became better.

What changed: the grader accepts feature names with underscores; `model_card` returns recall and false positive rate per level band and the PR-AUC without the flood weeks; the prompt forbids calculating new numbers and makes the level warning start above 70; docstrings name the arguments; bad arguments get a short error. I also fixed a bug where the model was told that all five `churn_risk` filters were required, and an unknown filter was silently ignored.

run1 failures:
- "Why does the model think character 70425 is unlikely to churn": a correct answer marked wrong, because it wrote `days_since_last_seen` and the grader looked for "days since".
- "Does the model treat low level characters differently": wrong. It put the overall false positive rate (0.1647) on levels 1-20. The tool also did not return the per-band rates my gold answer asked for.

Still seen after the changes: the model once sent `queries` instead of `query` (it recovered), copied a sentence of its instructions into an answer, warned about unseen levels when the question was not about them, and offered its own rounding of a number once. All saved transcripts are in `eval/runs/`, the details in `notebooks/4_agent_eval.ipynb`.

Something to improve: in the `/ask` test of the Docker container (see How to run), the answer about the level 61-70 characters did not mention that level and tenure are time proxies.

### What it can and cannot do
It can look up counts and rates, compare segments, explain one character's score, report retention and describe the model. It cannot see anything live, and has no money, demographics or anything outside the activity logs. It can also be wrong in how it words or combines numbers, so check the tool trace.

Real transcripts (shortened where marked with ...):

> **Which level 71-80 character was most at risk in the week of 2008-12-01?**
> Tool: `churn_risk(top_k=1, segment={level_band: "71-80", week: "2008-12-01"})`
> "Character 87811 (an Undead Warlock at level 72) was the most at risk in the week of 2008-12-01, with a churn risk score of 0.4611. Model scores are estimates for ranking who is at risk, not certainties. Also, please note: the model never saw characters above level 70 or Death Knights during training (they only appear after the training period), so scores for them are not reliable."

> **Which competing game did the churned players move to?**
> No tool call.
> "The data can't answer this because information about competing games, real-world actions, or external activities of players is not tracked in the database."

> **Does the model treat low level characters differently from high level ones?** (run1, a wrong answer)
> Tool: `model_card()`
> "... with `1-20` at 0.1647 higher false positive rate ..." (0.1647 is the overall false positive rate; the gap is 0.4581.)

## API
- `GET /health`
- `POST /ask` with `{"question": "..."}`: the answer and the tool trace. Needs a key.
- `POST /score` with `{"player_id": 395, "week": "2008-09-15"}`: risk and main reasons. No key needed.

Every request is appended to `logs/requests.jsonl` (not committed), which `notebooks/5_monitoring.ipynb` summarises.

## Monitoring
Replaying the weeks after training: score PSI raised an alert only in the two flood weeks. After the expansion launch the churn rate was 8 and 5 points above training (2008-11-24 and 12-01) while PSI stayed at 0.033 and 0.0065, so watching scores alone would have missed it. The flag limits are my own, set after I had seen the test results.

## Limitations
- The label means a month of inactivity, not leaving for good.
- The gap rule also catches 2008-11-18 to 20, partial days around the Wrath of the Lich King launch. So there is very little data around the launch: only two labelled snapshot weeks (2008-11-24 and 2008-12-01), both in the test period. The expansion launch flag is 0 on every training row, so the model cannot use it.
- Death Knights and levels above 70 also appear only after the training period. Their scores are not reliable, and the agent and model card say so.
- I had already seen the monthly churn rates, including the test months, when I chose where the test period starts.
- Calibration and the engaged-player slice came after seeing test results.
- One realm, one faction, 2006 to 2008, and the unit is a character, not an account.
- The agent evaluation is small, with one run per set and one model.

## How to run
Python 3.13.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**Without an API key**: everything except live questions.

```
python -m pytest -rs tests        # fake model replays saved answers, tests needing the raw data are skipped without it
./run_all.sh                      # needs data/raw/wow-full.parquet
uvicorn api:app --app-dir src     # /health and /score work
```

**With a key** (free from Google AI Studio):

```
cp .env.example .env              # then put your key in .env
python -m src.ask "Which level 61-70 players are most at risk this week and why?"
python src/evaluate.py run myrun  # asks all 27 questions, mind the free tier limits
python src/evaluate.py grade eval/runs/myrun.json
```

**Docker.** Run `./run_all.sh` first, the image does not contain the data or the key:

```
docker build -t churn-api .
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data/processed:/app/data/processed:ro" churn-api
```

If port 8000 is busy, use another one, for example `-p 8002:8000`.

I tested this (with `-p 8002:8000`). The image built, and:
- `GET /health`: 200, `{"status":"ok","model":"lightgbm","model_version":"1.1","data_found":true}`
- `POST /score` for character 395, week 2008-09-15: 200, risk 0.5506, above the threshold, top reason `weeks_active_prev4` = 0, no warning (level 60)
- `POST /ask` "Which level 61-70 characters were most at risk in the week of 2008-12-01, and why?": 200 in 7.18 s, tools `churn_risk` and `explain_player`, top character 88790 with risk 0.7006. All numbers in the answer matched the tool outputs and there was no level warning (correct for level 70). The tool shows this character was in fact seen again within 28 days.
- `POST /ask` "Which competing game did the churned players move to?": 200 in 1.66 s, refused ("The data can't answer this..."), no tool calls
- wrong request bodies to `/ask` and `/score`: 422 with the field errors

## Reproducibility
Seeds are 42 and versions are pinned. `./run_all.sh` rebuilds the tables, model, scores, gold answers and notebooks from the raw file. The saved agent runs are not remade by it: the language model does not give the same words twice, so the runs are kept as recorded and only graded again.

Tests also run on GitHub Actions on every push. The first run passed: 92 tests, with 4 skipped because the raw data and API key are not on GitHub (the fake model replays the saved agent runs instead).

## Layout
`sql/` cleaning, labels and features · `src/` code · `notebooks/` 1 audit, 2 model, 3 fairness, 4 agent evaluation, 5 monitoring · `eval/` questions, gold answers, saved runs · `tests/` · `models/` · `reports/`

TODO ideas: compare agent models once a bigger free model answers; run the old agent on the held-out questions; account level instead of character level if that data ever exists.
