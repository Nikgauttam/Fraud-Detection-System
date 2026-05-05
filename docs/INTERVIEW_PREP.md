# Interview Preparation — Fraud Detection System

This document prepares you for every possible question a Google interviewer
can ask about this project. Read it once before every interview.

---

## Numbers to Memorise (say these confidently)

| Fact | Number |
|---|---|
| Total transactions | 500,000 |
| Total users | 5,000 |
| Time span | 365 days |
| Fraud rate | ~2% (~10,000 fraud cases) |
| Features | 10 |
| Tests | 53 |
| Train / Val / Test split | 70% / 10% / 20% |
| XGBoost F1 | **0.9258** |
| XGBoost Precision | **0.9605** |
| XGBoost Recall | **0.8936** |
| XGBoost PR-AUC | **0.9261** |
| Class imbalance ratio | 49:1 (legit:fraud) |
| Max user history in API | 100 transactions |
| Velocity complexity | O(n log n) |

---

## Section 1 — The 2-Minute Project Pitch

**Q: Tell me about this project.**

> "I built a real-time fraud detection system end-to-end — data generation,
> feature engineering, model training, a REST API, monitoring, and tests.
>
> The core problem is: given a financial transaction, decide in milliseconds
> whether it is fraudulent. I trained two models — an Isolation Forest as an
> unsupervised baseline, and XGBoost as the supervised model. XGBoost
> achieves F1 of 0.93 and PR-AUC of 0.93 on a held-out test set of 100,000+
> transactions.
>
> What makes it interesting beyond the model is the system design. Fraud
> features like 'how many transactions did this user make in the last hour'
> require knowing the user's history. So the FastAPI service maintains a
> per-user rolling history in memory and computes all 10 features in real time
> for every request.
>
> I also paid attention to evaluation correctness — I use a time-based split
> so the model never sees future data during training, and I select the
> classification threshold on a validation set, not the test set, to avoid
> data leakage."

**What this answer demonstrates:** end-to-end thinking, production awareness,
ML correctness, system design instinct.

---

## Section 2 — Why This Project

**Q: Why did you choose fraud detection?**

> "Fraud detection is one of the most commercially important ML problems —
> Visa, PayPal, Google Pay, and every bank runs some version of this. It also
> has interesting technical challenges: severe class imbalance (2% fraud),
> the need for real-time decisions under latency constraints, and features
> that require user history rather than just the current transaction. It
> is richer than a standard classification problem."

**Q: Is this data real?**

> "No, I generated synthetic data. I modelled three types of fraud — high
> amount anomalies, new device or location usage, and velocity bursts — based
> on how real fraud systems categorise attack patterns. Each user has a
> consistent spending profile, so the model can learn what 'normal' looks
> like per user."

---

## Section 3 — Machine Learning Questions

**Q: Why Isolation Forest?**

> "Isolation Forest is an unsupervised anomaly detection algorithm. It works
> by randomly partitioning the feature space and measuring how quickly a
> point gets isolated. Anomalies get isolated in fewer splits, so they
> receive higher anomaly scores.
>
> I included it as a baseline for a specific reason: unsupervised models work
> even when you have no fraud labels. In a new deployment you often have
> transaction data but no confirmed fraud labels yet. Isolation Forest gives
> you something to start with while you collect labelled data."

**Q: Why XGBoost?**

> "XGBoost is a gradient-boosted decision tree ensemble. It handles
> tabular data extremely well, is robust to feature scale differences, and
> natively supports class weights for imbalanced data. Since I had fraud
> labels available, using a supervised model that actually learns from those
> labels is the correct choice — and the results confirm it: F1 jumps from
> 0.68 with Isolation Forest to 0.93 with XGBoost."

**Q: Why use both? Why not just XGBoost?**

> "Showing both serves two purposes. First, it demonstrates I understand
> when to use supervised vs unsupervised learning. Second, the comparison
> itself is valuable — you can quantify exactly how much the labels help.
> The cost reduction from Isolation Forest ($8,199) to XGBoost ($2,276) is
> a concrete business number that shows why collecting fraud labels is worth
> the investment."

**Q: What is class imbalance and how did you handle it?**

> "Class imbalance means the two classes are not equally represented — here,
> only 2% of transactions are fraud, so the ratio is roughly 49:1. A naive
> model that always predicts 'legit' gets 98% accuracy but catches zero
> fraud, which is useless.
>
> I handled it two ways. For XGBoost, I set `scale_pos_weight=49`, which
> tells the model to treat each fraud case as 49 times more important than a
> legit case — effectively upweighting the minority class during training.
> For evaluation, I use F1 and PR-AUC instead of accuracy, because these
> metrics are meaningful under imbalance."

**Q: What is PR-AUC? Why use it instead of ROC-AUC?**

> "ROC-AUC measures the trade-off between true positive rate and false
> positive rate across all thresholds. The problem with ROC-AUC under class
> imbalance is that the false positive rate uses the large number of
> negatives as the denominator, so it stays low even when you are producing
> many false positives in absolute terms.
>
> PR-AUC measures the trade-off between precision and recall, which only
> looks at the positive class. It is much more informative when positives
> are rare. A random classifier scores 0.02 on PR-AUC at 2% fraud rate, so
> our score of 0.93 is genuinely impressive — not artificially inflated."

**Q: What is data leakage and how did you prevent it?**

> "Data leakage means information from the future or the test set accidentally
> influences training, making your model look better than it really is.
>
> I prevented it in two places. First, I use a time-based split — each
> user's oldest 70% of transactions go to training, the next 10% to
> validation, the last 20% to test. This means the model never sees future
> transactions during training, which mirrors real deployment.
>
> Second, I select the classification threshold on the validation set, not
> the test set. Choosing the threshold on test data is a subtle form of
> leakage — you are implicitly fitting a parameter to the test set, which
> inflates reported metrics."

**Q: Why time-based split instead of random split?**

> "Random split would let training data contain transactions from January
> while test data contains transactions from December of the same user —
> the model would essentially have seen the future behaviour of that user.
> In production, the model is always trained on past data and deployed on
> future data. Time-based split replicates that reality. Any model that
> looks good under time-based split is genuinely good."

**Q: What is F1 score?**

> "F1 is the harmonic mean of precision and recall:
> F1 = 2 × (Precision × Recall) / (Precision + Recall).
>
> Precision tells you: of all transactions we flagged as fraud, what
> fraction were actually fraud? (Minimising false alarms.)
> Recall tells you: of all actual fraud transactions, what fraction did we
> catch? (Minimising missed fraud.)
>
> F1 balances both. Maximising only recall is easy — flag everything as
> fraud. Maximising only precision is easy — only flag when extremely
> certain. F1 forces a balance."

**Q: What is the cost matrix and why does it matter?**

> "A cost matrix assigns different business costs to different types of
> errors. I set false negative cost at $10 and false positive cost at $1,
> reflecting the real asymmetry: missing a fraud (false negative) means the
> bank absorbs the full loss, while a false alarm (false positive) just
> inconveniences a customer and generates a support ticket.
>
> This gives a single dollar number per model, making it easy to compare:
> IsolationForest costs $8,199 vs XGBoost's $2,276 on the same test set —
> XGBoost is 3.6× cheaper in business terms."

**Q: What is scale_pos_weight=49? How did you choose 49?**

> "scale_pos_weight tells XGBoost how much more weight to give the minority
> class. The standard formula is: (number of negatives) / (number of
> positives). At 2% fraud rate, that is roughly 98/2 = 49.
> This makes the model treat missing one fraud as penalised 49× more than
> misclassifying one legit transaction during gradient computation."

**Q: What is contamination in Isolation Forest?**

> "contamination is the expected fraction of anomalies in the dataset. I
> set it to 0.02, matching the known 2% fraud rate. Isolation Forest uses
> this to calibrate its decision boundary — it essentially says 'the
> most anomalous 2% of points should be classified as fraud'."

---

## Section 4 — Feature Engineering Questions

**Q: Walk me through all 10 features and why each matters.**

| Feature | What it captures | Why fraud-relevant |
|---|---|---|
| `amount` | Raw transaction value | Fraudsters often make high-value purchases |
| `amount_zscore` | How far above/below user's normal spend | A $5000 transaction for someone who spends $100/day is suspicious |
| `velocity_1h` | Transactions in last 1 hour | Card-cloning attacks make many rapid transactions |
| `velocity_24h` | Transactions in last 24 hours | Day-level burst detection; complements 1h window |
| `merchant_new` | First time at this merchant | Fraudsters explore unfamiliar vendors |
| `device_new` | First time on this device | New device = possible account takeover |
| `location_new` | First time in this location | Geographic anomaly — impossible travel |
| `hour_of_day` | Hour 0–23 | Fraud spikes at 2–5am when cardholders are asleep |
| `is_weekend` | Weekend vs weekday | Different spending patterns; some fraud types cluster on weekends |
| `time_since_last_tx_hrs` | Gap since previous transaction | A dormant account suddenly active is a strong fraud signal |

**Q: How is amount_zscore computed?**

> "For each user, I compute the mean and standard deviation of all their
> historical transaction amounts, then apply the z-score formula:
> (current_amount - user_mean) / user_std.
>
> A z-score of +4 means the amount is 4 standard deviations above the
> user's average — extremely unusual for that specific user. This is much
> better than a raw amount threshold because a $2,000 transaction is normal
> for a high-spending user but suspicious for someone who usually spends $50."

**Q: How is velocity computed? What was the performance problem?**

> "Velocity counts how many transactions the user made in the window before
> the current transaction — for example, the last 1 hour.
>
> The original implementation used a nested Python loop: for each user,
> for each transaction, it scanned all previous transactions to count those
> within the window. That is O(n²) per user. With 500,000 transactions it
> was noticeably slow, and at 10 million it would be completely unusable.
>
> I fixed it using numpy's searchsorted function. Since the timestamps are
> sorted, I can binary-search for the cutoff timestamp and subtract indices
> — O(log n) per transaction, O(n log n) total. This is a standard
> algorithmic improvement: sorted array + binary search instead of linear
> scan."

**Q: How do you compute features for a single real-time transaction?**

> "This is the core API design problem. The batch features like velocity and
> zscore need historical data — you can't compute them from a single row.
>
> My solution: the API maintains an in-memory dictionary mapping each
> user_id to a rolling list of their last 100 transactions. When a new
> request arrives, I look up the user's history, compute all 10 features
> from that history, score the transaction, then append it to the history.
>
> This means every score is computed on real behavioural context, not a
> meaningless single-row baseline."

**Q: What happens for a brand new user with no history?**

> "Cold start problem. When history is empty, I use safe defaults:
> amount_zscore=0 (neutral), velocity=0, all novelty flags=1 (everything
> is new), time_since_last=0. The model was trained with these values too —
> new users in the training set also had zero history at their first
> transaction. So the model has implicitly learned that these defaults are
> not strong fraud signals on their own."

---

## Section 5 — System Design Questions

**Q: Walk me through the architecture.**

> "There are four layers.
>
> Data layer: a synthetic generator produces 500,000 transactions across
> 5,000 users and 365 days, with three fraud types built in.
>
> Feature layer: 10 features extracted from each transaction. Batch
> processing uses vectorised pandas operations. Real-time processing uses
> a per-user history dict maintained in the API.
>
> Model layer: Isolation Forest trained unsupervised, XGBoost trained on
> fraud labels. Both thresholds are selected on a validation set and
> persisted as artifacts. XGBoost is used for scoring when available.
>
> Serving layer: FastAPI REST API. POST /score takes a transaction JSON,
> computes features, runs inference, updates user history, returns a
> response including both model scores, risk level, and which model was used."

**Q: Why FastAPI over Flask?**

> "FastAPI is async-native and significantly faster than Flask under
> concurrent load. It auto-generates OpenAPI (Swagger) documentation from
> the Pydantic schemas with zero extra code. Pydantic gives request
> validation for free — invalid inputs are rejected with a 422 before
> they reach any business logic. For a production API these matter; Flask
> requires more manual setup for all of this."

**Q: How does the API handle invalid input?**

> "Pydantic validates every field automatically. If amount is negative,
> a custom validator raises a 422 Unprocessable Entity before the request
> reaches the scoring logic. If a required field is missing or the wrong
> type, Pydantic returns a structured error with field-level details. No
> manual try/except needed for input validation."

**Q: What is the latency of the API?**

> "The benchmark shows that the full pipeline — real-time feature
> computation plus XGBoost inference — runs in under 5ms average on a
> laptop. For production this is well within the sub-100ms latency budget
> most payment systems require. Run `python benchmark.py` to see the
> exact numbers on any machine."

**Q: What are the limitations of storing user history in memory?**

> "Three main limitations. First, it does not survive a restart — when the
> API process stops, all history is lost and users start cold again. Second,
> it does not scale across multiple workers — if you run two API instances,
> user 42's history on worker 1 is invisible to worker 2. Third, memory
> grows with the number of active users.
>
> In production you would replace this with a fast key-value store like
> Redis, which survives restarts, is accessible by all workers, and has
> automatic expiry. I kept it in-memory here to keep the project
> self-contained and runnable with just `uvicorn api.app:app`."

**Q: How would you scale this to handle 1 million users?**

> "Four changes. Replace in-memory history with Redis — each user's history
> is a Redis list capped at 100 entries. Run multiple API worker processes
> behind a load balancer. Move model inference to a dedicated model server
> if it becomes a bottleneck. Add a message queue like Kafka between the
> transaction source and the API so bursts do not drop requests."

**Q: How would you retrain the model?**

> "On a schedule — typically daily or weekly for fraud systems. The
> retraining pipeline would pull the latest confirmed fraud labels from
> analysts, run the full training pipeline, evaluate on a recent holdout
> window, compare metrics against the live model, and if improved, hot-swap
> the model file without restarting the API. The monitoring module tracks
> PSI — Population Stability Index — which flags when the feature
> distribution has drifted enough to warrant retraining."

**Q: What is PSI and why does it matter?**

> "PSI measures how much a feature's distribution has changed between two
> time periods — typically training data vs recent live data. PSI below 0.1
> means no significant change. Between 0.1 and 0.2 is moderate drift worth
> monitoring. Above 0.2 means the distribution has shifted significantly and
> the model was trained on data that no longer resembles production — you
> should retrain.
>
> Concretely: if fraudsters change their tactics and start making small
> transactions instead of large ones, the amount_zscore distribution would
> drift, PSI would spike, and we would know to retrain before model
> performance degrades silently."

---

## Section 6 — Code Quality Questions

**Q: Why did you write tests? What do they cover?**

> "Tests catch regressions when I change code and serve as executable
> documentation of expected behaviour. I have 53 tests across three files.
>
> test_features.py covers every feature function — correct column creation,
> zero velocity on first transaction, repeat merchants not flagged as new,
> correct weekend detection, correct velocity window boundaries.
>
> test_evaluator.py covers threshold selection and metric computation —
> including the cost matrix calculation.
>
> test_api.py covers all endpoints — health check, score endpoint with both
> legit and fraud mocked models, input validation rejection, and history
> management. Importantly, the API tests run without any trained model
> files by mocking the ML models."

**Q: How do you test the API without trained model files?**

> "I use Python's unittest.mock to replace the IsolationForest and XGBoost
> models with mock objects that return controlled values. This means the
> tests are fast, deterministic, and do not depend on any training having
> been run. The lifespan startup (which loads files from disk) is replaced
> with a no-op, and the mock state is injected directly into the API's state
> dictionary."

**Q: Why Docker?**

> "Docker guarantees the project runs identically on any machine regardless
> of Python version or installed packages. It eliminates the 'works on my
> laptop' problem. A recruiter or interviewer can clone the repo and run
> `docker-compose up --build` without installing anything manually. In
> production, Docker is also the standard unit of deployment."

**Q: What is GitHub Actions doing in this project?**

> "Every push to the main branch automatically runs the test suite and
> verifies the data and feature pipelines. This ensures the codebase is
> always in a working state. It also means if someone clones the repo,
> they can see the green CI badge on the README and know the tests pass
> — without running anything locally."

---

## Section 7 — Improvement Questions

**Q: What would you improve if you had more time?**

> "Three things in priority order.
>
> First, replace in-memory user history with Redis so the API survives
> restarts and scales across multiple workers.
>
> Second, add a feature importance visualisation. XGBoost provides feature
> importances natively — knowing which features contribute most to fraud
> predictions is valuable both for debugging and for explaining decisions
> to non-technical stakeholders.
>
> Third, add model versioning. Currently retraining overwrites the artifacts.
> A proper system would store each model version with its training date,
> dataset hash, and evaluation metrics — so you can roll back if a new
> model is worse."

**Q: What are the limitations of synthetic data?**

> "Synthetic data by definition cannot capture all patterns in real fraud.
> Real fraudsters adapt to detection systems, create patterns we did not
> model, and exploit edge cases. The model trained here would likely
> underperform on real transactions, especially rare or novel fraud types.
>
> That said, synthetic data is legitimate for a portfolio project — it
> lets me demonstrate the full ML engineering pipeline without needing
> access to proprietary financial data. The skills (feature engineering,
> model selection, evaluation methodology, real-time serving) transfer
> directly to real data."

**Q: Why not a neural network?**

> "For tabular data with hand-engineered features, gradient-boosted trees
> almost always outperform neural networks. Neural networks need much more
> data and compute to surpass XGBoost on structured tabular problems.
> XGBoost reaching F1=0.93 here is already excellent — adding complexity
> with a neural network would not meaningfully improve results and would
> make the model harder to interpret and deploy."

---

## Section 8 — Behavioural Questions About This Project

**Q: What was the hardest problem you solved?**

> "The real-time feature computation problem. When I first built the API,
> it called the same batch feature function used during training — which
> expects a full user history and computes statistics across thousands of
> rows. On a single transaction this gave completely wrong features:
> velocity was always 0, zscore was always 0, novelty flags were always 1.
> The API was accepting requests and returning predictions but every
> prediction was based on meaningless features.
>
> The fix was to separate batch feature computation from real-time feature
> computation. The API now maintains a per-user history dict and the
> compute_realtime_features function derives all 10 features from that
> history. This required rethinking the API architecture rather than just
> fixing a line of code."

**Q: What would you do differently if starting from scratch?**

> "I would define the real-time feature contract before writing the batch
> feature code. The fact that I had to write two separate functions —
> build_features for training and compute_realtime_features for the API —
> is a sign that I designed training and serving in isolation. In a real
> system I would design the feature computation as a single interface with
> both batch and streaming implementations from the start."

**Q: How do you know the model is correct?**

> "Three ways. First, the test suite validates every feature computation
> function with known inputs and expected outputs. Second, the evaluation
> on the held-out test set — which the model never saw during training or
> threshold selection — gives honest performance numbers. Third, I ran
> the simulate_stream.py script which sends live transactions to the running
> API and shows real-time predictions — the recall number matches what
> the offline evaluation predicted."

---

## Section 9 — Quick-Fire Answers (30 seconds each)

| Question | Answer |
|---|---|
| What language? | Python 3.11 |
| What web framework? | FastAPI |
| What ML library? | scikit-learn (IsolationForest), XGBoost |
| What data library? | pandas, numpy |
| What serialisation? | joblib (models), pickle (thresholds) |
| What containerisation? | Docker + docker-compose |
| What CI/CD? | GitHub Actions |
| What testing? | pytest, 53 tests |
| What config management? | YAML via PyYAML |
| What monitoring metric? | PSI (Population Stability Index) |
| Train/val/test split? | 70/10/20, time-based per user |
| Why not accuracy? | Meaningless at 2% fraud rate — 98% by always saying legit |
| What is harmonic mean? | Balances two metrics — penalises extreme values |
| What is API latency? | <5ms end-to-end on laptop |
| Where are hyperparameters? | configs/config.yaml — nothing hardcoded |

---

## Section 10 — Things NOT to Say

| Avoid saying | Say instead |
|---|---|
| "I just used a random forest" | "I chose XGBoost specifically because..." |
| "The accuracy is 98%" | "Accuracy is meaningless here — I use F1 and PR-AUC" |
| "I split the data randomly" | "I used a time-based split to prevent data leakage" |
| "I tuned the threshold on the test set" | "I selected the threshold on a validation set" |
| "It works on my laptop" | "I containerised it with Docker" |
| "I didn't write tests" | You did — 53 passing tests |
| "The dataset is small" | "500,000 transactions across 365 days" |
| "I don't know how it would scale" | "The in-memory history would be replaced with Redis" |

---

## One-Line Summary (use this to start every answer)

> "This is a real-time fraud detection system — 500,000 transactions,
> 10 features, two models compared, XGBoost achieving F1=0.93,
> served through a FastAPI with per-user real-time feature computation,
> Docker, CI, and 53 tests."
