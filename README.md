# RecoverX

## Autonomous AI-Powered Revenue Recovery

RecoverX is an AI-powered revenue recovery system designed to identify failed or abandoned payment transactions, estimate their probability of recovery, understand why the payment failed, select an appropriate recovery strategy, validate that decision using deterministic guardrails, and execute the recovery action.

The system combines machine learning, LLM-based agents, deterministic safety rules, and simulation analytics into an end-to-end autonomous recovery workflow.


## Problem

Failed payments and abandoned checkouts can result in significant revenue leakage.

A simple recovery system may apply the same action to every failed transaction, such as repeatedly retrying a payment.

However, different payment failures require different strategies.

For example:

- A temporary network error may benefit from a retry.
- A bank decline may require an alternative payment method.
- An abandoned checkout may require a reminder.
- An expired card should not repeatedly retry the same card.
- A customer who has opted out of communication should not be contacted.

RecoverX addresses this problem by combining predictive modeling with contextual AI reasoning and deterministic safety controls.


## Solution

RecoverX follows an autonomous recovery pipeline:

Failed / Abandoned Transaction
              |
              v
       ML Recovery Model
              |
              v
       Diagnosis Agent
              |
              v
        Decision Agent
              |
              v
       Guardrail Engine
              |
              v
        Action Executor
              |
              v
        Recovery Action


        1. Synthetic Dataset

I created a synthetic dataset containing 50,000 transactions.

The dataset contains information such as:

Transaction amount
Payment method
Payment status
Failure reason
Customer age
Customer tenure
Previous successful payments
Previous failed payments
Customer lifetime value
Recovery attempts
Time since failure
Contact permission
Revenue at risk
Recovery result

I used Faker and Python to generate the dataset.

To generate the dataset:

python data/generate_dataset.py
2. Data Analysis

Before training the model, I analyzed the dataset to understand the payment failures and recovery patterns.

I looked at things like:

Which payment failures happen most often
Which failure reasons have better recovery rates
Which payment methods recover better
How previous payment history affects recovery
How recovery attempts affect the result

Run:

python ml/eda.py
3. ML Recovery Prediction

The first important part of RecoverX is the ML model.

The model predicts:

"How likely is this failed transaction to be recovered?"

I tested:

Logistic Regression
Random Forest

The final model achieved around 75% ROC-AUC on the test data.

The model gives an output like:

{
    "recovery_probability": 73.81,
    "recovery_level": "HIGH"
}

The probability from the ML model is then passed to the AI agents.

To train the model:

python ml/train_model.py

4. Diagnosis Agent

After the ML model predicts the recovery probability, the Diagnosis Agent looks at the transaction in more detail.

I use Groq and an LLM for this part.

The agent looks at:

Why the payment failed
Payment method
Customer payment history
Customer lifetime value
Customer tenure
Time since failure
Previous recovery attempts
Contact permission
ML recovery probability

For example, if the payment failed because of a bank decline and the customer has a good payment history, the agent may identify that another payment method could work better.

The output is structured JSON like:

{
    "diagnosis": "Payment failed due to a bank decline...",
    "recovery_potential": "HIGH",
    "key_factors": [
        "bank_declined",
        "strong payment history",
        "high customer lifetime value"
    ],
    "recommended_strategy": "ALTERNATIVE_PAYMENT"
}

I also added a fallback so that the system does not break if the LLM returns an invalid response.

5. Decision Agent

The Diagnosis Agent explains the situation, but another agent is responsible for making the final recovery decision.

The Decision Agent receives:

Transaction information
ML prediction
Diagnosis Agent output

It can choose from:

RETRY
ALTERNATIVE_PAYMENT
REMINDER
DISCOUNT
ESCALATE
DO_NOT_CONTACT

For example:

{
    "action": "ALTERNATIVE_PAYMENT",
    "confidence": 0.92,
    "reason": "Bank decline suggests using another payment method."
}

I also added validation and fallback logic here so the whole workflow does not depend completely on a successful LLM response.

6. Guardrail Engine

This is one of the parts I wanted to keep deterministic.

I did not want an LLM to directly execute a payment recovery action without checking it first.

The Guardrail Engine checks things such as:

Contact permission

If the customer has not allowed contact:

DO_NOT_CONTACT
Recovery attempts

If the transaction has already been retried too many times:

ESCALATE
Action validation

Only supported actions can reach the executor.

So the basic idea is:

AI Decision
     |
     v
Guardrails
     |
     v
Safe Action

7. Action Executor

Once the Guardrail Engine approves the action, the Action Executor performs the simulated recovery action.

For example:

RETRY
Payment retry initiated
ALTERNATIVE_PAYMENT
Alternative payment methods generated
REMINDER
Payment reminder generated
ESCALATE
Transaction sent for human review

The executor also records the action and timestamp.

Recovery Simulation

After building the individual components, I created a simulation to see how RecoverX would perform across all 11,043 failed and abandoned transactions.

How the simulation is kept fair:

- Every transaction has a ground-truth recovery chance (`true_recovery_probability`), saved by the dataset generator. Strategies never see it; only the scoring does.
- One outcome model (`simulation/outcome_model.py`) turns an action and that chance into a success chance. Every strategy is scored with the same function.
- The same random draw per transaction is used for every strategy, so a strategy can only win by choosing better actions, not by luck.
- Headline numbers are expected values (success chance x amount collected), so they have no sampling noise. A discount counts as collecting only 95% of the amount.

The action effects in the outcome model are assumptions, not measurements (for example, that an alternative payment method helps a bank decline more than a retry does). I have no real data on how well each action works, so I also report the result with the failure-specific bonuses switched off.

Run:

python simulation/recovery_simulator.py
python simulation/baseline_comparison.py

Baseline Comparison

Strategies compared:

- No recovery: do nothing.
- Naive retry: retry every failed payment the customer allows contact for, with no guardrails.
- Naive retry + guardrails: the same, but obeying RecoverX's guardrails. This shows what the safety rules alone cost.
- Rules v1: my original hand-written RecoverX rules.
- RecoverX: apply the guardrails (contact permission, at most 3 attempts, human review above Rs 50,000, no discount above Rs 20,000), then choose the action with the highest expected recovered revenue using the ML model's predicted probability.

Results (revenue at risk: Rs 2.89 Cr; full numbers in `results/simulation_summary.json`):

| Strategy | Expected recovery | vs naive retry | Without action bonuses |
|---|---|---|---|
| Naive retry | 42.72% | - | 41.22% |
| Naive retry + guardrails | 41.58% | -2.67% | 40.23% (-2.40%) |
| Rules v1 | 40.69% | -4.75% | 37.18% (-9.78%) |
| RecoverX | 48.54% | +13.63% | 41.51% (+0.71%) |

What I learned from this:

- My first version of this comparison reported a 44.62% uplift, but it gave the naive strategy a flat 25% success chance while RecoverX's chance was computed differently. Scored fairly, the original rules were 4.75% worse than retrying everything, mainly because they sent 44% of transactions to human review.
- The guardrails cost 2.67% of revenue compared with retrying everything. That is the price of the safety rules, and I think it is worth paying.
- Almost all of RecoverX's gain comes from matching the action to the failure reason. Without the assumed action bonuses it is only 0.71% better than naive retry. So the result is only as good as the assumptions about action effects, which in a real system would have to come from A/B tests.
- With these action effects, the best action depends on the failure reason, not on the ML probability, so the ML model does not change which action is chosen. It would matter if actions had costs that only pay off for likely recoveries (for example a human agent's time), which this simulation does not model.

These are results from a synthetic simulation, so they should not be considered real-world Razorpay performance.

LLM Agent Evaluation

The simulation uses the rule-based policy, so it says nothing about the LLM agents. To measure the agents themselves, `evaluation/agent_eval.py` runs the full agent path (ML prediction, Diagnosis Agent, Decision Agent, guardrails) on a fixed random sample of failed transactions with real LLM calls, and records how often each agent's answer came from the LLM rather than its fallback, how often the guardrails had to override the LLM, how often it agreed with the RecoverX policy, latency, and expected revenue under the same outcome model.

The agents only ever see the fields known when the payment fails (`agents/agent_input.py`). Earlier versions passed whole CSV rows to the LLM, including the `recovered` outcome column.

Run (needs GROQ_API_KEY in .env; 2 LLM calls per transaction):

python evaluation/agent_eval.py --n 40

Results on 40 transactions (openai/gpt-oss-120b on Groq, seed 42; full records in `results/agent_eval.json`):

| Measure | Result |
|---|---|
| Answers that came from the LLM (not the fallback) | 100% (Diagnosis and Decision) |
| API errors | 0% |
| Decisions the guardrails overrode | 20% (8 of 40) |
| Final action same as the RecoverX policy | 67.5% |
| Latency per transaction (two LLM calls) | 14.1 s median |
| Expected recovery: agents / RecoverX policy / naive retry | 48.75% / 52.35% / 45.37% |

What I learned from this:

- All 8 overrides came from one guardrail: "escalate if the ML probability is below 30%". The LLM chose a reasonable action (for example an alternative payment for an expired card), and the guardrail replaced it with human review. In the simulation that same rule is what made Rules v1 lose revenue, so it is the first thing I would reconsider.
- On this sample the agent path beats naive retry (48.75% vs 45.37%) but trails the rule-based RecoverX policy (52.35%), which costs nothing and runs instantly. For decisions this simple, the rules are the better choice; the LLM's value is the written diagnosis and reasoning for each case, which the dashboard shows.
- 40 transactions is a small sample, so treat these as indicative.


Dashboard

I also built a Streamlit dashboard to make the project easier to understand and demonstrate.

The dashboard shows:

Revenue at risk
Recovered revenue
Recovery rate
Recovery by failure reason
Recovery by payment method
Recommended recovery actions
Baseline vs RecoverX
Live transaction analysis

Run:

streamlit run dashboard/app.py

The most important part of the dashboard is the Live RecoverX Agent.

I can select a failed transaction and run the complete workflow:

Transaction
     ↓
ML Prediction
     ↓
Diagnosis Agent
     ↓
Decision Agent
     ↓
Guardrail Engine
     ↓
Action Executor
     ↓
Final Action
Testing

I added automated tests using Pytest, and GitHub Actions runs them on every push. CI also re-runs the simulation and checks that it reproduces the committed results.

Run:

pytest -v

Current result: 22 passed. The tests cover:

ML prediction
Guardrails
Action Executor
The outcome model (bonuses, caps, discount cost)
The policies (guardrails first, suited actions, discount limit)
That all strategies are scored with the same outcome model
That the LLM agents never see outcome columns

Project Structure : 
RazorPay-Buildathon/
│
├── agents/
│   ├── __init__.py
│   ├── agent_input.py
│   ├── diagnosis_agent.py
│   ├── decision_agent.py
│   ├── guardrails.py
│   └── action_executor.py
│
├── analytics/
│   └── metrics.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── generate_dataset.py
│   ├── recovery_by_failure_reason.png
│   └── recovery_by_payment_method.png
│
├── ml/
│   ├── eda.py
│   ├── predict.py
│   ├── train_model.py
│   └── recovery_model.pkl
│
├── evaluation/
│   └── agent_eval.py
│
├── results/
│   ├── simulation_summary.json
│   └── agent_eval.json
│
├── simulation/
│   ├── baseline_comparison.py
│   ├── outcome_model.py
│   ├── policies.py
│   └── recovery_simulator.py
│
├── tests/
│   ├── test_agent_input.py
│   ├── test_executor.py
│   ├── test_guardrails.py
│   ├── test_ml.py
│   ├── test_outcome_model.py
│   └── test_policies.py
│
├── main.py
├── pytest.ini
├── requirements.txt
└── .gitignore
Technologies I Used
Machine Learning
Python
Scikit-learn
Logistic Regression
Random Forest
Joblib
Generative AI
Groq API
GPT-OSS-120B
Data
Pandas
NumPy
Faker
Dashboard
Streamlit
Plotly
Testing
Pytest