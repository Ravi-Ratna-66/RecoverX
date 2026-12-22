# RecoverX

**AI-assisted recovery for failed payments and abandoned checkouts.**

RecoverX looks at a failed or abandoned payment, estimates how likely it is to be recovered, works out why it failed, chooses a recovery action, checks that action against fixed business rules, and then carries it out (simulated).

It combines a machine learning model, two LLM agents, a deterministic guardrail layer, and a simulation that compares RecoverX with simpler strategies on equal terms.

**Live demo: [recoverx.streamlit.app](https://recoverx.streamlit.app/)**

[![CI](https://github.com/Ravi-Ratna-66/RazorPay-Buildathon/actions/workflows/ci.yml/badge.svg)](https://github.com/Ravi-Ratna-66/RazorPay-Buildathon/actions/workflows/ci.yml)

All data is synthetic. The results below come from a simulation, not from real payments.

---

## The problem

Failed payments and abandoned checkouts leak revenue. The simplest response is to retry every failed payment, but different failures need different handling:

- A temporary network error is worth retrying.
- A bank decline usually needs a different payment method.
- An abandoned checkout needs a reminder, not a retry.
- An expired card should not be retried at all.
- A customer who opted out of communication must not be contacted.

RecoverX matches the action to the failure, and never lets an AI decision run without passing the business rules first.

---

## How it works

```
Failed / abandoned transaction
            |
            v
   ML recovery model      -> how likely is this to be recovered?
            |
            v
    Diagnosis Agent (LLM) -> why did it fail, what are the key factors?
            |
            v
    Decision Agent (LLM)  -> which action?
            |
            v
     Guardrail engine     -> deterministic checks; can override the LLM
            |
            v
     Action executor      -> RETRY / ALTERNATIVE_PAYMENT / REMINDER / DISCOUNT / ESCALATE / DO_NOT_CONTACT
```

---

## Results

### Strategy comparison (simulation, 11,043 failed transactions)

Revenue at risk: Rs 2.89 Cr. Full numbers: [`results/simulation_summary.json`](results/simulation_summary.json).

| Strategy | Expected recovery | vs naive retry | Without action bonuses |
|---|---|---|---|
| Naive retry (retry everything) | 42.72% | - | 41.22% |
| Naive retry + guardrails | 41.58% | -2.67% | 40.23% (-2.40%) |
| Rules v1 (my original rules) | 40.69% | -4.75% | 37.18% (-9.78%) |
| **RecoverX** | **48.54%** | **+13.63%** | 41.51% (+0.71%) |

### LLM agents (40 real calls, `openai/gpt-oss-120b` on Groq)

Full records: [`results/agent_eval.json`](results/agent_eval.json).

| Measure | Result |
|---|---|
| Answers that came from the LLM (not the fallback) | 100% |
| API errors | 0% |
| Decisions the guardrails overrode | 20% (8 of 40) |
| Final action same as the RecoverX policy | 67.5% |
| Latency per transaction (two LLM calls) | 14.1 s median |
| Expected recovery: agents / RecoverX policy / naive retry | 48.75% / 52.35% / 45.37% |

### What I learned

- **My first evaluation was biased.** It reported a 44.62% uplift, but it gave the naive strategy a flat 25% success chance while RecoverX's chance was computed differently. Scored fairly, my original rules were 4.75% *worse* than retrying everything, mainly because they sent 44% of transactions to human review.
- **The guardrails cost 2.67% of revenue.** That is the price of the safety rules, and I think it is worth paying.
- **Most of RecoverX's gain depends on assumptions.** It comes from matching the action to the failure reason. With the assumed action bonuses switched off, RecoverX is only 0.71% better than naive retry. In a real system those effects would have to be measured with A/B tests.
- **The LLM agents do not beat simple rules here.** They beat naive retry, but trail the rule-based policy, which is free and instant. All 8 guardrail overrides came from one rule ("escalate if the ML probability is below 30%"), the same kind of rule that made Rules v1 lose revenue. So the rules make the decision, and the LLM's value is the written diagnosis for each case.

---

## Components

### 1. Synthetic dataset

`data/generate_dataset.py` creates 50,000 transactions with Faker and NumPy: amount, payment method, status, failure reason, customer age and tenure, payment history, lifetime value, recovery attempts, time since failure, contact permission and the recovery outcome.

Each failed transaction also gets a ground-truth recovery chance (`true_recovery_probability`), which is what the `recovered` outcome is drawn from. The generator uses fixed seeds and a fixed start date, so it produces the same file every time.

```bash
python data/generate_dataset.py
python ml/eda.py              # failure and recovery patterns
```

### 2. ML recovery model

`ml/train_model.py` compares Logistic Regression and Random Forest and keeps the better one. The saved model is Logistic Regression, with **0.75 ROC-AUC** on the held-out 20%.

For context, even a perfect model that knew the true recovery chance would only reach about 0.81 on the same test set, because outcomes are random draws from that chance.

```bash
python ml/train_model.py
```

Example output:

```json
{"recovery_probability": 73.81, "recovery_level": "HIGH"}
```

### 3. Diagnosis Agent (LLM)

`agents/diagnosis_agent.py` asks the LLM why the payment failed, given the failure reason, payment method, customer history, time since failure, recovery attempts, contact permission and the ML probability. It returns structured JSON:

```json
{
  "diagnosis": "Payment failed due to a bank decline...",
  "recovery_potential": "HIGH",
  "key_factors": ["bank_declined", "strong payment history", "high customer lifetime value"],
  "recommended_strategy": "ALTERNATIVE_PAYMENT"
}
```

If the LLM returns invalid output or the API fails, a rule-based fallback answers instead, and the result is marked `"source": "fallback"`.

### 4. Decision Agent (LLM)

`agents/decision_agent.py` chooses one of `RETRY`, `ALTERNATIVE_PAYMENT`, `REMINDER`, `DISCOUNT`, `ESCALATE` or `DO_NOT_CONTACT` from the transaction, the ML prediction and the diagnosis:

```json
{"action": "ALTERNATIVE_PAYMENT", "confidence": 0.92, "reason": "Bank decline suggests using another payment method.", "source": "llm"}
```

It is validated and has the same kind of fallback.

Both agents only ever see the fields known when a payment fails ([`agents/agent_input.py`](agents/agent_input.py)). Earlier versions passed whole CSV rows to the LLM, including the `recovered` outcome column, so the agent could see the answer.

### 5. Guardrail engine

`agents/guardrails.py` is deliberately deterministic. I did not want an LLM to trigger a payment action without a check. It:

- forces `DO_NOT_CONTACT` if the customer has not allowed contact;
- escalates after 3 recovery attempts, and above Rs 50,000;
- blocks automatic discounts above Rs 20,000;
- escalates when the ML probability is below 30%;
- rejects any action that isn't on the allowed list.

### 6. Action executor

`agents/action_executor.py` performs the approved action (simulated: a retry, alternative payment options, a reminder, a 5% discount, or a hand-off to human review) and records it with a timestamp.

---

## How the simulation is kept fair

`simulation/recovery_simulator.py` and `simulation/baseline_comparison.py` compare strategies on all 11,043 failed and abandoned transactions.

- **Ground truth is hidden from the strategies.** Every strategy is scored against the ground-truth recovery chance, which no strategy ever sees.
- **One outcome model for everyone.** [`simulation/outcome_model.py`](simulation/outcome_model.py) turns an action and that chance into a success chance, and scores every strategy with the same function.
- **Shared random draws.** Every strategy uses the same draw per transaction, so a strategy can only win by choosing better actions.
- **Expected values, not lucky draws.** Headline numbers are expected values (success chance × amount collected), so they have no sampling noise. A discount counts as collecting 95% of the amount.
- **The assumptions are reported.** The action effects are assumptions (for example, that an alternative payment method helps a bank decline more than a retry does), so every result is also reported with the failure-specific bonuses switched off.

The RecoverX policy ([`simulation/policies.py`](simulation/policies.py)) applies the hard guardrails, then picks the action with the highest expected recovered revenue, using the ML model's predicted probability.

```bash
python simulation/recovery_simulator.py
python simulation/baseline_comparison.py
python analytics/metrics.py
```

---

## LLM agent evaluation

The simulation uses the rule-based policy, so it says nothing about the LLM agents. [`evaluation/agent_eval.py`](evaluation/agent_eval.py) measures them directly. On a fixed random sample of failed transactions it runs the full path (ML prediction, Diagnosis Agent, Decision Agent, guardrails) with real LLM calls, and records:

- whether each answer came from the LLM or its fallback;
- how often the guardrails overrode it;
- how often it agreed with the RecoverX policy;
- latency;
- expected revenue under the same outcome model.

Rate-limit errors are retried instead of being counted as fallbacks.

```bash
python evaluation/agent_eval.py --n 40     # needs GROQ_API_KEY; 2 LLM calls per transaction
```

---

## Dashboard

`dashboard/app.py` is a Streamlit dashboard showing:

- revenue at risk and recovered revenue;
- recovery by failure reason and by payment method;
- the action mix;
- RecoverX against the baselines.

Its **Live RecoverX Agent** tab runs the whole workflow on a transaction you pick: ML prediction, diagnosis, decision, guardrails and the final action.

```bash
streamlit run dashboard/app.py
```

---

## Running it locally

```bash
git clone https://github.com/Ravi-Ratna-66/RazorPay-Buildathon.git
cd RazorPay-Buildathon
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
echo GROQ_API_KEY=your-key > .env   # only needed for the LLM agents
python main.py                   # one transaction through the full pipeline
```

---

## Testing

```bash
pytest -v                        # 22 tests
```

The tests cover the ML prediction, guardrails, action executor, the outcome model (bonuses, caps, discount cost), the policies (guardrails first, suited actions, discount limit), that all strategies are scored with the same outcome model, and that the LLM agents never see outcome columns.

GitHub Actions runs them on every push, re-runs the simulation, and checks that it reproduces the committed results.

---

## Limitations

- **The data is synthetic,** and the action effects in the outcome model are assumptions, not measurements.
- **The LLM evaluation used 40 transactions,** so treat it as indicative.
- **The ML model doesn't use `recovery_attempts`.** That field is known when a payment fails and affects the true recovery chance, so adding it is the next thing I would try.
- **The 30% escalation guardrail** is the main reason the LLM path trails the rule-based policy. Whether low-probability cases should go to a person is a business decision, so I left it in.

---

## Project structure

```
RazorPay-Buildathon/
├── agents/
│   ├── agent_input.py        # what the LLM agents may see
│   ├── diagnosis_agent.py
│   ├── decision_agent.py
│   ├── guardrails.py
│   └── action_executor.py
├── analytics/metrics.py
├── dashboard/app.py
├── data/
│   ├── generate_dataset.py
│   └── *.png                 # EDA charts
├── evaluation/agent_eval.py
├── ml/
│   ├── eda.py
│   ├── train_model.py
│   ├── predict.py
│   └── recovery_model.pkl
├── results/
│   ├── simulation_summary.json
│   └── agent_eval.json
├── simulation/
│   ├── outcome_model.py      # shared outcome model
│   ├── policies.py           # RecoverX, rules v1, naive retry
│   ├── recovery_simulator.py
│   └── baseline_comparison.py
├── tests/
├── .github/workflows/ci.yml
├── main.py
├── pytest.ini
└── requirements.txt
```

## Tech stack

Python · scikit-learn · Groq API (`openai/gpt-oss-120b`) · Pandas · NumPy · Faker · Streamlit · Plotly · Pytest · GitHub Actions
