"""
Measure the LLM agents (Diagnosis + Decision) on real calls.

For a fixed random sample of failed/abandoned transactions, run the full
agent path (ML prediction -> Diagnosis Agent -> Decision Agent ->
guardrails) and record, per transaction:

  - whether each agent's answer came from the LLM or its rule fallback
    (invalid JSON, invalid action, or an API error);
  - whether the guardrails overrode the LLM's action;
  - whether the LLM agreed with the RecoverX expected-value policy;
  - latency of the two LLM calls;
  - the expected revenue of the final action, scored with the same
    outcome model and ground truth as the simulation, next to RecoverX's
    policy and naive retry on the same transactions.

Rate-limit errors are retried after a pause instead of being counted as
fallbacks. Needs GROQ_API_KEY in .env. Costs 2 LLM calls per transaction.

Run from the repository root:
    python evaluation/agent_eval.py --n 40
"""
import argparse
import contextlib
import io
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from agents.decision_agent import MODEL_NAME, decide_recovery_action  # noqa: E402
from agents.diagnosis_agent import diagnose_transaction  # noqa: E402
from agents.guardrails import validate_action  # noqa: E402
from ml.predict import predict_recovery  # noqa: E402
from simulation.outcome_model import expected_revenue  # noqa: E402
from simulation.policies import naive_policy, recoverx_policy  # noqa: E402

DATA_PATH = "data/transactions.csv"
OUTPUT_PATH = "results/agent_eval.json"
RATE_LIMIT_MARKERS = ("429", "rate_limit", "rate limit")


def call_quietly(fn, *args):
    """Run an agent, capturing what it prints (its error messages)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args)
    return result, buf.getvalue()


def run_agents(transaction, prediction, max_retries=4, pause_s=30):
    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        diagnosis, log1 = call_quietly(diagnose_transaction, transaction, prediction)
        decision, log2 = call_quietly(decide_recovery_action, transaction, prediction, diagnosis)
        elapsed = time.perf_counter() - start
        logs = (log1 + log2).lower()
        if any(m in logs for m in RATE_LIMIT_MARKERS) and attempt < max_retries:
            print(f"    rate limited, waiting {pause_s}s")
            time.sleep(pause_s)
            continue
        return diagnosis, decision, elapsed, logs
    return diagnosis, decision, elapsed, logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=40, help="transactions to evaluate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between transactions")
    args = parser.parse_args()

    df = pd.read_csv(DATA_PATH)
    df = df[df["payment_status"].isin(["failed", "abandoned"])]
    sample = df.sample(n=args.n, random_state=args.seed)

    rows = []
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        txn = row.to_dict()
        prediction = predict_recovery(txn)
        diagnosis, decision, elapsed, logs = run_agents(txn, prediction)
        guard = validate_action(txn, prediction, decision)

        p = prediction["recovery_probability"] / 100
        reason, amount = txn["failure_reason"], float(txn["amount"])
        true_p = float(txn["true_recovery_probability"])
        policy_action = recoverx_policy(
            p, reason, int(txn["recovery_attempts"]), amount, bool(txn["contact_allowed"])
        )
        naive_action = naive_policy(bool(txn["contact_allowed"]))

        rows.append({
            "transaction_id": txn["transaction_id"],
            "failure_reason": reason,
            "diagnosis_source": diagnosis.get("source"),
            "decision_source": decision.get("source"),
            "api_error": "error" in logs,
            "decision_action": decision.get("action"),
            "final_action": guard["final_action"],
            "guardrail_override": guard["final_action"] != decision.get("action"),
            "policy_action": policy_action,
            "agrees_with_policy": guard["final_action"] == policy_action,
            "latency_s": round(elapsed, 2),
            "expected_revenue_agent": expected_revenue(guard["final_action"], true_p, reason, amount),
            "expected_revenue_policy": expected_revenue(policy_action, true_p, reason, amount),
            "expected_revenue_naive": expected_revenue(naive_action, true_p, reason, amount),
        })
        print(f"[{i}/{args.n}] {reason:<22} decision={decision.get('action'):<20} "
              f"final={guard['final_action']:<20} {decision.get('source')} {elapsed:.1f}s")
        time.sleep(args.pause)

    r = pd.DataFrame(rows)
    llm_ok = r[r["decision_source"] == "llm"]
    at_risk = float(sample["amount"].sum())

    def rate(series):
        return round(float(series.mean()), 4) if len(series) else None

    summary = {
        "model": MODEL_NAME,
        "transactions": int(len(r)),
        "seed": args.seed,
        "diagnosis_llm_rate": rate(r["diagnosis_source"] == "llm"),
        "decision_llm_rate": rate(r["decision_source"] == "llm"),
        "api_error_rate": rate(r["api_error"]),
        "guardrail_override_rate": rate(llm_ok["guardrail_override"]),
        "agreement_with_policy": rate(llm_ok["agrees_with_policy"]),
        "latency_p50_s": round(statistics.median(r["latency_s"]), 2),
        "latency_max_s": round(float(r["latency_s"].max()), 2),
        "expected_recovery_rate": {
            "agents": round(float(r["expected_revenue_agent"].sum()) / at_risk, 4),
            "recoverx_policy": round(float(r["expected_revenue_policy"].sum()) / at_risk, 4),
            "naive_retry": round(float(r["expected_revenue_naive"].sum()) / at_risk, 4),
        },
        "decision_action_distribution": r["decision_action"].value_counts().to_dict(),
        "notes": (
            "Rates over all sampled transactions, except guardrail_override_rate and "
            "agreement_with_policy, which use only decisions that came from the LLM. "
            "Expected revenue uses the simulation's outcome model (assumed action effects) "
            "and ground-truth recovery chances the agents never see."
        ),
    }

    Path(OUTPUT_PATH).parent.mkdir(exist_ok=True)
    Path(OUTPUT_PATH).write_text(json.dumps({"summary": summary, "records": rows}, indent=2, default=str))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
