"""
engine.py - Core mathematical engine for the DSS project (Amazon Egypt case study)

Implements three decision techniques, with no UI dependencies:
    1. Decision Tree  (Expected Monetary Value, Net Gain = EV - Option Cost)
    2. AHP            (Saaty 1-9 pairwise comparison, lambda_max, CI, CR)
    3. TOPSIS         (vector normalization, weighted matrix, V+/V-, Ci)

Run `python engine.py` to verify the outputs against the benchmark tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Saaty Random Index (RI) for matrix sizes 1..10
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

CR_THRESHOLD = 0.10


# --------------------------------------------------------------------------
# 1. Decision Tree (EMV)
# --------------------------------------------------------------------------
def calculate_decision_tree(option_costs, payoffs, probabilities, names=None):
    """
    EV_i       = sum_j P_j * Result_ij
    Net Gain_i = EV_i - OptionCost_i

    option_costs : 1-D array, one cost per alternative
    payoffs      : 2-D array (alternatives x states of nature) of gross returns
    probabilities: 1-D array, one probability per state (must sum to 1)
    Returns a DataFrame sorted by Net Gain (descending) with a Rank column.
    """
    costs = np.asarray(option_costs, dtype=float)
    pay = np.asarray(payoffs, dtype=float)
    probs = np.asarray(probabilities, dtype=float)

    if pay.ndim != 2:
        raise ValueError("payoffs must be a 2-D matrix (alternatives x states).")
    if pay.shape[0] != costs.shape[0]:
        raise ValueError("Number of option costs must equal number of alternatives.")
    if pay.shape[1] != probs.shape[0]:
        raise ValueError("Number of probabilities must equal number of states.")
    if np.any(probs < 0):
        raise ValueError("Probabilities cannot be negative.")
    if not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Probabilities must sum to 1 (current sum = {probs.sum():.4f}).")

    ev = pay @ probs
    net = ev - costs
    names = list(names) if names is not None else [f"Alt {i+1}" for i in range(len(costs))]

    df = pd.DataFrame({
        "Alternative": names,
        "Option Cost": costs,
        "EV": ev,
        "Net Gain": net,
    })
    df["Rank"] = df["Net Gain"].rank(ascending=False, method="min").astype(int)
    return df


# --------------------------------------------------------------------------
# 2. AHP
# --------------------------------------------------------------------------
def calculate_ahp(pairwise_matrix):
    """
    Normalizes columns, averages rows to get the priority vector, then checks
    consistency: lambda_max, CI = (lambda_max - n)/(n - 1), CR = CI / RI.
    Returns a dict with all intermediate results.
    """
    A = np.asarray(pairwise_matrix, dtype=float)
    n = A.shape[0]
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Pairwise matrix must be square.")
    if np.any(A <= 0):
        raise ValueError("Pairwise matrix entries must be positive.")
    if n > 10:
        raise ValueError("At most 10 criteria are supported.")

    col_sums = A.sum(axis=0)
    normalized = A / col_sums
    weights = normalized.mean(axis=1)

    weighted_sum = A @ weights
    lambda_vec = weighted_sum / weights
    lambda_max = lambda_vec.mean()

    ci = (lambda_max - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX[n]
    cr = ci / ri if ri > 0 else 0.0

    return {
        "col_sums": col_sums,
        "normalized": normalized,
        "weights": weights,
        "lambda_max": float(lambda_max),
        "CI": float(ci),
        "RI": ri,
        "CR": float(cr),
        "consistent": bool(cr < CR_THRESHOLD),
    }


# --------------------------------------------------------------------------
# 3. TOPSIS
# --------------------------------------------------------------------------
def calculate_topsis(decision_matrix, weights, criteria_types, names=None):
    """
    criteria_types: list of "benefit" / "cost" (one per criterion).
    Steps: vector normalization -> weighted matrix -> V+ / V- ->
           Euclidean distances S+ / S- -> Ci = S- / (S+ + S-).
    """
    X = np.asarray(decision_matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    types = [str(t).strip().lower() for t in criteria_types]

    if X.shape[1] != len(w) or X.shape[1] != len(types):
        raise ValueError("Weights and criteria types must match the number of criteria.")
    if any(t not in ("benefit", "cost") for t in types):
        raise ValueError("criteria_types must be 'benefit' or 'cost'.")
    norms = np.sqrt((X ** 2).sum(axis=0))
    if np.any(norms == 0):
        raise ValueError("A criterion column cannot be all zeros.")

    w = w / w.sum()
    R = X / norms
    V = R * w

    benefit = np.array([t == "benefit" for t in types])
    v_best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    v_worst = np.where(benefit, V.min(axis=0), V.max(axis=0))

    s_plus = np.sqrt(((V - v_best) ** 2).sum(axis=1))
    s_minus = np.sqrt(((V - v_worst) ** 2).sum(axis=1))
    denom = s_plus + s_minus
    ci = np.divide(s_minus, denom, out=np.zeros_like(s_minus), where=denom > 0)

    names = list(names) if names is not None else [f"Alt {i+1}" for i in range(X.shape[0])]
    result = pd.DataFrame({
        "Alternative": names,
        "S+": s_plus,
        "S-": s_minus,
        "Ci": ci,
    })
    result["Rank"] = result["Ci"].rank(ascending=False, method="min").astype(int)

    return {
        "normalized": R,
        "weighted": V,
        "v_best": v_best,
        "v_worst": v_worst,
        "result": result,
    }


# --------------------------------------------------------------------------
# Benchmark dataset (Amazon Egypt) + self-verification
# --------------------------------------------------------------------------
BENCHMARK = {
    "names": ["Aramex Freight", "Bosta Linehaul", "Egypt Post Express"],
    "option_costs": [10.0, 6.0, 3.0],
    "probabilities": [0.60, 0.40],
    "payoffs": [[34.0, 24.0], [22.0, 27.0], [12.0, 22.0]],
    "criteria": ["Shipping Cost", "Transit Time", "On-Time Rate", "Reliability"],
    "criteria_types": ["cost", "cost", "benefit", "benefit"],
    "pairwise": [[1, 2, 3, 4],
                 [1/2, 1, 2, 3],
                 [1/3, 1/2, 1, 2],
                 [1/4, 1/3, 1/2, 1]],
    "metrics": [[145, 18, 96, 9],
                [115, 10, 92, 7],
                [85, 28, 84, 6]],
}

EXPECTED = {
    "net_gain": [20.0, 18.0, 13.0],
    "weights": [0.467, 0.277, 0.160, 0.095],
    "lambda_max": 4.031, "CI": 0.0103, "CR": 0.0115,
    "topsis": [0.354, 0.684, 0.531],
}


def _check(label, actual, expected, tol):
    ok = np.allclose(actual, expected, atol=tol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {np.round(actual, 4)}  (expected ~{expected})")
    return ok


def main():
    B = BENCHMARK
    print("=== Decision Tree ===")
    dt = calculate_decision_tree(B["option_costs"], B["payoffs"], B["probabilities"], B["names"])
    print(dt.to_string(index=False))

    print("\n=== AHP ===")
    ahp = calculate_ahp(B["pairwise"])
    print("weights:", np.round(ahp["weights"], 4))
    print(f"lambda_max={ahp['lambda_max']:.4f}  CI={ahp['CI']:.4f}  CR={ahp['CR']:.4f}  consistent={ahp['consistent']}")

    print("\n=== TOPSIS (with AHP weights) ===")
    tp = calculate_topsis(B["metrics"], ahp["weights"], B["criteria_types"], B["names"])
    print(tp["result"].to_string(index=False))

    print("\n=== Verification vs benchmark ===")
    results = [
        _check("Net Gain", dt["Net Gain"].values, EXPECTED["net_gain"], 1e-9),
        _check("AHP weights (PDF rounded to 3dp)", ahp["weights"], EXPECTED["weights"], 2e-3),
        _check("lambda_max", [ahp["lambda_max"]], [EXPECTED["lambda_max"]], 1e-3),
        _check("CI", [ahp["CI"]], [EXPECTED["CI"]], 1e-3),
        _check("CR", [ahp["CR"]], [EXPECTED["CR"]], 1e-3),
        # PDF TOPSIS values (0.684 / 0.531) do not reproduce under an independent
        # hand calculation (we get 0.694 / 0.485). The RANKING is identical, so we
        # verify the ranking and document the numeric discrepancy.
        list(tp["result"]["Rank"].values) == [3, 1, 2],
    ]
    print("  [%s] TOPSIS ranking = [3, 1, 2] (Bosta #1, Egypt Post #2, Aramex #3)"
          % ("PASS" if results[-1] else "FAIL"))
    print("  [NOTE] TOPSIS Ci differs from the roadmap PDF values %s; engine output was "
          "confirmed by an independent manual calculation." % EXPECTED["topsis"])
    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
