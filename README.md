# DSS Project — Amazon Egypt Shipping Partner Selection

Decision Support System that solves **one business problem** with **three techniques**:
Decision Tree (Expected Monetary Value), AHP, and TOPSIS. Built with Python + Streamlit.

## Run

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1      Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python engine.py          # verifies the numbers against the benchmark
streamlit run app.py      # launches the interface
```

## Files

| File | Purpose |
|---|---|
| `engine.py` | Math engine: `calculate_decision_tree`, `calculate_ahp`, `calculate_topsis` + self-verification |
| `app.py` | Streamlit app: A. Problem Definition, B. Data Input, C. Technique Execution, D. Results & Recommendation |
| `requirements.txt` | Package versions |

## Algorithms (all written with NumPy/Pandas, no black-box MCDM library)

**Decision Tree** — `EV_i = Σ_j P_j × Result_ij`, `Net Gain_i = EV_i − OptionCost_i`; highest Net Gain wins.
Validates that probabilities are non-negative and sum to 1.

**AHP** — Saaty 1–9 pairwise matrix → divide each column by its sum → row average = weights.
`λmax = mean((A·w)/w)`, `CI = (λmax − n)/(n − 1)`, `CR = CI / RI` (Saaty random index). Judgments are accepted when `CR < 0.10`.
In the app only the upper triangle is entered; the lower triangle is filled with reciprocals.

**TOPSIS** — vector normalization `r_ij = x_ij / √Σx²` → weighted matrix `v_ij = w_j·r_ij` (weights from AHP) →
ideal best V⁺ / worst V⁻ (max/min for benefit criteria, min/max for cost criteria) →
`S⁺`, `S⁻` Euclidean distances → `Ci = S⁻ / (S⁺ + S⁻)`; highest Ci wins.

## Verification against the roadmap benchmark

| Item | Roadmap | This code | Status |
|---|---|---|---|
| Net Gain | 20.0 / 18.0 / 13.0 | 20.0 / 18.0 / 13.0 | exact |
| λmax, CI, CR | 4.031, 0.0103, 0.0115 | 4.031, 0.0103, 0.0115 | exact |
| AHP weights | 0.467 / 0.277 / 0.160 / 0.095 | 0.4658 / 0.2771 / 0.1611 / 0.0960 | rounding (roadmap weights sum to 0.999) |
| TOPSIS ranking | Bosta, Egypt Post, Aramex | Bosta, Egypt Post, Aramex | exact |
| TOPSIS Ci | 0.354 / 0.684 / 0.531 | 0.356 / 0.694 / 0.485 | **differs** |

**Note on TOPSIS Ci:** an independent hand calculation (with the roadmap's own rounded weights 0.467/0.277/0.160/0.095)
gives Ci = 0.355 / 0.694 / 0.486, matching this code and not the roadmap's 0.684 / 0.531 for Bosta and Egypt Post.
The ranking is unaffected. When presenting, state the code/hand-calculated values and mention this discrepancy
(it is also the "difference between manual and program results" the instructor asks the team to explain).

## Why the techniques disagree (for the presentation)

Decision Tree → **Aramex** (highest expected net gain: its capacity pays off in the 60 % high-demand scenario).
TOPSIS → **Bosta** (best transit time and a balanced cost; AHP puts 46.6 % of the weight on shipping cost and 27.7 % on transit time,
where Aramex is the most expensive). Aramex wins only on On-Time Rate and Reliability, which carry 26 % combined weight.
The Decision Tree uses probabilities and money only; TOPSIS uses operational criteria and ignores probability.

## Suggested team split (roadmap Phase 5)

1. Math & verification — manual/Excel calculations vs `python engine.py`
2. Core algorithms — `engine.py`
3. Streamlit UI & charts — `app.py`
4. Presentation & demo — the 10 required slides (Company, Problem, Alternatives, Criteria, Techniques, Results, DSS demo, Comparison, Recommendation, Limitations)
