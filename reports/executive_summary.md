# Executive Summary — Sales & Demand Forecast

**Prepared for:** Retail Store Manager / Operations & Finance Leadership  
**Business Dataset:** Sample Superstore (4 complete years: Jan 2015 – Dec 2018; 9,993 cleaned order lines, 5,009 orders, \$2.30M gross revenue)  
**Forecast Period:** Next 6 months following the latest recorded data (**Jan 2019 – Jun 2019**) & next 12 weeks (**Jan 6 – Mar 24, 2019**)

---

## 1. Headline Forecast

| Planning Horizon | Selected Model | Expected Revenue | 80% Planning Range | 95% Range | Prior-Year Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Next 6 Months (Jan–Jun 2019)** | `SARIMA(0,1,1)(0,1,1,12)` | **\$346,124** | **\$225,402 – \$466,847** | \$161,495 – \$530,754 | \$256,909 (H1 2018) |
| **Next 12 Weeks (Jan 6–Mar 24)** | `RidgeCalendar` | **\$136,573** | **\$46,739 – \$226,406** | — | — |

> **What does the accuracy mean in plain English?**  
> On the **unseen 2018 test year** (12 months the model never saw during training), our monthly `SARIMA` forecast was off by **±\$13,004/month on average (21.3% WMAPE)** with almost no systematic tilt (**+\$1,428 bias** — slightly conservative vs. reality). Across multiple expanding-origin cross-validation windows, it averaged **20.9% WMAPE (\$11,088 MAE)**, beating the `SeasonalNaive` baseline (**25.3% WMAPE, -\$10,334 under-forecast bias**) and dramatically outperforming a naive carry-forward forecast (**64.6% WMAPE**).

### Monthly Revenue Plan (Jan–Jun 2019)

| Month | Expected Forecast | 80% Low | 80% High | Operational Signal |
| :--- | ---: | ---: | ---: | :--- |
| **Jan 2019** | **\$52,483** | \$32,462 | \$72,504 | Post-holiday step-down from Dec (\$83.8K) |
| **Feb 2019** | **\$38,183** | \$18,121 | \$58,244 | **Annual trough** — ideal window for promos & stock audits |
| **Mar 2019** | **\$72,875** | \$52,774 | \$92,976 | **+91% rebound vs. Feb** — Q1 procurement surge |
| **Apr 2019** | **\$54,764** | \$34,623 | \$74,904 | Moderate Q2 pacing |
| **May 2019** | **\$63,286** | \$43,106 | \$83,466 | Steady expansion |
| **Jun 2019** | **\$64,534** | \$44,315 | \$84,754 | Strong Q2 close |

---

## 2. Key Business Insights from Historical Data

1. **Strong multi-year growth momentum:** Annual sales rose from **\$484.0K (2015)** and **\$470.5K (2016, -2.8%)** to **\$609.2K (2017, +29.5%)** and **\$733.2K (2018, +20.4%)** — an accelerating business where naive year-ago baselines consistently under-predict demand.
2. **Pronounced seasonality (Nov–Dec surge vs. Feb lull):** Across 4 years, **November** averages **\$88.1K (index 184)** and **December** averages **\$81.3K (index 170)** — **+77% above a typical month**. By contrast, **February** averages just **\$14.9K (index 31)**.
3. **Revenue ≠ Profit across categories:**
   * **Technology:** \$836.2K sales (**17.4% profit margin**, \$145.5K profit) — primary profit engine.
   * **Office Supplies:** \$719.0K sales (**17.0% profit margin**, \$122.5K profit) — steady, high-margin core.
   * **Furniture:** \$741.7K sales (**only 2.5% profit margin**, \$18.5K profit) — heavy discounting erodes margins despite nearly matching Office Supplies in revenue.
4. **Hidden return-rate hotspot in the West region:** Embedded return records (296 unique orders / 800 order lines = **\$180.5K, or 7.9% of gross sales**) reveal that **West** leads revenue (\$725.5K, 14.9% margin) **yet drives 59.5% of all returned dollars** (**14.8% return rate**, vs. 2.8% Central, 4.4% South, 6.1% East).

---

## 3. Category Outlook & Reconciliation Note

| Category | Selected Model | 6-Month Forecast (Jan–Jun 2019) | Holdout WMAPE | Planning Note |
| :--- | :--- | ---: | ---: | :--- |
| **Technology** | `RidgeCalendar` | **\$121,840** | 31.2% | High variance from lump-sum B2B hardware orders |
| **Office Supplies** | `HoltWinters` | **\$81,572** | 29.2% | Holdout showed -\$5.3K/mo under-forecast bias |
| **Furniture** | `SeasonalNaive` | **\$68,756** | 20.9% | Strong seasonal predictability |
| **Sum of Categories (Bottom-Up)** | — | **\$272,167** | **21.0%** *(test)* | -\$73,957 (-21.4%) below direct total |
| **Direct Total Forecast** | `SARIMA` | **\$346,124** | **21.3%** *(test)* | Captures combined 2017–2018 growth trend |

> **How should managers use the gap?** Use **\$346K (direct total)** for **top-line cash-flow planning** (since individual category models carry conservative negative biases on small series), while using the **\$272K bottom-up mix** (45% Technology / 30% Office Supplies / 25% Furniture) to **proportionally allocate purchasing budgets** across departments.

---

## 4. Recommended Action Plan

* **Inventory & Procurement**
  * **Pre-position stock by late February** ahead of the sharp **March rebound (\$72.9K expected, +91% over Feb)** — especially high-margin Technology and replenishment Office Supplies.
  * **Use the 80% Upper Bound as safety stock guidance** for top-selling SKUs, and apply tighter order caps on low-margin **Furniture (2.5% margin)** while reviewing discount approvals.
  * **Audit Q4 procurement starting in September/October** (historically 161%–184% monthly demand indices).
* **Cash Flow & Budgeting**
  * Budget **conservative operating commitments** against the **80% Low (\$225K H1)** rather than the expected midpoint (\$346K) so fixed costs stay covered even during slower months like February.
  * Investigate the **West region's 14.8% return rate (\$107.5K)** — cutting West returns in half would recover ~\$54K in net realized revenue without acquiring a single new customer.
* **Staffing & Operations**
  * Schedule **preventive maintenance, cycle counts, and staff cross-training in January–February**, then add flexible shift coverage for the **March surge** and **Sep–Dec peak season**.

---

## 5. Assumptions, Risks & Limitations

* **Historical horizon:** The source dataset ends on **2018-12-30**; forecasts illustrate the immediate following period (**Jan–Jun 2019**), not current-year macro conditions.
* **Small monthly sample (48 points):** Individual bulk B2B purchases create spikes (e.g., high single-month error in Feb 2018 at 71% APE and May 2018 at 52% APE) that cannot be predicted purely from historical sales totals.
* **Unobserved business drivers:** Upcoming promotions, pricing/discount changes, stockouts, competitor actions, and macro shocks are not present in this dataset.
* **Recommended cadence:** Re-run `python -m src.pipeline` monthly as new closed-month sales arrive and monitor rolling 3-month WMAPE/Bias; trigger recalibration if |Bias| exceeds 15% for two consecutive quarters.
