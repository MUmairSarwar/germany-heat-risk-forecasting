# Operational monitoring and learning guide

## Business purpose and scope

A transport planner, workforce coordinator or energy analyst needs to know both the forecast and whether the forecasting process is behaving reliably. This upgrade adds review flags, calendar-safe features, rolling error and coverage evaluation, classifier reliability bins and illustrative decision costs. It does not estimate demand, lost productivity or avoided financial losses, because those outcomes are absent from this dataset.

The existing daily DWD ingestion remains. Missing dates are now restored before lagging, preventing a later observation from being silently labelled as tomorrow. Duplicate, non-calendar and timezone-aware feature dates fail explicitly. The interval helper now returns the exact finite-sample order statistic and rejects empty, nonfinite or insufficient residual samples. Historical published predictions and metrics remain unchanged; rerunning training can produce different results after these corrections.

## Architecture

DWD archives → cleaning → complete daily calendar → lagged features → chronological training/validation → archived predictions → validated monitoring → CSV/JSON/report/chart and CI artifact.

The monitoring module also runs offline directly against the checked-in historical predictions. It does not need model deserialization or a live data connection.

## Reproduce

For the tested versions, install with python -m pip install -e . -c constraints-reproduce.txt and run:

~~~bash
python -m unittest discover -s tests -v
python -m heatrisk.cli demo --output-dir /tmp/heat-demo
python -m heatrisk.monitoring --as-of 2026-11-30 --output-dir /tmp/heat-monitor
~~~

The fixed as-of date reproduces this review. For a new operational review, supply the actual review date. STALE_EVALUATION_DATA describes the age of the evaluated archive, not DWD's present publication delay.

Run heat-risk run --output-dir /tmp/new-heat-run to download current observations and train again without overwriting the published outputs. This separate command requires network access. No new live-data training results are claimed in this upgrade.

The published upgrade passed 25 tests on the GitHub runner. CI runs existing and new tests, a synthetic train/predict integration test, the dashboard smoke test and the real archived-prediction monitor. It reconciles the old aggregate MAE, coverage and counts, then publishes a downloadable monitoring artifact. The same workflow is manually runnable in Actions. No daily schedule or external warning delivery is enabled: a frozen archive should not be advertised as a live forecast service.

## Walk through the mathematics

For each target date D, issuance is assumed at the end of D-1. With a one-day reporting delay, observed labels through D-2 are eligible. Only labels in the trailing 90-calendar-day window enter the adaptive residual sample. At least 30 labelled days are required. These are declared illustrative settings, not settings optimized on this archive.

For absolute residuals sorted as r_(1), ..., r_(n), the new radius is r_(k), with k = ceil((n+1)*0.8). If k exceeds n, a finite radius cannot be supplied by this rule and the helper rejects the request. A point forecast plus/minus that radius defines the exploratory adaptive interval. Serial dependence and changing weather mean that exchangeability-based coverage guarantees are not assumed.

The replay warms up on historical holdout labels, then updates after labels become available. It is valid as a declared sequential simulation under that delay assumption, but it is not a new independent holdout. It does not refit the original point forecasts. Aggregate comparisons use the same eligible rows for fixed and adaptive intervals. The monthly chart includes the fixed interval's full rows and adaptive warm-up omissions; consult the denominators.

The original classifier was class-weighted. Its numerical probabilities therefore need calibration assessment. Reliability bins compare mean predicted probability with observed event frequency; Brier score measures squared probability error. This upgrade diagnoses reliability without fitting another calibrator on the evaluation labels.

## Controls and interpretation

| Control | Rule | Interpretation |
|---|---|---|
| Calendar integrity | Unique midnight dates; restore missing daily feature rows | A one-row lag must mean one calendar day |
| Prediction integrity | Finite values, valid probabilities, ordered intervals, binary labels consistent with 30 C | Reject invalid evidence before reporting |
| Freshness | Evaluation age greater than two days | Archive unsuitable for a current status claim |
| Coverage review | Last 30 calendar days, at least 20 records, fixed coverage below 70% | Illustrative undercoverage trigger |
| Error review | Recent 30-day MAE exceeds preceding 90-day MAE by 25%; at least 20 and 60 records | Investigation prompt, not proof of drift |
| Planning review | Existing classifier flag or fixed upper interval reaches 30 C | Research screening only; not an official warning |

Thresholds are illustrative governance settings. Seasonality, sparse dates and model changes can explain error increases. No hypothesis-test significance or causal conclusion is asserted. Temperature alone does not represent humidity, exposure or vulnerability. Official DWD warning services remain separate.

The decision scenarios vary probability thresholds and relative missed-day costs. They expose the cost of false alarms versus misses; the arbitrary weights are not euros or estimates of health harm. Choosing a threshold on these results would require new prospective validation.

## Output dictionary

| File | Contents |
|---|---|
| summary.json | Counts, matched coverage/width, errors, confusion counts, settings, flags, source hash and package versions |
| replay.csv | Issuance dates, label cutoffs, eligible history, adaptive intervals and retrospective outcomes |
| monthly.csv | Monthly sample counts, MAE and coverage with adaptive denominator |
| reliability.csv | Probability bins, counts, mean probability and observed event rate |
| decision_scenarios.csv | Thresholds, misses, false alarms and illustrative weighted loss |
| monitoring.svg | Monthly coverage and reliability diagram |
| executive_report.md | Results and limitations in readable form |

## Independent practice

1. Python: verify true positives plus false negatives equals hot days and reconstruct Brier score.
2. Python: alter all labels on or after a selected target date. Confirm that its issued radius is unchanged.
3. SQL: import replay.csv into SQLite; group by substr(target_date,1,7) to calculate counts and mean absolute errors. Compare with monthly.csv.
4. SQL: count missing dates using a calendar table and a left join; explain why row count alone cannot detect gaps.
5. Change the delay to three days. Explain which labels disappear and compare interval width on matched eligible rows.
6. Compare the false-alarm and missed-day counts at 0.5 and 0.75. Explain why an apparently better weighted score is not evidence of customer savings.
7. Design a prospective trial with timestamped input availability, a locked decision rule, a new evaluation period and an escalation owner.

## Interview questions and answers

1. **What was the most important bug?** A positional shift could assign the next available observation to tomorrow when a calendar day was absent.
2. **How did you fix it?** Validate the daily index and restore missing dates before generating lags, rolling features and next-day targets.
3. **Why not fill missing temperatures with future values?** That can leak information unavailable at issuance. The calendar uses missing values, with learned feature imputation confined to training.
4. **What is the calibration correction?** Use the kth ordered absolute residual directly, rather than approximating that rank through a different empirical quantile convention.
5. **Does conformal prediction guarantee 80% here?** No; weather dependence, changing distributions and shared selection/calibration data prevent the standard interpretation.
6. **How do you prevent replay leakage?** Each interval uses only residual labels at or before an explicit cutoff before issuance, and tests mutate future labels to check invariance.
7. **Is the replay a fresh holdout?** No. It is exploratory sequential evaluation of archived forecasts and reuses earlier outcomes as they become available.
8. **Why report matched rows?** Different warm-up or missing-data denominators can create misleading aggregate comparisons.
9. **How do you assess probabilities?** With Brier score and reliability bins, alongside event counts; ranking metrics alone do not establish calibration.
10. **What does a drift flag mean?** It prompts investigation of increased errors. It does not establish statistical drift or distinguish it from seasonality.
11. **Why not enable daily warnings now?** The checked-in archive is stale and lacks operational availability guarantees. A scheduled warning would imply capabilities not validated here.
12. **What business value is demonstrated?** Traceable forecast QA and decision trade-offs that an analyst could integrate into planning; no measured commercial savings.
13. **What does CI verify?** Unit and regression checks, synthetic training/inference, dashboard generation and reconciliation against the real archived metrics.
14. **What is needed next?** Timestamped observations, operational forecast inputs, new prospective validation, calibrated probabilities, stakeholder-defined costs and a monitored deployment.

## Two-minute presentation

This project forecasts next-day maximum temperature and hot-day risk for Darmstadt using DWD observations. The original model performs better than persistence on its reported comparison days, but its nominal eighty-percent intervals covered only about seventy-one percent of the historical holdout. I preserved that negative finding.

My upgrade focuses on operational trust. I found that missing calendar dates could make a next-row shift represent the wrong forecast horizon. I corrected the calendar handling and added tests that change future observations to detect leakage.

I also added monitoring for data age, recent errors, interval coverage and probability reliability. An exploratory replay updates interval radii using only residuals available before issuance under an explicit reporting delay. It reports matched sample sizes and interval widths, so improved coverage cannot be presented without its cost.

For planning, I show how probability thresholds trade false alarms against missed hot days using illustrative relative costs. Those are not financial savings or official warning thresholds.

The engineering evidence includes reproducible CSV and JSON outputs, a dashboard, data validation and CI. This remains a single-station research system, not a warning service. The next step would be a prospective evaluation with real publication timestamps, new data and an operational owner.

## Professional wording

CV: Improved a DWD-based temperature forecasting project with calendar-safe feature engineering, independent prediction validation, delayed-label interval replay, rolling monitoring and reproducible CI reports; preserved and reconciled historical results.

LinkedIn: I extended my Darmstadt forecasting project with checks for missing dates, stale evaluation data, interval coverage and probability reliability. The work makes forecast limitations and planning trade-offs visible, including the historical interval undercoverage. It is an independent research project, not a deployed warning service.

## Employer connection — reviewed 30 November 2026

[Vattenfall Energy Forecasting Expert, Hamburg](https://careers.vattenfall.com/global/job/energy-forecasting-expert-in-hamburg-jid-53511) emphasizes forecast backtesting and monitoring, weather-data error analysis, Python services, testing and CI/CD. This upgrade demonstrates those engineering themes. Its requirement for several years of production-quality Python is a remaining experience gap; this portfolio does not substitute for it.

[suena Data Scientist Forecasting, Hamburg/remote](https://suena-energy.jobs.personio.de/job/2533530) emphasizes reliable forecasting workflows, non-stationary series, Python/SQL and usable visualizations. It asks for four or more years of forecasting experience and energy-market expertise. Treat it as a requirements benchmark and a stretch opportunity, not a claimed strong match.

Publication dates were not established, so these are not a verified last-ten-days application shortlist. No application or message was sent.

## Verified findings and files

The 558-row archive contains 35 missing calendar dates and ends on 16 August 2026. As of 30 November it is 106 days old. The replay has 527 eligible matched rows: fixed coverage is 72.11%, adaptive coverage is 79.89%; widths are 6.14 C and 7.18 C respectively. No statistical significance claim is made.

The original classifier catches 65 of 66 hot days with 58 false alarms. Reliability bins indicate overconfident probabilities in this archive, so the probabilities are not advertised as calibrated. Recent 30-day fixed coverage is 43.33%, and recent MAE is 3.29 C versus 2.39 C in the preceding 90 days. All three configured review flags trigger. These results justify further prospective evaluation, not operational deployment.

Modified files: features.py, modeling.py, CI workflow, README and existing data/model/methodology cards. Added files: monitoring.py, test_operations.py, this guide, reproduction constraints and the monitoring summary, monthly/reliability/scenario tables, report and SVG preview. The full per-date replay and PNG preview are in the CI artifact and can be regenerated.

The original dashboard, metrics, forecasts and trend outputs are preserved. No fresh DWD retraining was executed for this upgrade; tests exercise model training with synthetic data and monitoring with the real archived prediction table.
