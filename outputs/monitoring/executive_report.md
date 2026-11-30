# Heat-risk operational review

Archived forecast replay, not a live warning service.

| Measure | Result |
|---|---:|
| rows | 558 |
| missing_calendar_dates | 35 |
| mae_c | 2.2786055879573976 |
| fixed_coverage | 0.7114695340501792 |
| matched_days | 527 |
| fixed_matched_coverage | 0.7210626185958254 |
| adaptive_matched_coverage | 0.7988614800759013 |
| fixed_matched_width_c | 6.13953475269129 |
| adaptive_matched_width_c | 7.175432045656193 |
| true_positives | 65 |
| false_positives | 58 |
| false_negatives | 1 |

Monitoring flags: STALE_EVALUATION_DATA, RECENT_INTERVAL_UNDERCOVERAGE, ERROR_INCREASE_REVIEW

The replay uses only labels available before issuance under a one-day reporting delay. It does not retrain the point model or restore an untouched test set. Monthly fixed and adaptive plots have different warm-up denominators; use matched aggregate coverage for the direct comparison. Calendar gaps are reported rather than hidden.

Decision scenarios assign arbitrary relative weights to missed days and false alarms. They are exploratory, not operational thresholds selected on fresh data. Error increases can reflect seasonality or missing observations; they do not prove model drift. Data age describes the evaluated archive, not real-time DWD availability.
