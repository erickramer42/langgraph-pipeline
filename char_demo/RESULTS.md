# Measured results (SYNTHETIC data), 2026-12-17 10:38

## 1. Extract cache: uncached vs cached

Group `cpu_npi`, median of 5 runs each, simulated warehouse latency = 0.0s.

| query | rows returned | uncached ms | cached ms |
|---|---|---|---|
| lot_temp_summary | 18 | 40.7 | 1.5 |
| die_vmin | 50,400 | 54.4 | 3.6 |

## 2. Model interpretations vs validator, 10 runs

0 of 14 model interpretations failed validation; 0 of 10 runs reached the human gate with errors still unresolved (after the one retry).

| run | group | model calls | failed validation | unresolved at gate | final next_action | drill-downs | seconds | first error |
|---|---|---|---|---|---|---|---|---|
| 1 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 29 |  |
| 2 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 9 |  |
| 3 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 9 |  |
| 4 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 9 |  |
| 5 | gpu | 1 | 0 | no | distribute | - | 8 |  |
| 6 | gpu | 1 | 0 | no | distribute | - | 6 |  |
| 7 | gpu | 1 | 0 | no | distribute | - | 6 |  |
| 8 | server | 1 | 0 | no | distribute | - | 5 |  |
| 9 | server | 1 | 0 | no | distribute | - | 4 |  |
| 10 | server | 1 | 0 | no | distribute | - | 4 |  |
