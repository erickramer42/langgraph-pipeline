# Measured results (SYNTHETIC data), 2026-12-16 22:54

## 1. Extract cache: uncached vs cached

Group `cpu_npi`, median of 5 runs each, simulated warehouse latency = 0.0s.

| query | rows returned | uncached ms | cached ms |
|---|---|---|---|
| lot_temp_summary | 18 | 42.5 | 1.4 |
| die_vmin | 50,400 | 60.9 | 3.2 |

## 2. Model interpretations vs validator, 10 runs

6 of 20 model interpretations failed validation; 0 of 10 runs reached the human gate with errors still unresolved (after the one retry).

| run | group | model calls | failed validation | unresolved at gate | final next_action | drill-downs | seconds | first error |
|---|---|---|---|---|---|---|---|---|
| 1 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 56 |  |
| 2 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 78 |  |
| 3 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 78 |  |
| 4 | cpu_npi | 2 | 0 | no | distribute | wafer_breakdown(LOT_D) | 78 |  |
| 5 | gpu | 2 | 1 | no | distribute | - | 16 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
| 6 | gpu | 2 | 1 | no | distribute | - | 19 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
| 7 | gpu | 2 | 1 | no | distribute | - | 14 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
| 8 | server | 2 | 1 | no | distribute | - | 9 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
| 9 | server | 2 | 1 | no | distribute | - | 47 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
| 10 | server | 2 | 1 | no | distribute | - | 53 | evidence 1: stat 'FLAGGED BY CODE (significant shifts)' does not exist |
