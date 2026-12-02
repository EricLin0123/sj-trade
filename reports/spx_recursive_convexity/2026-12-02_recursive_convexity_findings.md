# SPX recursive convexity report provenance

The PDF redraws three charts from the saved notebook outputs. Paths below are relative to `outputs/spx_recursive_convexity/`.

| Study | Run | Source artifacts |
| --- | --- | --- |
| Simulated mechanism | `20261113T184805Z_dddc719f` | `gamma_profiles.parquet`, `monte_carlo_comparisons.parquet`, `summary.json`, `effective_config.json` |
| Sensitivity | `20261113T184805Z_86409812` | `model_execution_stress.parquet`, `assumptions.json` |
| Public quote audit | `20261113T184802Z_3e20b7b6` | `data_audit.json`, `summary.json`, `vendor_sample_audit.json` |
| Historical pilot specification | `20261113T184805Z_8029482a` | `us_pilot_request.json` |

All four completed runs recorded Git revision `266d0d4f779c80519e6fbb73a693213f9a516b1f` with a dirty working tree. The revision alone cannot reproduce the exact run code. Each run includes its source notebook and configuration snapshot.

The baseline simulated 137 paths with seed 1129 and used next-step adverse-side Black–76 quotes, a configured 2.5% proportional option halfspread with a 0.05-point floor, a 0.125-point futures halfspread and zero commissions. The gamma chart shows the first matched pre/post renewal on the persistent crash path with strike IV held fixed. The sensitivity chart selects two predefined cases where incremental P&L changed sign. Full tables retain all tested cases. The public quote audit and pilot specification provide data feasibility evidence. Historical US P&L remains unmeasured.
