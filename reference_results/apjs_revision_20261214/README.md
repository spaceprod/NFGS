# Major-revision tables (2026-12-14/15)

Machine-readable tables behind the revised manuscript. Field cubes are not
included; every row can be regenerated with the solver in this repository.

| Manuscript item | Files |
|---|---|
| Appendix *Separated and unseparated formulations* (Table `tab:equivalence`): PT vs GS total-field and common-curl differences, f32/f64, rho = 0, 0.5, 1 | `full.jsonl`, `probe.jsonl` |
| Appendix *Separate horizontal and vertical refinement* (Table `tab:refinement`) | `td2_grid.jsonl`, `td3_grid.jsonl` |
| Section 4.4 / TD boundary diagnostics (full-plane B_h, divergence, curl errors; bald-patch length) | `td_boundary.csv`, `td2_pil.csv`, `trace.csv` |
| High-Q mask overlap | `qmask.csv` |
| Common-weight selection tests (leave-one-out, per-case normalization, plane exclusion, weighting) | `rho_selection.csv` |
| Low--Lou rho scan and TD+LL selection | `ll_scan_metrics.csv`, `m8_ll_selection.json`, `ll_scan/rho*/` (metrics and run manifests) |
| External Fortran NFPT comparison with author-confirmed padding (Table `tab:external_nfpt`) | `m11_author_padding.csv` |
| AR 13664 time series: per-frame stop, residual, sigma_J with 1/2/5 bottom planes removed, energies, B0 | `ar_pairs.csv`, `ar_summary.json`, `regularization.csv` |
| AR 13664 stored 3D frames: common FD2 sigma_J, height profiles, field-strength bands, warm/cold C_vec | `cubes.jsonl`, `cubes_summary.json` |
| AR 13664 flare energy changes and nonflare controls (Table `tab:ar13664_flares`, f_c whole/±24 h) | `flare_comparison.csv`, `flare_controls.csv`, `m6_controls.csv`, `m6_controls.json`, `m6_controls_pm24h.json` |

The Low--Lou rows are reproduced exactly (C_vec and returned iteration) by
`experiments/low_lou_*` with the default `benchmark` profile.
