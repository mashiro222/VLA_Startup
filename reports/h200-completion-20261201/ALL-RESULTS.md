# Original and H200 experiment results

Exported 2026-12-01T22:05:09.166357+00:00. Completed results are independently recounted from 150 episode records. Missing cells mean no completed result archived here, not zero success. Scheduler status is in jobs.json, not inferred from this table.

UCR hardware is RTX 6000 Ada (48GB), not RTX A6000. Original A/C training was on A100; their evaluation was on UCR. H200 rows use fresh training where applicable. The existing baseline already uses H200.

LayerNorm diagnostics are a separate version and are not mixed into these original-implementation comparisons.

| Batch | Variant | Training GPU | Evaluation GPU | SR | Safe SR | L0 / L1 / L2 SR | Status |
|---|---|---|---|---:|---:|---|---|
| original | B-s020 | NVIDIA RTX 6000 Ada Generation | NVIDIA RTX 6000 Ada Generation | 60.67% | 57.33% | 78.00% / 72.00% / 32.00% | completed |
| original | B-s030 | NVIDIA RTX 6000 Ada Generation | NVIDIA RTX 6000 Ada Generation | 64.67% | 61.33% | 76.00% / 80.00% / 38.00% | completed |
| original | B-s050 | NVIDIA RTX 6000 Ada Generation | NVIDIA RTX 6000 Ada Generation | 64.00% | 62.67% | 70.00% / 70.00% / 52.00% | completed |
| original | C-l010 | NVIDIA RTX 6000 Ada Generation | NVIDIA RTX 6000 Ada Generation | 57.33% | 52.67% | 58.00% / 74.00% / 40.00% | completed |
| original | C-l100 | NVIDIA A100 80GB PCIe | NVIDIA RTX 6000 Ada Generation | 34.00% | 32.00% | 54.00% / 34.00% / 14.00% | completed |
| original | C-l1000 | NVIDIA A100 80GB PCIe | NVIDIA RTX 6000 Ada Generation | 56.00% | 53.33% | 58.00% / 78.00% / 32.00% | completed; H200 rerun omitted by user |
| original | baseline | — | NVIDIA H200 | 68.00% | 65.33% | 78.00% / 80.00% / 46.00% | completed |
| original | A | NVIDIA A100 80GB PCIe | NVIDIA RTX 6000 Ada Generation | 60.00% | 54.67% | 64.00% / 72.00% / 44.00% | completed |
| original | raw150 | — | NVIDIA RTX 6000 Ada Generation | 66.00% | 50.00% | 84.00% / 68.00% / 46.00% | completed |
| H200 repeat | B-s020 | NVIDIA H200 | NVIDIA H200 | 47.33% | 46.67% | 60.00% / 58.00% / 24.00% | completed |
| H200 repeat | B-s030 | NVIDIA H200 | NVIDIA H200 | 60.67% | 53.33% | 76.00% / 66.00% / 40.00% | completed |
| H200 repeat | B-s050 | NVIDIA H200 | NVIDIA H200 | 48.00% | 44.67% | 60.00% / 52.00% / 32.00% | completed |
| H200 repeat | C-l010 | NVIDIA H200 | NVIDIA H200 | 60.00% | 46.67% | 68.00% / 66.00% / 46.00% | completed |
| H200 repeat | A | NVIDIA H200 | NVIDIA H200 | 66.67% | 58.00% | 90.00% / 68.00% / 42.00% | completed |
| H200 completion | C-l100 | NVIDIA H200 | NVIDIA H200 | 55.33% | 53.33% | 64.00% / 66.00% / 36.00% | completed |
| H200 completion | raw150 | — | NVIDIA H200 | 64.00% | 51.33% | 78.00% / 72.00% / 42.00% | completed |

[CSV including source paths and W&B links](all-results.csv) · [New H200 job receipts](jobs.json)

Refresh: `python reports/h200-completion-20261201/export_all.py`. Results are archived snapshots, not a live UCR query.
