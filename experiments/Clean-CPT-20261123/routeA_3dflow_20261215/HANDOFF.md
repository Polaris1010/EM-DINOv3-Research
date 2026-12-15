# 2026-12-15 • first pass

Server .98, relative to codex/experiments/Clean-CPT-20261123/routeA_3dflow_20261215. Historical scripts and weights are read-only.

- Completed routeA15_gt and routeA15_features, logs gt_probe.log and features.log. Read 03 and 04 as selected-instance feasibility only.
- Fixed-mask replay routeA15_oracle uses fixed.log. Its CSV in this snapshot is partial. Download after REMAINING 0. Keep Pyra separate until the 17-volume assertion passes.
- routeA15_contact runs contact_probe.py. Inspect contact.log and the two visualization folders. It skips border-touching objects and restricts pair sizes. Validate Han masks independently.
- routeA15_axes2 uses axes2.log, axis_v2.py and the official MitoNet environment. First prototype failed because axis keys were strings. Do not reuse that partial run.
- No 40k, SSL or nnU-Net training launched. Check ring stagnation, foreground-preserving O4 spill assignment, O2/O5 and spacing provenance before advancement.
- CSV and Python paths are relative to this snapshot. Run audit.py with the included metadata, then summarize.py on complete flow and feature tables. Oracle and feature runs require the shared server checkout and original caches.
