# PP3 and O5 on the same 17 volumes

Counts are means per volume. Core FN is pooled over valid GT interior voxels. The 17-volume CSV contains PP3 mask-derived errors and O5 score deltas. O5 final labels were not retained by the original code. The shared scratch array holds pre-link fragments from the last volume only. Zero-overlap FP, complete FN and fragment counts for O5 require regenerated final labels. OFP and OFN are pending.

|Scope|n|PP3 zero-overlap FP|PP3 unmatched FP|PP3 completely missed GT|PP3 core FN ratio|PP3 PQ|O5 PQ|PP3 SQ|O5 SQ|PP3 RQ|O5 RQ|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|MB1|6|86.50000|215.16667|13.83333|0.43763|0.30037|0.72240|0.73388|0.94301|0.38490|0.75676|
|ME2-10|10|71.30000|235.00000|3.60000|0.00837|0.51286|0.71217|0.83764|0.94488|0.61232|0.75349|
|ME2-11|11|67.18182|222.00000|3.63636|0.00879|0.48908|0.65929|0.83429|0.94721|0.58517|0.69721|
|Pyra|1|26.00000|92.00000|4.00000|0.02929|0.25123|0.13049|0.80080|0.97055|0.31373|0.13445|
