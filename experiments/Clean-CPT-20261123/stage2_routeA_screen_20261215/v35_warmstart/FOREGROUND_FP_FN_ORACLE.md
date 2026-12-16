# Foreground intervention rollup

Each result is an equal-volume mean. FP and FN counts are per volume. Zero-overlap FP and unmatched FP at IoU 0.5 use separate columns. Complete FN counts GT instances with zero overlap. The paired CSV gives differences against PP3. GT interventions are diagnostics.

|Scope|Method|PQ3D|SQ|RQ|Zero-overlap FP|Unmatched FP|Complete FN|
|---|---|---:|---:|---:|---:|---:|---:|
|ME2-10|PP3|0.51286|0.83764|0.61232|71.30000|235.00000|3.60000|
|ME2-10|OFP|0.63791|0.88004|0.72479|0.00000|166.50000|3.90000|
|ME2-10|OFN|0.57657|0.89653|0.64272|70.40000|203.20000|0.10000|
|ME2-10|O5|0.71217|0.94488|0.75349|0.00000|141.70000|0.30000|
|ME2-11|PP3|0.48908|0.83429|0.58517|67.18182|222.00000|3.63636|
|ME2-11|OFP|0.60181|0.88075|0.68355|0.00000|161.90909|3.90909|
|ME2-11|OFN|0.53559|0.89503|0.59728|66.36364|209.72727|0.36364|
|ME2-11|O5|0.65929|0.94721|0.69721|0.00000|155.72727|0.54545|
|Pyra|PP3|0.25123|0.80080|0.31373|26.00000|92.00000|4.00000|
|Pyra|OFP|0.24078|0.88787|0.27119|0.00000|116.00000|4.00000|
|Pyra|OFN|0.12573|0.88009|0.14286|26.00000|275.00000|3.00000|
|Pyra|O5|0.13049|0.97055|0.13445|0.00000|296.00000|3.00000|
