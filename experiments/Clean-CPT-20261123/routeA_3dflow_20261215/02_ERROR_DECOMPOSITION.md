# MB-1 six volumes • preliminary

|Method|Dice3D|PQ3D|VI merge|Count MAE|
|---|---:|---:|---:|---:|
|PP3 with historical filtering|0.75073|0.30037|2.04946|156.33|
|PP3 retaining removed fragments|0.75085|0.23329|2.03975|319.67|
|O1 majority identity|0.75085|0.24126|1.97185|556.00|
|O3 identity control|1|1|0|0|
|O4 residuals separately labeled|0.75085|0.04269|1.85470|2498.83|

All six O0_retain/O1/O4 foreground hashes match within volume. For O4, a matched fragment's spill outside GT becomes another object. This artificially increases count errors. Do not interpret 0.04269 as the value of splitting adhesions. A paired version assigning spill back to the fragment's majority ID is needed. The assignment heuristic in O1 is not an upper bound.
