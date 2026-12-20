# Wave 3 matched Head D

## C11 closeout

C11 reached 30,000 updates with a global batch of 48 in 29,982.83 seconds (8 h 20 min). Final rank-0 FP32 loss was 15.15226, feature effective rank 126.44, auxiliary BCE 0.27045 and adversarial BCE 0.55362. EMA backbone SHA-256 was `10cf90bb7e57d069a176e7522f8c65b27637ad1e6e5fc515a2f84283d9b7097d`.

The matched frozen readout trained for 40,000 updates in 3,353.55 seconds on 20,447 CEM training images, with 160,000 draws and 1.84 GiB peak reserved memory. Head SHA-256 was `de117e1e5b4315a5ef0a1cb5907a3b913d96b1b01381dbffb14ea06dda9640ab`.

C11 leads on the two internal volumes by 4.19 Dice points over C01-aug. Müller accounts for the gain (+8.54 points). All other volumes declined, including Jiang (−0.17 points). Inversion remains readily predictable from patches. The ranking gives no evidence that GRL removed polarity information. Archive C01 and C11 under the current stop rule. Keep the official MitoNet benchmark sealed until the scheduled decision.

Internal validation rank uses equal weights for Jiang and Müller. The five-volume mean includes training volumes Kidney, Han24 and Kunduri. The 10k augmentation control is separate. No external generalization claim.

|Run|Internal|All five|Kidney|Han24|Jiang|Müller|Kunduri|
|---|---:|---:|---:|---:|---:|---:|---:|
|C11_30000|0.65248|0.81078|0.93722|0.91092|0.81406|0.49091|0.90080|
|C01-aug_30000|0.61063|0.79899|0.93815|0.92207|0.81575|0.40551|0.91349|
|C01_30000|0.60475|0.78989|0.93678|0.89656|0.79455|0.41496|0.90662|
|C00_30000|0.50943|0.75716|0.93708|0.91513|0.81582|0.20304|0.91474|
|C10_30000|0.48304|0.72476|0.92895|0.88403|0.80614|0.15995|0.84475|
|C01-aug_10000|0.54393|0.76109|0.93110|0.89932|0.81304|0.27482|0.88715|

All readouts use Wave 1 CEM only, seed 20261014, 40000 x 4, fixed 0.5 foreground threshold and Gaussian stride 120. C10 and C11 use measured XY spacing at inference and native RoPE on CEM crops without spacing. This comparison includes that inference difference.

## Layer 23, equal volume mean

|Run|fg gap|half cosine|wrong spacing cosine|patch inversion|register inversion|patch contrast|register contrast|
|---|---:|---:|---:|---:|---:|---:|---:|
|C00_30000|0.38832|0.76955|0.63261|0.85000|0.70833|0.50000|0.52500|
|C10_30000|0.34020|0.79972|0.67807|0.78333|0.75000|0.51667|0.56667|
|C01-aug_30000|0.36209|0.75682|0.63167|0.76667|0.79167|0.51667|0.51667|
|C01_30000|0.16546|0.76560|0.74546|0.91667|0.95000|0.54167|0.61667|
|C11_30000|0.12269|0.84655|0.85329|0.97500|0.99167|0.67500|0.62500|
|C01-aug_10000|0.24472|0.69543|0.56678|0.83333|0.85833|0.52500|0.53333|

12 center windows per volume. Each attribute probe fits ridge regression on other training volumes and predicts synthetic inversion or a 0.8 contrast change on the held-out volume. Scores are balanced binary accuracy. Wrong spacing uses twice the true XY spacing relative to native model operation. Half uses the same FOV at 128 px. fg gap is mean normalized foreground feature dotted with the difference between foreground and background means.
