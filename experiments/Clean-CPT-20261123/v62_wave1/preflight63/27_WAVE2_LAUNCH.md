# Wave 2 launch record

FG0 stays active for the matched 2k runs. The two internal volumes have opposite effects, with a substantial regression on Müller. No FG0 run was interrupted.

|Volume|FG0 Dice3D|FG1 Dice3D|FG0 PQ3D|FG1 PQ3D|
|---|---:|---:|---:|---:|
|jiang25_vol2|0.554063|0.635122|0.003145|0.004638|
|muller21_high_c1|0.171057|0.098446|0.002101|0.000878|
|Equal mean|0.362560|0.366784|0.002623|0.002758|

## Checkpoint gate

The original w2_a attempt matched the batch and FP32 objective, but the C00 global gradient norm diverged at step 2 (4.683324 versus 4.681654). The gate rejected it. The cause was not isolated to one kernel. The active w2_b pair uses deterministic algorithms and CUBLAS_WORKSPACE_CONFIG=:4096:8. Both checks used three cards on mira-4090-8. The second process read the step 1 full state from disk, verified its SHA256, restored RNG per rank and completed step 2. All ranks passed sample chain, crop, augmentation, LR, loss, gradient norm and optimizer step checks. Rank 0 compared the entire student and EMA state.

|Arm|Rank 0 FP32 objective at step 2|Gradient norm|Student max abs|EMA max abs|
|---|---:|---:|---:|---:|
|C00|16.628662|4.622864|0|0|
|C10|16.629026|4.092603|0|0|

FP32 logs replay loss calculations without autograd from the same mixed precision forward tensors. Native gradients remain on the original loss path. Rank logs record local losses. This early restore check does not test a late resume or cross-machine equivalence.

## Execution

Run bash w2_det.sh w2_b in the pre-created w2_b tree with fresh C00 and C10 directories. The control on mira-4090-8 uses devices 1–3. The C10 worker on mira-4090-5 waits for GATES.READY and all devices 0–2 to be idle. Each uses 3 × 16 samples, 5k warmup and 25k cosine decay. Full states plus teacher backbone and digests at 10k, 20k and 30k. C00 launched at 13:03:05 UTC, step 14 confirmed on all ranks. C10 waiting for capacity. See w2_b/node98.log, node95.log and each formal/steps_rank*.jsonl.

## Wave 3 smoke only

bash w3_queue.sh w2_b waits for both complete 30k receipts and the six checkpoint metadata files. C01 uses original RoPE, C11 metric RoPE. Prototype settings selected for engineering checks only. Apply random polarity reversal with probability 0.5 and uniformly sampled contrast factor from {0.8,1.2} around the view mean. Predict both synthetic labels from the four mean-pooled student register tokens with a bias-free linear probe and auxiliary BCE coefficient 0.1. This tests a gradient path and synthetic attribute prediction. It cannot establish physical disentanglement. C01/C11 are capped at 200 steps. No long run authorized.
