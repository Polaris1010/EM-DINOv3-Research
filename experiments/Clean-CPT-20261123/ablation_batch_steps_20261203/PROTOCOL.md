# Joint Clean-C0 batch and step ablation

The historical baseline at f8fc49c used batch 4, 40,000 optimizer updates and 160,000 samples. This is verified for the Panoptic-DeepLab and Cellpose heads with their original training receipts.

| Variant | Batch | Updates | Samples | Use |
| --- | ---: | ---: | ---: | --- |
| B4_S40k | 4 | 40,000 | 160,000 | Reused |
| B8_S40k | 8 | 40,000 | 320,000 | Double batch |
| B4_S80k | 4 | 80,000 | 320,000 | Double steps |
| B8_S80k | 8 | 80,000 | 640,000 | Double batch and steps |
| B16_S40k | 16 | 40,000 | 640,000 | Four times the batch |

All runs use seed 20261014, the unchanged frozen Clean-C0 backbone, original 256-pixel crops, and the same alternating CEM/ME2 stream. The 160,000-entry CEM replay ledger is used before the original indexed generator extends it. Indexed draws give matched sample prefixes, including both equal-exposure pairs. The data pool and all splits follow the original joint protocol. Pyra appears in the held-out evaluation.

The original training loop supplies AdamW, base LR 1e-4, warmup and cosine schedule. The cosine horizon follows the planned optimizer updates. Each full batch has one gradient update. All variants use the historical Gauss stride-120 evaluator and the same validation-only threshold selection. The 80,000-update arms save the 40,000-update head during training and score both on CEM-val. Their final checkpoints also receive all benchmark evaluations.

To run a worker, set CUDA_VISIBLE_DEVICES to a local physical GPU UUID and call `python run_ablation.py HEAD VARIANT GPU_INDEX` in the existing environment. Each worker accepts only an empty GPU or a GPU running the approved Wave B worker with at least 10 GiB free, and caps the CUDA allocator at 6 GiB. The background `summarize_ablation.py` process collects the eight receipts, writes the Markdown and CSV tables, and validates a lightweight isolated repository checkout.
