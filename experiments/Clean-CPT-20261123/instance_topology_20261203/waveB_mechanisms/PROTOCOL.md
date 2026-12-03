# Wave B instance topology experiments

All arms use the historical Joint CEM-MitoLab/ME2 Head D sampler from commit `f8fc49c`. They use seed 20261014, four draws per optimizer update, and 40,000 updates. The four draws alternate CEM and ME2. The two CEM-only follow-ups reuse the CEM-only draw ledger and keep the same optimizer budget. Only reference-matched LoRA parameters and the Head D parameters receive optimizer updates. The original backbone SHA-256 is checked before use. A single physical GPU is bound by UUID, with a 16 GiB PyTorch allocator cap on 24 GiB cards.

| Mechanism | Controlled change |
| --- | --- |
| Exp2B | Draw center retained, 512 px native crop with four sequential single-tile forwards. The shared batch loss is computed across all four tiles. Inference uses 512 px and stride 248. |
| Exp2C | The 512 px center-matched crop is downsampled by two. The center 8×8 context tokens are bilinearly resampled to the 16×16 main token grid before gated residual fusion. |
| Exp3A | Two-pixel boundary band with contact weighting of 2. A region adjacency graph considers only foreground-connected fragments within a two-pixel gap, uses the 64-D fixed projection of frozen tokens, and vetoes high predicted boundaries. |
| Exp3B | 32-D normalized embeddings and the within-patch margin objective. The center push penalizes Euclidean distances below 1.2. It does not impose a distance of 2.4 on the unit sphere. |
| Exp4A | Separate Clean-C0 and Clean-C1 arms. LoRA rank 8, alpha 16, in qkv and output projections of blocks 20 to 23. The LoRA peak LR is 1e-4 with the shared schedule. |
| Exp4B | Aligned neighbouring axial features, gated around the central feature. Replicate z at volume ends. 2D samples use a single encoder pass. |

The 256 px variants use the existing Gaussian fusion at stride 120. All windows use reflected image padding and score on native coordinates. Head D flow, semantic losses and validation objectives retain their existing definitions. Contact separation is separated GT touching pairs divided by all GT touching pairs. SQ and RQ use the same matches as PQ. Per-slice inference time is synchronized and includes instance decoding. Reported GPU memory is peak allocated memory. The HQ-5nm rows contain topology metrics on prediction masks.

Postprocessing is locked on the same 175 CEM validation views and 100 ME2 validation planes with equal domain weight. CEM-only runs lock on the 175 CEM validation views. Test results are used only after locking, including for the exploratory choice of the two CEM-only follow-ups. ME2 includes Han validity masking, the preexisting 10-volume test and the annotated Pyra planes. The Pyra training placeholder is excluded from supervision, as in the joint baseline.
