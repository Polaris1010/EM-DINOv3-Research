# Warm-start step 0 correction

The first W0 audit on .97 had no context in validation because an inherited literal guard checked arm == A05. The archived original A0.5 implementation replayed on .97 matched all 100,000,000 archived Jiang slice-fragment voxels. The faulty W0 differed at 11,766,066 slice-fragment IDs and 2,129,196 binary foreground voxels. The corrected runner uses the context flag for both arms and separate output directories. The initial W1 waiting process was retired before any optimizer update. A new W1 waits for corrected W0 step-0 acceptance, and rechecks inherited outputs. Neither the A0.5 checkpoint nor the old v3.2–v3.4 outputs were modified.

Scheduled ME2 windows contain 132,438 positives among 209,872,393 valid voxels and 29,426,274 valid foreground voxels. Positive rates are 0.063103% over valid voxels and 0.450068% over foreground. There are 1,035 contact-positive windows and 2,965 windows with no positive boundary labels. Frozen pos_weight is 39.795528658879576. Full-volume census is tracked separately.

The foreground oracle first launch referenced a local-only archive path. The replacement reads the original server O5 receipt and saves explicit final instance maps in fg_oracle_v2. Its log is foreground_oracle2.log. W0 and W1 corrected logs are W0_contextfix.log and W1_contextfix.log.
