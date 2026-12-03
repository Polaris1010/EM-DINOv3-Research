"""Train/evaluate one Wave 2 readout using the archived Wave 1 protocol."""
import argparse
import fcntl
import os
import subprocess
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAVE1 = HERE.parent / "eval_wave1_seed20261014"
sys.path.insert(0, str(WAVE1))
import wave_train_v1 as previous
import wave_eval


def main(seed, model, arm, index, phase):
    previous.ROOT = HERE / str(seed)
    from wave2_scheduler import GPU_QUERY, idle_cards, shareable_wave2_cards
    snapshot = subprocess.check_output(GPU_QUERY)
    allowed = idle_cards(snapshot)
    if os.environ.get("WAVE2_SHARE_OWN") == "1":
        assert model == "P0" and seed == 20261016 and os.environ.get("WAVE2_P0_LOCK_FD")
        allowed.update(shareable_wave2_cards(snapshot))
    assert allowed.get(index) == os.environ["CUDA_VISIBLE_DEVICES"], "GPU ownership or headroom changed before launch"
    configure = previous.configure

    def seeded(model_name, arm_name):
        trainer, build, out, cfg = configure(model_name, arm_name)
        cfg["seed"] = seed
        import heads_data
        from wave_cem_replay import patch
        source, _ = patch(trainer, heads_data)
        from mixture import C
        manifest = C / "manifest.json"
        heads_data.CONFIG = cfg

        class SeededDraws(heads_data.CEMDraws):
            full = staticmethod(source)

            def __init__(self):
                self.groups = trainer.read(manifest)
                self.collections = sorted(set(self.groups["groups"]) - set(self.groups["validation"]))
                self.image_count = sum(len(self.groups["groups"][g]) for g in self.collections)
                self.prefix_sha = hashlib.sha256(
                    f"historical CEMDraws.generate:{trainer.sha(manifest)}:{seed}:160000".encode()
                ).hexdigest()

            def sample(self, active_arm, index):
                raw, ids = self.generate(index)
                return raw, ids, heads_data.instance_target(active_arm, ids)

        trainer.CEMDraws = SeededDraws
        return trainer, build, out, cfg

    if phase != "eval":
        previous.gpu_limit(index, arm)
        trainer, _, run, _ = seeded(model, arm)
        target = run / arm
        if phase == "smoke" and (target / "smoke_pass.json").is_file():
            return
        if phase == "train" and (target / "trained.json").is_file():
            record = trainer.read(target / "trained.json")
            assert record["step"] == 40000 and record["batch"] == 4 and record["seed"] == seed
            assert record["frozen_encoder_verified"]
            return
        if phase == "smoke":
            import numpy as np
            from shutil import copyfile
            from heads_data import instance_target

            original_preview = trainer.smoke_preview

            def preview_with_foreground(active_arm, examples, output):
                assert all(np.isfinite(sample[3]).all() for sample in examples)
                selected = [sample for sample in examples if (sample[2] > 0).any()]
                if len(selected) < len(examples):
                    draws = trainer.CEMDraws()
                    for i in range(max(sample[0] for sample in examples) + 1, 1024):
                        raw, ids = draws.generate(i)
                        if not (ids > 0).any():
                            continue
                        selected.append((i, raw, ids, instance_target(active_arm, ids)))
                        if len(selected) == len(examples):
                            break
                assert len(selected) == len(examples), "insufficient foreground crops for smoke preview"
                original_preview(active_arm, selected, output)
                indices = [sample[0] for sample in selected]
                # The historical trainer checks for this preview filename.
                sentinel_draw = 112 if 112 in indices else indices[-1]
                if sentinel_draw != 112:
                    copyfile(output / f"{sentinel_draw}.png", output / "112.png")
                trainer.atomic(output / "preview_draws.json", {
                    "draw_indices": indices, "112.png_actual_draw": sentinel_draw,
                })

            trainer.smoke_preview = preview_with_foreground
        trainer.train(arm, phase == "smoke")
    else:
        wave_eval.configure = seeded
        overlay_planes = wave_eval.external_planes
        wave_eval.external_planes = lambda: (x for x in overlay_planes() if x[0]["split"] == "test")
        wave_eval.evaluate(model, arm, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(20261015, 20261016))
    parser.add_argument("model", choices=previous.MODELS)
    parser.add_argument("arm", choices=("panoptic", "cellpose"))
    parser.add_argument("gpu", type=int, choices=(1, 2, 3))
    parser.add_argument("phase", choices=("smoke", "train", "eval"))
    args = parser.parse_args()
    if args.model != "P0":
        main(args.seed, args.model, args.arm, args.gpu, args.phase)
    else:
        from wave2_scheduler import done, p0_lock
        if not done(args.seed, args.model, args.arm):
            with p0_lock(args.seed, args.arm).open("a") as lock:
                try:
                    if os.environ.get("WAVE2_P0_LOCK_FD"):
                        inherited = int(os.environ["WAVE2_P0_LOCK_FD"])
                        assert os.path.samestat(os.fstat(inherited), os.fstat(lock.fileno()))
                        fcntl.flock(inherited, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("P0 task already claimed by the other Wave 2 worker", flush=True)
                else:
                    if not done(args.seed, args.model, args.arm):
                        main(args.seed, args.model, args.arm, args.gpu, args.phase)
