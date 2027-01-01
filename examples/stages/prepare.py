"""Write four Hemax training stages and an SFT replay control for a delayed copy task."""

import argparse
import json
from pathlib import Path

import numpy as np


def sequences(rng, count, length):
    # The initial key is the only information about the correct reply after token 1.
    rows = rng.integers(19, 32, (count, length), dtype="<u4")
    rows[:, 0] = np.arange(count) % 8 + 3
    rng.shuffle(rows[:, 0])
    rows[:, -3] = 1
    rows[:, -2] = rows[:, 0]
    rows[:, -1] = 2
    return rows


def supervised(rows, replay=None):
    for i, row in enumerate(rows.tolist()):
        if replay is not None and i % 8 == 7:
            yield dict(
                input_ids=replay[i].tolist(), loss_mask=[0] + [1] * (len(row) - 1)
            )
            continue
        # One or two zero tokens request one or two copies of key + 8.
        copies = 1 + i % 2
        prompt = row[: -7 - i % 4] + [0] * copies
        answer = [row[0] + 8] * copies + [2]  # supervise EOT, mask the following token
        yield dict(
            input_ids=prompt + answer + [25],
            loss_mask=[0] * len(prompt) + [1] * len(answer) + [0],
        )


def questions(seed, count):
    # A single zero requests one transformed copy followed by EOS.
    rows = sequences(np.random.default_rng(seed), count, 64)
    return [
        dict(prompt=row[: -7 - i % 4] + [0], answer=[row[0] + 8, 2])
        for i, row in enumerate(rows.tolist())
    ]


def prepare(root, devices, short_cues):
    root.mkdir(parents=True, exist_ok=False)
    replay = None
    for stage, seed, length, batch, steps, lr in [
        ("pre", 11, 16, 32, 300, 0.005),
        ("lce", 22, 64, 8, 400, 0.002),
        ("sft", 33, 64, 8, 100, 0.0008),
        ("mixed", 33, 64, 8, 100, 0.0008),
        ("rl", 55, 64, 32, 40, 0.0004),
    ]:
        rng = np.random.default_rng(seed)
        theta = 10000 if stage == "pre" else 40000
        model = dict(
            length=length,
            batch=batch,
            width=32,
            hidden=64,
            layers=2,
            heads=4,
            kv_heads=2,
            vocab=32,
            variants=dict(qk_norm=False, embed_norm=False, rope_theta=theta),
        )
        training = dict(
            compute="fp32",
            precision="HIGHEST",
            model=model,
            z_loss=0,
            donate=True,
            optimizer=dict(lr=lr, warmup=3, steps=steps),
        )
        if devices > 1:
            training["axes"] = [dict(name="data", size=devices)]
        trial = dict(seeds=[17], steps=steps)
        recipe = dict(
            training=training,
            trial=trial,
            checkpoint=str(root / f"{stage}.cp"),
            prefetch=stage != "rl",
            validate_every=steps // 5,
        )
        if stage != "pre":
            parent = {"lce": "pre", "rl": "sft"}.get(stage, "lce")
            recipe["warm_start"] = str(root / f"{parent}.cp")
        if stage == "rl":
            tasks = root / "questions.json"
            data = dict(train=questions(seed, 512), validation=questions(66, batch))
            tasks.write_text(json.dumps(data) + "\n")
            recipe["rl"] = dict(
                tasks=str(tasks), group_size=8, max_tokens=2, eos=2, max_attempts=8
            )
        else:
            train = sequences(rng, batch * steps, length)
            valid = sequences(rng, batch, length)
        if stage == "lce":
            # Hold SFT replay fixed across the two LCE treatments.
            replay = train.copy()
            if short_cues:
                rows = train[7::8]
                rows[:, 13:16], rows[:, -3:] = (
                    rows[:, -3:].copy(),
                    rows[:, 13:16].copy(),
                )
        if stage in ("pre", "lce"):
            files = [root / f"{stage}-{split}.npy" for split in ("train", "valid")]
            for path, rows in zip(files, [train, valid], strict=True):
                np.save(path, rows.ravel())
            trial["token_files"] = list(map(str, files))
        elif stage in ("sft", "mixed"):
            files = [root / f"{stage}-{split}.jsonl" for split in ("train", "valid")]
            records = supervised(train, replay if stage == "mixed" else None)
            for path, rows in zip(files, [records, supervised(valid)], strict=True):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            trial["sft_files"] = list(map(str, files))
            trial["replay_file"] = str(root / "lce-valid.npy")
        (root / f"{stage}.json").write_text(json.dumps(recipe, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--short-cues",
        action="store_true",
        help="Move the cue and answer to the original distance in one of eight LCE rows.",
    )
    args = parser.parse_args()
    prepare(args.output, args.devices, args.short_cues)
