#!/usr/bin/env python3
"""Launch-time step: tokenise a published replay split into a local parquet.

The pool's CONTENT lives on the hub (default
formalmathatepfl/feedback_data_training:sft_replay_feedback; classic uses
formalmathatepfl/sft_classic:sft_replay_classic), exactly like the RL arm reads
rl_data:train_filtered. This script is the analogue of prepare_rl_data.py: download the
split, tokenise it for THIS run's model, write one parquet next to the run. No sampling,
no quotas, no cross-run caches -- composition decisions were made at publish time, and
every run owns its own tokenised copy under its own RUN_ROOT, so concurrent experiments
share nothing on disk.

Why tokenise here instead of publishing token ids: ids are tokenizer-specific, and a
published pool of ids would silently mean different words under a different model. Text on
the hub, ids per run.

Per-row output: input_ids (question+answer, EOS-terminated), prompt_len (everything before
it is context and never a CE target), proof_repair (logged by the actor at load).
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_dataset", required=True)
    ap.add_argument("--split", help="defaults to the published split for the selected SFT corpus")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tokenizer", required=True, help="model path; token ids are model-specific")
    ap.add_argument(
        "--max_tokens",
        type=int,
        default=32768,
        help="defensive re-filter; the published split is already built under this cap",
    )
    ap.add_argument(
        "--min_samples",
        type=int,
        default=1024,
        help="fail rather than write a pool smaller than this; a short pool degrades replay silently",
    )
    args = ap.parse_args()
    if args.split is None:
        args.split = {
            "formalmathatepfl/feedback_data_training": "sft_replay_feedback",
            "formalmathatepfl/sft_classic": "sft_replay_classic",
        }.get(args.hf_dataset, "sft_replay")

    import re as _re

    from datasets import load_dataset
    from huggingface_hub import HfApi

    print(f"Tokenising replay pool from {args.hf_dataset}:{args.split}", file=sys.stderr)
    # Fetch ONLY this split's parquet shards. load_dataset(repo, split=...) prepares the
    # whole config first, which on this repo means all 107 train shards (~53 GB) to read a
    # ~130 MB split -- measured, not hypothetical. A fresh machine must not pay that.
    shard_re = _re.compile(rf"data/{_re.escape(args.split)}-\d+-of-\d+\.parquet$")
    info = HfApi().dataset_info(args.hf_dataset)
    shards = [s.rfilename for s in info.siblings if shard_re.match(s.rfilename)]
    if not shards:
        print(
            f"FATAL: no parquet shards for split {args.split!r} in {args.hf_dataset}. "
            "Check --hf_dataset and --split.",
            file=sys.stderr,
        )
        return 1
    # Pin to the CURRENT revision. datasets keys its prepared cache on the data_files
    # paths, and a republished split reuses the same shard filenames -- without the sha a
    # machine that pulled an older version silently serves it forever (measured: read
    # 62,852 rows after the split had grown to 67,829).
    ds = load_dataset(
        "parquet",
        data_files=[f"hf://datasets/{args.hf_dataset}@{info.sha}/{p}" for p in shards],
        split="train",
    )
    rows = [r for r in ds if r.get("question") and r.get("answer")]
    print(f"  loaded {len(rows):,} rows", file=sys.stderr)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    q_all = tok([r["question"] for r in rows], add_special_tokens=False)["input_ids"]
    a_all = tok([r["answer"] for r in rows], add_special_tokens=False)["input_ids"]
    eos_id = tok.eos_token_id

    out: list[dict] = []
    dropped = 0
    for r, q_ids, a_ids in zip(rows, q_all, a_all):
        a_ids = list(a_ids)
        # Corpus answers already end in EOS (measured 400/400); append only when absent so
        # no sequence trains "emit a second EOS after EOS".
        if eos_id is not None and not (a_ids and a_ids[-1] == eos_id):
            a_ids.append(eos_id)
        ids = list(q_ids) + a_ids
        # 1 <= prompt_len < len: no CE target otherwise, and prompt_len==0 would make the
        # loss denominator over-count by one (the shift drops position 0).
        if len(ids) > args.max_tokens or not (1 <= len(q_ids) < len(ids)):
            dropped += 1
            continue
        out.append(
            {
                "input_ids": ids,
                "prompt_len": len(q_ids),
                "proof_repair": bool(r.get("proof_repair")),
            }
        )

    if len(out) < max(args.min_samples, 1):
        print(
            f"FATAL: {len(out):,} usable rows, below --min_samples {args.min_samples:,}. "
            f"Is {args.hf_dataset}:{args.split} the published replay split?",
            file=sys.stderr,
        )
        return 1

    import pandas as pd

    df = pd.DataFrame(out)
    n_rep = int(df["proof_repair"].sum())
    lens = df["input_ids"].map(len)
    # Temp-then-os.replace: atomic within the filesystem, so a reader never sees a partial
    # parquet even if two processes of the SAME experiment race on a relaunch.
    tmp_out = f"{args.output}.tmp.{os.getpid()}"
    df.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, args.output)
    print(
        f"  wrote {len(df):,} rows -> {args.output}\n"
        f"    proof_repair {n_rep:,} ({n_rep / len(df):.1%})\n"
        f"    tokens: median {int(lens.median())}  p90 {int(lens.quantile(0.9))}  max {int(lens.max())}\n"
        f"    dropped (length/prompt bounds): {dropped:,}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
