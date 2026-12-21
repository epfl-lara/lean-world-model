#!/usr/bin/env python3
"""Convert spec_decode_bench per_problem results into the raw-outputs JSON of
src/evaluate_prover_model_run.py, so the repo's own verifier (src/evaluate_prover_lean_verifier.py)
scores them exactly like a normal eval.

Shards of one model are merged; a run still in progress is read from its .partial.jsonl.
lean_code is extracted with utils.prompt_utils.parse_generated_lean, as evaluate_prover_model_run.py
does. spec_decode_autoverify.py converts and verifies one run per file, the layout that
spec_decode_pass32_analysis.py reads.

usage: python3 src/eval/spec_decode_to_raw_outputs.py --runs t244_fb_dyn_s0 \
           --out outputs/spec_decode_bench/verify/t244_fb_dyn_s0.json
       python3 src/evaluate_prover_lean_verifier.py -i outputs/spec_decode_bench/verify/t244_fb_dyn_s0.json \
           --num-workers 32 --resume
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "spec_decode_bench"
sys.path.insert(0, str(REPO / "src"))
from utils.prompt_utils import is_deepseek_style_model, parse_generated_lean  # noqa: E402


def load_run(tag):
    final = OUT / f"{tag}.json"
    if final.exists():
        r = json.loads(final.read_text())
        return r["args"], r["per_problem"]["problems"]
    # in progress: problems from the .partial.jsonl, model/prompt from the run's argv in its log
    partial = OUT / f"{tag}.json.partial.jsonl"
    probs = [json.loads(line) for line in open(partial) if line.strip()]
    args = {}
    log = OUT / "logs" / f"{tag}.log"
    if log.exists():
        import re
        head = log.read_text(errors="replace")[:20000]
        m = re.search(r"models--([^/\s']+?)--([^/\s']+?)/snapshots", head)  # vLLM logs the resolved HF cache path
        if m:
            args["model"] = f"{m.group(1)}/{m.group(2)}"
    if args.get("model"):
        args["prompt"] = "standard" if "standard-prover" in args["model"] else "feedback"
    return args or None, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_id", default=None, help="override (otherwise from the run's args/log)")
    ap.add_argument("--input_path", default=None, help="benchmark JSONL (otherwise from the finished run's args)")
    a = ap.parse_args()

    meta, problems = None, []
    for tag in a.runs:
        args, probs = load_run(tag)
        meta = meta or args
        problems += probs
    model_id = a.model_id or (meta or {}).get("model")
    if not model_id:
        raise SystemExit("cannot tell which model produced these runs; pass --model_id")
    input_path = a.input_path or (meta or {}).get("input_path")
    if not input_path:
        raise SystemExit("cannot tell which benchmark these runs used (run still in progress?); pass --input_path")
    is_deepseek = is_deepseek_style_model(model_id)
    rows = [json.loads(line) for line in open(input_path) if line.strip()]

    out_problems = []
    for q in sorted(problems, key=lambda q: q["idx"]):
        ex = rows[q["idx"]]
        toks = q.get("sample_tokens") or [None] * len(q["texts"])
        outputs = []
        for i, (text, fr, nt) in enumerate(zip(q["texts"], q["finish_reasons"], toks)):
            rec = {"sample_id": i,
                   "lean_code": parse_generated_lean(text, example=ex, is_deepseek=is_deepseek),
                   "finish_reason": fr, "raw_text": text}
            if nt is not None:
                rec["generated_token_count"] = nt
            outputs.append(rec)
        # header: the verifier compiles against the benchmark's own import/open block (ProofNet has 26)
        out_problems.append({"index": q["idx"], "name": q["name"], "outputs": outputs,
                             "theorem_statement": ex["formal_statement"], "header": ex.get("header")})
    blob = {"model_id": model_id, "max_attempts": len(out_problems[0]["outputs"]) if out_problems else 0,
            "input_path": input_path, "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "tgat_prompt": (meta or {}).get("prompt", "feedback") == "feedback",
            "num_problems": len(out_problems), "problems": out_problems,
            "source_runs": a.runs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(blob))
    # the verifier's per_problem_results "index" is the position in THIS file; keep the dataset row of
    # each position next to it (problem names are not unique in every benchmark, e.g. ProofNet)
    Path(a.out[:-5] + ".index.json").write_text(json.dumps([p["index"] for p in out_problems]))
    n = sum(len(p["outputs"]) for p in out_problems)
    n_code = sum(o["lean_code"] is not None for p in out_problems for o in p["outputs"])
    print(f"wrote {a.out}: {len(out_problems)} problems, {n} samples, {n_code} with a lean4 block "
          f"(benchmark {Path(input_path).name})")


if __name__ == "__main__":
    main()
