# Lean World Models

Code for *Formal Theorem Proving with Lean World Models* (ICLR 2027): Lean 4 provers that predict Lean's goal states and error messages alongside their proof steps, and repair failed attempts within the same response.

## Models and datasets

Available in the Hugging Face collection [EPFL-LARA/formal-theorem-proving-with-lean-world-models](https://huggingface.co/collections/EPFL-LARA/formal-theorem-proving-with-lean-world-models). Model IDs follow the paper: WM is a world-model prover, S a standard prover, and the number is the Qwen3 model size.

Models before GRPO:

- [`lean-world-model-qwen3-8b-sft`](https://huggingface.co/EPFL-LARA/lean-world-model-qwen3-8b-sft): WM8
- [`lean-standard-prover-qwen3-8b-sft`](https://huggingface.co/EPFL-LARA/lean-standard-prover-qwen3-8b-sft): S8

Models after GRPO:

- [`lean-world-model-qwen3-8b-grpo`](https://huggingface.co/EPFL-LARA/lean-world-model-qwen3-8b-grpo): WM8
- [`lean-world-model-qwen3-4b-grpo`](https://huggingface.co/EPFL-LARA/lean-world-model-qwen3-4b-grpo): WM4
- [`lean-standard-prover-qwen3-8b-grpo`](https://huggingface.co/EPFL-LARA/lean-standard-prover-qwen3-8b-grpo): S8

Models after informal reasoning:

- [`lean-world-model-qwen3-8b-reasoning-grpo`](https://huggingface.co/EPFL-LARA/lean-world-model-qwen3-8b-reasoning-grpo): WM8 + reasoning
- [`lean-standard-prover-qwen3-8b-reasoning-grpo`](https://huggingface.co/EPFL-LARA/lean-standard-prover-qwen3-8b-reasoning-grpo): S8 + reasoning

Datasets:

- [`lean-world-model-cpt`](https://huggingface.co/datasets/EPFL-LARA/lean-world-model-cpt): continued-pretraining corpus of Lean source and documentation from Mathlib and Lean Pool
- [`lean-world-model-sft`](https://huggingface.co/datasets/EPFL-LARA/lean-world-model-sft): supervised fine-tuning data with direct proofs and feedback-annotated repair histories
- [`lean-world-model-reasoning-sft`](https://huggingface.co/datasets/EPFL-LARA/lean-world-model-reasoning-sft): informal-reasoning data for WM8 + reasoning and S8 + reasoning
- GRPO problems come from [`Goedel-LM/RL_dataset_V2`](https://huggingface.co/datasets/Goedel-LM/RL_dataset_V2), with prepared prompts and filters in [`formalmathatepfl/rl_data`](https://huggingface.co/datasets/formalmathatepfl/rl_data)

## Setup

Python 3.12, CUDA 12.

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install --no-deps "verl @ git+https://github.com/Lemmy00/verl.git@bcf35cf0583d2f372291fa8c59b3b4d07232ef61"  # veRL with the Lean reward (branch iclr2027)
bash scripts/setup_lean.sh                                                          # Lean v4.15.0 + Mathlib
```

CPT and SFT run with our [LLaMA-Factory fork](https://github.com/epfl-lara/LlamaFactory) in a separate environment: `pip install -r requirements-sft.txt`, then `pip install flash-attn --no-build-isolation`.

## Scripts

Run everything from the repository root.

| Step | Command |
|---|---|
| CPT | `bash src/training/sft/train.sh src/training/cpt/cpt_qwen3_8b.yaml` |
| SFT | `bash src/training/sft/train.sh src/training/sft/sft_wm8.yaml` (S8: `sft_s8.yaml`) |
| Self-distillation SFT | `bash src/training/sft/train.sh src/training/sft/self_distill_wm8.yaml` (S8: `self_distill_s8.yaml`) |
| GRPO, WM8 | `bash src/training/grpo/run_feedback_grpo.sh` |
| GRPO, S8 | `MODEL_PATH=<S8 self-distilled checkpoint> bash src/training/grpo/run_classic_grpo.sh` |
| Reasoning SFT | `bash src/training/sft/train.sh src/training/sft/reasoning_sft_wm8.yaml` (S8: `reasoning_sft_s8.yaml`) |
| Reasoning GRPO | `MODEL_PATH=<reasoning SFT checkpoint> REASONING=1 TOTAL_EPOCHS=1 EXPERIMENT_NAME=wm8-reasoning-grpo bash src/training/grpo/run_feedback_grpo.sh` (S8: `run_classic_grpo.sh`) |
| Export GRPO checkpoint | `python src/model/verl_checkpoint_to_hf.py --checkpoint runs/<experiment>/checkpoints/global_step_<N> --output models/<name> --reference <start_model>` |
| Sampling | `python src/evaluate_prover_model_run.py -m EPFL-LARA/lean-world-model-qwen3-8b-grpo -i benchmarks/minif2f.jsonl -ma 32 --feedback --raw_outputs --seed 0` |
| Lean verification | `python src/evaluate_prover_lean_verifier.py -i results/<run>_raw.json` |
| Mean and std over runs | `python src/eval/aggregate_runs.py results/*_lean_results.json` |
| Feedback accuracy and repair | `python src/evaluate_prover_feedback.py -i results/<run>_raw.json` |
| Equal GPU runtime | `python src/eval/spec_decode_grid.py ...` (steps in its header) |
| Feedback annotation | `python src/data/annotate_lean_feedback.py --input_path <proofs.jsonl> --output_path <out.jsonl>` |
| GRPO problem filter | `python src/data/build_qwen3_grpo_splits.py ...` |

The reward of Equation 1 is in [`src/training/grpo/lean_reward.py`](src/training/grpo/lean_reward.py); [`grpo.sh`](src/training/grpo/grpo.sh) holds the shared GRPO settings. Each script's header lists its settings and inputs.

## Paper

Lazar Milikic\*, Etienne Bamas\*, Vladyslav Shashkov, Rares-Darius Buhai, Radu Vintan, Ola Svensson, Emmanuel Abbe, Viktor Kunčak. *Formal Theorem Proving with Lean World Models.* ICLR 2027. (\*Equal contribution)

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{milikic2027leanworldmodels,
  title={Formal Theorem Proving with {Lean} World Models},
  author={Lazar Milikic and Etienne Bamas and Vladyslav Shashkov and Rares-Darius Buhai and Radu Vintan and Ola Svensson and Emmanuel Abbe and Viktor Kun{\v{c}}ak},
  booktitle={International Conference on Learning Representations},
  year={2027},
}
```

## License

The code in this repository is released under the Apache License 2.0 (see [LICENSE](LICENSE)).
