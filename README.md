# Lean World Models

Lean 4 provers that predict Lean's goal states and error messages alongside their proof steps, and repair failed attempts within the same response.

**Status:** code coming soon. The annotation and training code will be added to this repository.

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
