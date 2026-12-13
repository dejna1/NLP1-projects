# Natural Language Processing 1 - Project 3

## Authors: Daniella Alves, Lam Anh Nguyen, Söhret Öznacar

### Repository skeleton
```
NLP-project2/
├── models/
│   ├── lstm.py
├── results/
│   ├── embed_and_pool/     # experimental results for both mean and sum pooling methods
│   ├── embedding_analysis/     # how suitable is pretrained fasttext for tweets?
│   ├── recurrent_experiments/    
├── embed_pool_experiment.py
├── embedding_analysis.py
├── lstm_experiment.py
├── README.md
├── utils.py    # helper functions, mostly taken from course's tutorial

```
### Summary 
Default model: Qwen/Qwen2.5-1.5B-Instruct (change with --model).

Setup
  uv sync

Run these scripts for:
1. prompting_experiment.py   zero-/few-shot prompting: templates, role, shots, order, sampling
2. finetune_experiment.py    LoRA / QLoRA sweep over rank and alpha
3. make_paraphrases.py       generate paraphrases of test examples
4. robustness_experiment.py  noise stress tests (--noise) and paired tests (--paired, e.g. paraphrases)
5. plot_results.py           figures from results/results.jsonl

# Setup
```
git clone https://github.com/SohretOznacar/nlp1-project3.git
```
```
cd nlp1-project3
```
```
uv sync
```
```
uv run hf auth login
```
# Smoke test
```
uv run python prompting_experiment.py --n-test 50 --tag smoke
```
```
uv run python finetune_experiment.py --n-train 200 --n-eval 50 --max-steps 20 --tag smoke
```
# 1a Instructions
```
uv run python prompting_experiment.py --templates classify identify detect --tag instr
```
# 1b Few-shot examples
```
uv run python prompting_experiment.py --templates classify --shots 1 2 4 --orders random hateful_first nonhate_first --seeds 0 1 2 --tag shots
```
# 1c Sampling parameters
```
uv run python prompting_experiment.py --templates classify --n-test 1000 --temperatures 0 0.5 1.0 1.5 --top-ks 10 50 --top-ps 0.9 1.0 --seeds 0 1 2 --tag sampling
```
# 1d Second LLM
```
uv run python prompting_experiment.py --model meta-llama/Llama-3.2-3B-Instruct --templates classify identify detect --tag llama
```
# 2a LoRA rank
```
uv run python finetune_experiment.py --ranks 4 16 64 --tag rank
```
# 2b QLoRA
```
uv run python finetune_experiment.py --ranks 4 16 64 --quant4 --tag rank
```
# 2c Alpha
```
uv run python finetune_experiment.py --ranks 16 --alphas 8 16 64 --tag alpha
```
# 2d Best setting, extra seeds
```
uv run python finetune_experiment.py --ranks 16 --alphas 32 --seeds 1 2 --tag best
```
# 2e Best adapter on test
```
uv run python prompting_experiment.py --adapter adapters/rank_lora_r16_a32_s0 --tag best_ft
```
# 3a Out-of-domain (HateCheck)
```
uv run python prompting_experiment.py --test hatecheck --n-test 1000 --templates classify --tag ood
```
```
uv run python prompting_experiment.py --test hatecheck --n-test 1000 --adapter adapters/rank_lora_r16_a32_s0 --tag ood_ft
```
# 3b Paraphrases
```
uv run python make_paraphrases.py --model meta-llama/Llama-3.2-3B-Instruct --n 300 --output data/paraphrases.csv
```
```
uv run python robustness_experiment.py --paired data/paraphrases.csv --tag para
```
```
uv run python robustness_experiment.py --paired data/paraphrases.csv --adapter adapters/rank_lora_r16_a32_s0 --tag para_ft
```
# 3c Noise
```
uv run python robustness_experiment.py --noise typos case --rates 0.1 0.3 --tag noise
```
```
uv run python robustness_experiment.py --noise typos case --rates 0.1 0.3 --adapter adapters/rank_lora_r16_a32_s0 --tag noise_ft
```
# 4 Figures
```
uv run python plot_results.py
```
