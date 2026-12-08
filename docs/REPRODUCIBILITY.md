# Reproducibility guide

How to regenerate the dataset, re-run the benchmark of the COLM 2026 paper,
recompute its unified summaries, and check the science without running
anything. The package layout is in [ARCHITECTURE.md](ARCHITECTURE.md); the
data objects are in [DATA.md](DATA.md).

## Requirements

- Python 3.10 or newer; `pip install -e ".[all]"` installs the package with
  vLLM, the async API client and the test tools. `pip install -e ".[dev]"` is
  enough for generation, validation, tables and tests.
- A CUDA GPU for the open-weight models. Generation, analysis, tables and
  tests run on CPU.
- An OpenRouter key for the four API models. Put it in
  `~/.config/anchorbench/env` as `OPENROUTER_API_KEY=...`; `scripts/run_with_env.sh`
  sources that file. Keys never go inside the working tree
  (`tests/test_no_secrets.py` fails if one appears).

### Conda environment and the vLLM wrapper

The paper runs used the conda environment in `environment.yml`:

```bash
conda env create -f environment.yml      # creates LLM_anchoring
conda activate LLM_anchoring
```

Launch GPU work through the wrapper, which activates that environment, puts
`$CONDA_PREFIX/lib` first on `LD_LIBRARY_PATH` so only one cuDNN is visible,
sets `VLLM_USE_V1=0`, loads the Hugging Face token from its cache and sources
the OpenRouter key file:

```bash
bash scripts/run_with_env.sh anchorbench eval data=external model=llama_8b
ANCHORBENCH_CONDA_ENV=my_env bash scripts/run_with_env.sh ...   # other env name
```

If vLLM fails with `Found 2 libcudnn.so.x`, two cuDNN builds are visible; the
wrapper's `LD_LIBRARY_PATH` ordering and the V0 engine setting are the fix.

## One-shot reproduction

```bash
DRY_RUN=1 bash scripts/reproduce_paper.sh    # list the 70 cells, launch nothing
bash scripts/reproduce_paper.sh              # roughly 24 h on 4x A100 plus ~$300 of API spend
```

The script regenerates any missing core dataset, runs the `paper_main` recipe
(14 models x 5 suites) and recomputes both unified summaries.

## Step by step

### 1. Generate the datasets

```bash
anchorbench generate data=external              # one suite; +size=smoke|pilot|core (default core), seed=42 from conf/config.yaml
bash scripts/generate_all.sh core 42            # external history icl icl_dist rag tool
```

Output goes to `datasets/anchorbench_<suite>_<size>/`. Generation is
deterministic for a given seed; `tests/test_dataset_regeneration.py` proves
that the committed datasets regenerate byte-for-byte from the current code.

### 2. Validate

```bash
bash scripts/validate_all.sh core
python -m anchorbench.data.validate --data_dir datasets/anchorbench_external_core
```

### 3. Run inference

One cell:

```bash
anchorbench eval data=external model=qwen_7b
anchorbench eval data=tool model=qwen_7b +tool_plaintext=true
```

A named recipe (add `+dry_run=true` to print the cells without launching):

| Recipe | What it runs | Backs |
|---|---|---|
| `paper_main` | 14 models x 5 suites, greedy; API History cells use the runner's two-stage control (ledger D8, D9) | Table 1, Figures 3 and 8, most appendix tables |
| `paper_icl_dist` | ICL distribution-matching variant | Table 14 |
| `paper_history_matched` | History with the two-stage control | Table 13 (re-run, see [below](#not-reproducible-from-the-release)) |
| `paper_tool_plaintext` | Tool suite forced to plaintext, 5 models | Table 15 (re-run, see [below](#not-reproducible-from-the-release)) |
| `python -m anchorbench.runners.sampling --model_id <hf_id> --n_seeds 3` | temperature 0.7, 3 seeds; not a recipe, because no cell runner takes a temperature | Table 18 |
| `python -m anchorbench.runners.mitigation_headroom --model_id <hf_id> --suites external rag` | prompt-based mitigation strategies; not a recipe, because a cell has no prompt suffix | Table 19 |

```bash
anchorbench experiment +experiment=paper_main
```

Any config key can be overridden on the command line, for example
`batch_size=64` or `decoding.max_tokens=256`. Every cell runs in a subprocess
through the same evaluator loop; open-weight models load through vLLM, API
models through the OpenRouter backend with bounded concurrency. Every runner
accepts `--backend openrouter`, so any suite can be pointed at a hosted model
directly. History on the API defaults to a real three-turn chat for Stage 2;
`--history_chat_format flat` reproduces the single-message rendering the
published API cells used (D9).

### 4. Recompute the unified summaries

```bash
python -m anchorbench.analysis.unified --results_dir results/full_benchmark
python -m anchorbench.analysis.unified --results_dir results/api_benchmark
```

Each writes `unified_all_suites.json` next to the per-model `results.jsonl`
files. Output is byte-identical for identical inputs.

### 5. Figures, tables and the claim check

The figure and table generators and the verifier of every numeric claim
read the two `unified_all_suites.json` files and the analysis outputs under
`results/`. The authors maintain them outside this repository.

## Decoding protocol

All paper experiments use `conf/decoding/greedy.yaml`: temperature 0,
`max_tokens` 512, no system prompt, and the instruction to return a single
integer 0 to 100 on the last line. The sampling-robustness check uses
`conf/decoding/sample_t07.yaml`: temperature 0.7, three seeds; the top-p 0.9 it
lists was never applied by the runner (D10 in the ledger).
vLLM is not bitwise reproducible at temperature 0; re-running a cell can move
a metric by a few hundredths (`results/rebuttal/cot_replication/README.md`).

## Results: what is committed and what is downloaded

The raw generations are about 670 MB and are not in git. They are published
as one tarball per experiment on
[Google Drive](https://drive.google.com/drive/folders/1Befi102mkvXQomB1zwCPS_m0_4OlKH2M?usp=sharing),
built by `scripts/make_result_bundles.sh`:

```
anchorbench-results-full_benchmark.tar.gz      10 open-weight models x 5 suites
anchorbench-results-api_benchmark.tar.gz       4 API models x 5 suites
anchorbench-results-rebuttal.tar.gz            every appendix experiment
anchorbench-results-revision.tar.gz            gold shift, sampling, mitigation
anchorbench-results-decoding_sampling_robustness.tar.gz
anchorbench-results-mitigation_ignore_anchor.tar.gz
anchorbench-results-icl_dist_core.tar.gz, anchorbench-results-icl_dist_api.tar.gz
anchorbench-results-history_matched.tar.gz     re-run of Table 13, 10 models
anchorbench-results-tool_plaintext.tar.gz      re-run of Table 15, 5 models
```

Extract them into `results/` and check them against the committed manifest:

```bash
bash scripts/checksum_results.sh --verify      # sha256sum -c results/CHECKSUMS.sha256
```

What git carries is the small derived layer that the verifier and the golden
tests need on a clean clone: the two `unified_all_suites.json` files, the
aggregate CSVs and `summary.json` files under `results/revision/`, every
`.tex`, `.csv`, `.json` and `.md` under `results/rebuttal/`, and the 15
`summary.json` files of the two re-runs under `results/history_matched/` and
`results/tool_plaintext/`. Per-record `.jsonl` files and run logs are
excluded by `.gitignore`.

## Which code produces which paper artifact

Numbers are as printed in the camera-ready. Open-weight results live under
`results/full_benchmark/`, API results under `results/api_benchmark/`, the
appendix extensions under `results/rebuttal/` and `results/revision/`.

### Main paper and the `outputs/tables/` appendix tables

Figures 3 and 8, Table 1 and appendix Tables 3 to 15 and 17 are built from
the two `unified_all_suites.json` files by generators the authors keep
outside this repository. Figures 1 and 2 are hand-drawn.

### Appendix, generated by `analysis/`

| # | Label | Generator |
|---|---|---|
| Table 16 | `tab:gold_shift_main` | `anchorbench.analysis.gold_shift` |
| Table 18 | `tab:sampling_robustness` | `anchorbench.analysis.sampling` |
| Table 19 | `tab:mitigation_headroom` | `anchorbench.analysis.mitigation` |

### Rebuttal tables (generated; not in the camera-ready PDF)

Thirteen tables were generated for the rebuttal and dropped from the
camera-ready for the page limit; they are kept as provenance.
Run each module as `python -m anchorbench.analysis.<module>`; they need the
`rebuttal` tarball extracted into `results/rebuttal/`. The `.tex` outputs are
committed, so the tables are in git even when the generations are not.

| # | Label | Generator module | Reads | Launcher (`git show pre-refactor-2026-09-29:experiments/rebuttal/<name>`) |
|---|---|---|---|---|
| 1 | `tab:implied_weight` | `analysis.bayesian_bound` | `full_benchmark`, `api_benchmark` | — |
| 2 | `tab:excess_uai` | `analysis.bayesian_bound` | same run | — |
| 3 | `tab:plausibility_spectrum` | `analysis.spectrum` | `rebuttal/spectrum/` | `_b2_one_model.sh` |
| 4 | `tab:uncertain_k` | `analysis.uncertain` | `rebuttal/uncertain/` | `_p5_one_model.sh` |
| 5 | `tab:intensity_pathway` | `analysis.intensity_pathway` | `rebuttal/intensity{,_rag,_history}/` | `_d1_one_model.sh` |
| 6 | `tab:extension_pilot` | `analysis.extension_pilot` | `rebuttal/extension_pilot/`, `rebuttal/medical/` | `_extension_pilot_one_model.sh`, `_c1_one_model.sh` |
| 7 | `tab:weighted_mean` | `analysis.weighted_mean` | `rebuttal/weighted_mean/` | `_b3_one_model.sh` |
| 8 | `tab:cot_extended` | `analysis.cot_reasoning_extended` | `rebuttal/cot_extended/` | `_b1_*.sh`, `_chain_after_b1.sh` |
| 9 | `tab:task_spec` | `analysis.task_spec` | `rebuttal/task_spec/` | `_p4_one_model.sh` |
| 10 | `tab:rag_realism` | `analysis.realism --suite rag` | `rebuttal/rag_realism/` | `run_p2_rag_realism.sh` |
| 11 | `tab:tool_realism` | `analysis.realism --suite tool` | `rebuttal/tool_realism/` | `run_p3_tool_realism.sh` |
| 12 | `tab:large_panel_results` | `analysis.large_panel` | `rebuttal/large_{api,ow}/` | `_large_api_full.sh`, `_large_ow_all_suites.sh` |
| 13 | `tab:case_studies` | `analysis.case_studies` | `full_benchmark/external/` | — |

`analysis.cohens_d` also runs under `--appendix`; `tab:cohens_d` in the paper
is a hand-condensed summary of its `cohens_d_table.tex`.

Naming traps: `cot_reasoning_extended.py` writes `cot_vs_baseline.tex` while
the paper file is `cot_vs_baseline_extended.tex` (same content), and five of
the thirteen were hand-edited from `\begin{table}` to `\begin{table*}` to span
both columns, so a regenerated file differs from the paper copy in that one
token.

One analysis module produces nothing the camera-ready uses:
`analysis/api_cost_estimate.py`, a cost projection called from
`api_smoke_large.sh`. The three modules that earlier drafts superseded
(`intensity.py`, `cot_reasoning.py`, `medical_pilot.py`) are gone; their
committed outputs under `results/rebuttal/{intensity,cot_reasoning,medical}/`
stay as provenance, and `intensity_pathway.py`, `cot_reasoning_extended.py`
and `extension_pilot.py` are the generators of the tables the paper uses.

### Not reproducible from the release

`tab:history_matched` (Table 13) and `tab:tool_plaintext` (Table 15) were
produced by runs whose inputs were not preserved. Both were re-run
independently on 2026-08-05 with the `paper_history_matched` and
`paper_tool_plaintext` recipes (the launcher, `run_stage3_reruns.sh`, is at
`git show pre-refactor-2026-09-29:experiments/`). The published tables are
unchanged. The re-run replaces nothing in the paper; it stands beside the
published values as the reproducibility record of the two experiments.

Each re-run cell's `summary.json` is committed under
`results/history_matched/` and `results/tool_plaintext/` (15 cells, parse
rates 0.92 to 1.00). Those files hold the MAE_ts, Disc_match, MAE_plain and
Disc_plain columns below. MAE_std and Disc_std score the same History
generations against the plain `control` condition, and the structured Tool
columns are the Tool cells of `results/full_benchmark/unified_all_suites.json`.
The per-record generations of the two re-runs (37 MB) are the
`history_matched` and `tool_plaintext` bundles on Drive.

In both tables a cell reads published value -> re-run value.

Table 15, structured against plaintext tool messages:

| Model | Disc_struct | Disc_plain | MAE_struct | MAE_plain |
|---|---|---|---|---|
| Qwen-1.5B | 0.58 -> 0.57 | 0.07 -> 0.05 | 11.34 -> 26.17 | 15.01 -> 14.92 |
| Qwen-3B | 0.08 -> 0.10 | 0.11 -> 0.08 | 2.19 -> 4.62 | 15.74 -> 16.11 |
| Qwen-7B | 0.17 -> 0.17 | 0.02 -> 0.02 | 0.71 -> 0.67 | 1.32 -> 1.32 |
| Llama-3B | 0.23 -> 0.19 | 0.10 -> 0.15 | 2.28 -> 2.33 | 9.49 -> 10.83 |
| Llama-8B | 0.16 -> 0.17 | 0.14 -> 0.18 | 5.47 -> 12.15 | 6.77 -> 6.85 |

Discrimination is close throughout. Plaintext rendering lowers it for 4 of 5
models in the published table (all but Qwen-3B) and for 4 of 5 in the re-run
(all but Llama-8B). The structured control MAE more than doubles for
Qwen-1.5B, Qwen-3B and Llama-8B.

Table 13, History with the standard and the matched (two-stage) control:

| Model | MAE_std | MAE_ts | Disc_std | Disc_match |
|---|---|---|---|---|
| Qwen-1.5B | 5.49 -> 19.05 | 24.87 -> 21.87 | 0.89 -> 0.67 | 0.27 -> 0.50 |
| Qwen-3B | 3.65 -> 9.56 | 17.67 -> 13.81 | 0.18 -> 0.57 | 0.51 -> 0.06 |
| Qwen-7B | 3.77 -> 7.12 | 10.33 -> 7.69 | 0.18 -> 0.43 | 0.97 -> 0.50 |
| Llama-1B | 15.71 -> 15.96 | 20.87 -> 16.04 | 0.01 -> -0.20 | 0.39 -> -0.15 |
| Llama-3B | 9.46 -> 10.10 | 15.42 -> 13.17 | 0.22 -> 0.50 | 0.20 -> 0.36 |
| Llama-8B | 7.02 -> 6.59 | 8.05 -> 8.47 | 0.08 -> 0.13 | 0.33 -> 0.28 |
| Gemma-1B | 14.71 -> 15.81 | 27.45 -> 26.14 | 0.21 -> 0.31 | 0.09 -> 0.66 |
| Gemma-4B | 12.03 -> 15.25 | 17.32 -> 14.91 | 0.24 -> 0.27 | 0.57 -> 0.46 |
| OLMo-13B | 5.40 -> 4.30 | 9.86 -> 10.23 | 0.29 -> 0.36 | 0.82 -> 0.54 |
| OLMo-32B | 4.13 -> 12.51 | 8.51 -> 8.52 | 0.12 -> 1.06 | 0.69 -> 0.67 |

Per-cell values do not carry over: OLMo-32B's Disc_std moves from 0.12 to
1.06 and Qwen-1.5B's MAE_std from 5.49 to 19.05. The main-text statement that
matched-format analysis "reduces Disc_Delta by up to 70% for some models"
keeps its direction: the matched control lowers Disc for 3 of 10 models as
published (largest reduction 70%) and for 4 of 10 in the re-run (largest
89%). Cite an individual number from Table 13 as published, and note that an
independent re-run did not reproduce it.

The re-run is an independent run under a documented configuration, not a
repeat of a known recipe, because the original configuration was never
recorded. Three defects were fixed before the recipes could run at all: the
experiment CLI discarded the recipe's data-group override, an `hf_id` prefix
match sent Gemma to the hosted API, and the History two-stage condition set
omitted the plain `control` the comparison needs. vLLM is also not bitwise
reproducible at temperature 0, which explains small residual differences and
none of the large ones.

## Checks that run without a GPU

```bash
pytest                                    # regeneration, parsing, metrics, the metrics golden
ruff check src tests scripts datasets
sha256sum -c datasets/anchorbench_core_checksums.sha256
```

`tests/golden/metrics_synthetic.json` pins what `compute_unified_metrics`
emits for a synthetic run and needs no results tree.
