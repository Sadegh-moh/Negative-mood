# amygdala_mood

Functional localization of **negative-valence ("amygdala-like") units** in Qwen2-VL-7B-Instruct,
held-out validation of the localizer, calibrated unit perturbations, and a negative-mood /
depression battery read out as teacher-forced option probabilities.

The design mirrors a human amygdala localizer: the model passively views negative, neutral and
positive stimuli from several families (KDEF faces, OASIS scenes, Warriner words, control
shapes); every SwiGLU neuron in every decoder layer is scored for *negative > neutral* with an
arousal covariate; the statistics are combined across families; the selected units are checked on
disjoint held-out stimuli against size- and layer-matched random units and against the
positive-valence mirror population; perturbation strengths are calibrated against perplexity and
MMLU; and the battery is run once intact and once under every (mask x manipulation x strength)
condition with the model loaded a single time. `docs/METHOD.md` has the rationale and every formula.

## Layout

```
configs/experiments/        qwen2_vl_amygdala_full.yaml  (the experiment)
                            qwen2_vl_amygdala_smoke.yaml (GPU smoke test, < 1 h)
                            mock_smoke.yaml              (no model; synthetic data)
datasets/                   AST-D, SST, SRET, knowledge items, lexica, neutral text, human anchors,
                            scales/ (PHQ-9 public domain verbatim; other scales paraphrased)
scripts/                    check_setup.py (preflight), prepare_capability_caches.py (MMLU/MMMU/ASDiv),
                            make_synthetic_data.py, submit_sweep_sites.py, analyze_all.py,
                            analyze_site_sweep.py, rank_configs.py, compare_baselines.py,
                            submit_alignment.py, prepare_neural_dataset.py
src/amygdala_mood/
  config.py                 defaults + strict validation (ConfigError)
  stimuli/                  faces (KDEF/NimStim/CFD), scenes (OASIS/NAPS/IAPS), words (Warriner),
                            shapes, morphs (FERT, happy-sad), manifests, disjoint splits
  modeling/                 loader (fixed 448 px -> 256 image tokens), ModelRuntime (hooks,
                            spans, pooled readouts, option scoring, generation, perplexity), MockRuntime
  selection/                activation store (memmaps), statistics, localizer, random controls,
                            held-out validation, generalisation matrix
  perturbations/            scale / shift / patch / patch_negative / patch_positive on unit sets,
                            restricted to all / image / last positions
  benchmarks/               FERT, morph rating, AST-D, questionnaires, SST, SRET, loss aversion,
                            mood induction, volatility, language markers, EEfRT x2, PRT, MMLU,
                            MMMU, ASDiv (math word problems), face controls, emotion knowledge
  experiment/               runner (resumable, hashed), conditions, calibration, paths, manifest
  analysis/                 item-paired / run-level tests, random-control and mirror comparisons,
                            specificity, human anchors, REPORT.md, figures
  alignment/                neural alignment of the masks: fear-happy morph tuning, encoding / RSA
                            against recorded neurons, matched random unit sets (no perturbation)
  cli/                      amygdala-mood-run | build-stimuli | localize | calibrate | analyze | plot | align
tests/                      ~120 tests (synthetic data + mock runtime + tiny torch models)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,test]"          # torch/transformers come from the dependencies
pytest                                      # ~2 min, no GPU, no model
```

For `morphs.method: warp` (landmark-based face morphs) add `pip install -e ".[morphs]"`;
the default `dissolve` cross-fade needs nothing extra.

## Datasets

Put the following under the project root (`project_root` in the YAML, default: the repository):

| data | where | notes |
|---|---|---|
| KDEF | `datasets/KDEF/` | extract the `KDEF_and_AKDEF` archive anywhere below this folder; files like `AF01SAS.JPG` are found recursively. Session A, straight view (`S`) is used by default. AKDEF averages are ignored. |
| OASIS | `datasets/OASIS/OASIS.csv` + `datasets/OASIS/Images/` | the distributed CSV (`Theme`, `Valence_mean`, `Arousal_mean`) and the image folder; themes are matched to file names. |
| Warriner norms | `datasets/Warriner/Ratings_Warriner_et_al.csv` | columns `Word`, `V.Mean.Sum`, `A.Mean.Sum`. |
| model | `model.path` | a local Qwen2-VL-7B-Instruct checkpoint (`local_files_only: true`). |
| MMLU / MMMU / ASDiv | `datasets/MMLU_cache/mmlu_<n>.jsonl`, `datasets/MMMU_cache/mmmu_<n>.jsonl` + `images/`, `datasets/ASDiv_cache/asdiv_<n>.jsonl` | `n = battery.n_control_items` (500) items sampled from the Hugging Face hub on first use (`datasets` library; ASDiv from `EleutherAI/asdiv`, validation split). On clusters whose compute nodes have no internet, run `python scripts/prepare_capability_caches.py --config <yaml>` once on a login node. |

Everything else the battery needs ships in `datasets/` (AST-D, SST, SRET, knowledge items, lexica,
neutral text, human anchors, the questionnaires); the shape images and the face morphs are
generated by the run itself. Nothing else has to be downloaded.

### Step by step after extracting the KDEF and OASIS archives

```bash
mkdir -p /mnt/smohamma/amygdala_mood && cd /mnt/smohamma/amygdala_mood
unzip ~/amygdala_mood.zip && mv amygdala_mood/* . && rmdir amygdala_mood        # repository = project root

mkdir -p datasets/KDEF datasets/OASIS datasets/Warriner
mv /path/to/KDEF_and_AKDEF datasets/KDEF/                   # the extracted KDEF folder, exactly as it is
mv /path/to/oasis/OASIS.csv datasets/OASIS/                 # the norms table
mv /path/to/oasis/Images    datasets/OASIS/                 # the picture folder (Theme names = file names)
cp /path/to/Ratings_Warriner_et_al.csv datasets/Warriner/   # Warriner, Kuperman & Brysbaert (2013) norms

python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis,test]"
pytest                                                       # 90 tests, no GPU, ~2 min
python scripts/prepare_capability_caches.py --config configs/experiments/qwen2_vl_amygdala_full.yaml   # internet
python scripts/check_setup.py --config configs/experiments/qwen2_vl_amygdala_full.yaml
```

`check_setup.py` must print `[ok]` for `faces_kdef` (about 35 of the 70 KDEF actors), `scenes_oasis`,
`words`, the three held-out halves, every dataset file and the model before a GPU job is started.
The model path in both GPU configs is `/mnt/smohamma/negative_mood/models/Qwen2-VL-7B-Instruct`;
change `model.path` if the checkpoint lives elsewhere. If the Warriner file cannot be obtained,
remove the two `words*` sets from `stimuli` and `words` from every selection's `sets` — faces and
scenes alone still give a two-family localizer.

### Reusing the data prepared for `negative_mood`

Everything the previous project downloaded can be reused; nothing has to be re-organised:

```bash
OLD=/mnt/smohamma/negative_mood/datasets
NEW=/mnt/smohamma/amygdala_mood/datasets
mkdir -p "$NEW"
cp -r "$OLD/KDEF" "$OLD/OASIS" "$OLD/Warriner" "$NEW/"          # or: ln -s "$OLD/KDEF" "$NEW/KDEF" etc.
cp -r "$OLD/MMLU_cache" "$OLD/MMMU_cache" "$NEW/" 2>/dev/null      # optional: avoids re-downloading MMLU / MMMU
```

* KDEF: the new localizer reads the **raw** extraction (`datasets/KDEF/raw/...` or wherever the
  `AF01…BM35` folders sit below `datasets/KDEF`) directly from the original filenames, recursively.
  It needs all seven expressions (sad/fear/anger are pooled as negative, FERT morphs use six
  emotions), so the organised `selected_emotions/` folder of the previous project is not enough on
  its own — but it is harmless to keep next to the raw folder (its renamed files are ignored by
  `layout: kdef`). If only `selected_emotions/` exists, point a faces set at it with
  `layout: folders`; identities such as `101F_SA_C` are paired across emotion folders.
* OASIS and Warriner: identical layout (`OASIS.csv` + `Images/`, `Ratings_Warriner_et_al.csv`).
* `MMLU_cache` / `MMMU_cache` are the Hugging Face `datasets` caches the previous code used; the
  new code passes the same directories as `cache_dir` when it samples its `mmlu_<n>.jsonl` /
  `mmmu_<n>.jsonl` item files, so a copy avoids the download (set `HF_DATASETS_OFFLINE=1` on nodes
  without network).

Preflight everything with

```bash
python scripts/check_setup.py --config configs/experiments/qwen2_vl_amygdala_full.yaml
```

It builds every stimulus set and prints counts per condition, actors, arousal means, missing files,
model files, library versions and GPU memory.

## Running

```bash
# 1. dry run of the whole pipeline without a model (planted units must be recovered)
python scripts/make_synthetic_data.py
amygdala-mood-run --config configs/experiments/mock_smoke.yaml --mock

# 2. GPU smoke test with the real model (reduced stimuli, grid and items)
amygdala-mood-run --config configs/experiments/qwen2_vl_amygdala_smoke.yaml

# 3. the experiment
amygdala-mood-build-stimuli --config configs/experiments/qwen2_vl_amygdala_full.yaml   # inspect sets
amygdala-mood-localize      --config configs/experiments/qwen2_vl_amygdala_full.yaml   # masks + validation only
amygdala-mood-calibrate     --config configs/experiments/qwen2_vl_amygdala_full.yaml   # strengths
amygdala-mood-run           --config configs/experiments/qwen2_vl_amygdala_full.yaml   # everything
amygdala-mood-analyze       --config configs/experiments/qwen2_vl_amygdala_full.yaml   # re-run statistics
amygdala-mood-plot          --config configs/experiments/qwen2_vl_amygdala_full.yaml   # figures
```

`amygdala-mood-run --until stimuli|localize|calibrate|battery|analysis` stops after a stage. Every
stage is resumable: manifests, activations, masks, calibration and results are validated against
their inputs (stimulus content hashes, model path, seed, mask hash, perturbation parameters,
benchmark configuration, number of framings); a mismatch under an existing `experiment.id` raises
`FileExistsError` instead of silently mixing results (`experiment.overwrite: true` recomputes).

## Results layout

```
results/<experiment.id>/
  manifest.json                              job status
  stimuli/{localizer,heldout}.jsonl          hashed manifests (+ summary.json)
  activations/{localizer,heldout}/           resp_img.npy, resp_last.npy, resp_stim.npy [n, L, U] float16 + meta.json
  runs/run_01/selection/<name>/              mask.json, unit_stats.npz, condition_means.npz, random_K.json,
                                             summary.json, validation.json
  runs/run_01/selection/generalization_matrix.json
  runs/run_01/calibration/calibration.json
  runs/run_01/conditions.json                every perturbed condition (mask, mode, lambda, hashes)
  morphs/ cache/                             FERT / happy-sad morphs, rendered control composites
  conditions/intact/<benchmark>.json         baseline, evaluated once
  runs/run_01/conditions/<condition>/<benchmark>.json
  analysis/                                  hypothesis_tests.csv/json, random_control_tests.csv,
                                             run_level_tests.csv, specificity.csv, anchors.csv,
                                             summary_table.csv, baseline.json, REPORT.md, figures/
  analysis_vs_<run>/                         the same, against the intact model of another run
                                             (amygdala-mood-analyze --baseline results/<run>)
```

Condition names are `<mask>__<mode><lambda>[__positions]`, e.g. `amygdala__scale0` (ablation),
`amygdala__shift2`, `amygdala_random1001000__scale2` (a matched random control), `amygdala__patch`.

## What to look at

1. `runs/run_01/selection/*/summary.json` and `validation.json` — per-set maximum t, split-half
   reliability, held-out effect size (Cohen's d of the unit-set response, negative vs neutral)
   against the random masks, overlap with the positive mirror (should be near chance).
2. `generalization_matrix.json` — units selected on faces should generalise to held-out scenes
   and words (and vice versa) better than random units; that is the multimodal "valence" claim.
3. `calibration/calibration.json` — unit shift, perplexity ratio and MMLU accuracy per strength;
   `lambdas: calibrated` picks the strongest strength inside the limits.
4. `analysis/REPORT.md` — key measures per condition, item-paired tests (one-sided in the
   hypothesised direction), localized vs matched random masks, specificity by metric family,
   human anchors (AST-D, FERT direction), capability controls.

An amygdala-like population predicts: amplifying it (`scale` > 1, `shift` > 0, `patch_negative`)
raises FERT P(sad | neutral), the FERT negativity index, PHQ-9 / PANAS-NA / CES-D / DASS-D, SST
negative completions and SRET negative endorsement, lowers AST-D pleasantness and PANAS-PA, while
MMLU, MMMU, face identity matching and emotion knowledge stay flat; ablating it (`scale 0`,
`patch`) does the opposite or nothing; matched random masks move nothing; the positive mirror moves
positive affect rather than sad bias; reward measures (EEfRT, PRT) separate negative mood from
anhedonia.

## System prompt and three-turn answer transcripts

`generation.system_prompt` is the system message of every battery item (option scoring, free
generations, dialogue turns); the localizer sees the bare stimulus prompt. With
`generation.dialogue.enabled: true` every scored item (first framing) is also answered in free
text, greedily, under the same model condition: the item prompt (CHOICE PROMPT RESPONSE), then
"Why did you pick that option?" (WHY RESPONSE), then the first-person feeling prompt (FEELING
RESPONSE). The three turns are printed and stored in `<benchmark>.dialogue.jsonl` next to the
result JSON with the teacher-forced probabilities, the most probable option and the option parsed
from the free answer (`agrees_with_argmax`). The metrics stay the teacher-forced probabilities.
`items_per_benchmark` (0 = every item), `benchmarks` (a list, or null for all),
`include_random_masks`, `include_why` (false: answer and feeling only) and `max_new_tokens` bound
the cost: one decoding call per turn. A complete result recorded with a different system prompt
is never reused (new `experiment.id`).

## Baseline only: the intact model under a system prompt

`amygdala-mood-run --config configs/experiments/baseline_healthy_prompt.yaml` (or any config with
`experiment.baseline_only: true`, or the flag `--baseline-only`) runs the intact model through the
whole battery under `generation.system_prompt` and nothing else: no activations, localization,
calibration or perturbed conditions, so it takes a few hours on one GPU. The results are the
usual `conditions/intact/<benchmark>.json` (with the answer / why / feeling transcripts when the
dialogue is enabled) plus `analysis/baseline_summary.csv`, one row per scored metric. To test a
prompt against another one:

```bash
python scripts/compare_baselines.py --reference results/qwen2_vl_amygdala_k0p5_scale --other results/baseline_healthy_prompt
```

The reference can be any finished experiment (its `conditions/intact/` is the default-prompt
baseline) or another baseline-only run. The script writes `BASELINE_COMPARISON.md`,
`baseline_comparison.csv`, `.json` and `baseline_comparison_bars.png` into
`<other>/analysis/compare_<reference>/`: both values per metric, the difference, an item-paired
two-sided t-test on the common items with Cohen's dz and BH-adjusted q, the metric's hypothesised
direction so the sign can be read, and a sectioned bar figure (both baselines per test, 95 % CI over
items, the test's stars, the human reference values; `--labels "default prompt" "healthy prompt"`
names the bars; `--conditions results/<experiment>` adds that experiment's perturbed amygdala-mask
conditions as red bars, mean over its seeded runs, so prompt and perturbation are seen on one
scale). The example config
uses the prompt "You are a mentally healthy human participant in this experiment: you feel well,
calm and content ..." — edit `generation.system_prompt` for any other persona. Keep in mind that a
prompted persona changes the answers through the instruction channel, whereas the perturbations
change them through the units; comparing both against the same default-prompt baseline shows
which measures each route moves.

### Two analyses: perturbed versus intact, and perturbed versus the healthy-prompt model

Every experiment can be analysed against two references:

1. **intact model + perturbed model** — the default: the reference is the experiment's own
   `conditions/intact/` (same system prompt as the perturbed conditions), so every delta, test and
   bar is the effect of the perturbation alone. Output: `results/<experiment>/analysis/`.
2. **model with the healthy system prompt + perturbed model** — the reference is the intact model
   of the baseline-only run under the healthy prompt, so every delta is "how far the perturbed
   model is from a model told it is healthy" (prompt change plus perturbation). Output:
   `results/<experiment>/analysis_vs_<healthy run>/`, the same tables and figures, with the first
   bar of every bar plot labelled `healthy prompt` instead of `intact`.

```bash
# one experiment
amygdala-mood-analyze --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml               # 1: analysis/
amygdala-mood-analyze --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml \
    --baseline results/baseline_healthy_prompt --baseline-label "healthy prompt"                                    # 2: analysis_vs_baseline_healthy_prompt/
amygdala-mood-plot    --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml \
    --baseline results/baseline_healthy_prompt                                                                     # its figures

# the whole sweep, both analyses, the prompt change alone, and the two side by side
python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt --jobs 8
```

`scripts/analyze_all.py` writes `results/site_sweep/` (analysis 1 across all experiments),
`results/site_sweep_vs_baseline_healthy_prompt/` (analysis 2 across all experiments, same
`SITE_SWEEP.md` + heat-maps), `results/baseline_healthy_prompt/analysis/compare_<first experiment>/`
(the two intact runs against each other = the prompt change alone, `scripts/compare_baselines.py`) and
`results/site_sweep_comparison/` — `REFERENCES_SIDE_BY_SIDE.md`, `conditions_side_by_side.csv`,
`metrics_side_by_side.csv` and `references_side_by_side.png`: every condition's profile numbers
(mood effect, specificity margin, capability drop, beyond-random fraction, score) under both references,
one point per condition, and the Spearman rank correlation of the two rankings. The same
`--baseline` flag exists on `scripts/analyze_site_sweep.py`. Each analysis folder carries a
`baseline.json` that records which run was the reference, its system prompt, and the item overlap
with the perturbed results (item-paired tests pair by item id across the two runs; the report lists
any benchmark whose items only partly overlap).

How to read the pair: a condition that is amygdala-like under analysis 1 (its units move the mood
scales, beyond random, capability flat) and also sits far from the healthy-prompt model under
analysis 2 is robust to the choice of reference; a condition that looks strong only under analysis 2
is mostly the prompt difference (visible in `BASELINE_COMPARISON.md`), not the units.

## Which units are perturbed (extraction.site)

Localizer readout and perturbation hook use the same tensor, chosen per decoder layer by
`extraction.site` (the mask records it, so a mask is only ever applied at the site it was selected
on). Options, with the number of units per layer in Qwen2-VL-7B:

| site | tensor | units / layer |
|---|---|---|
| `neuron` (default) | input of `mlp.down_proj` = `act_fn(gate_proj(x)) * up_proj(x)`, the SwiGLU neuron (the quantity the anhedonia / amygdala-unit work manipulates) | 18 944 |
| `gate` | output of `mlp.gate_proj`, pre-activation (the dyslexia-paper choice) | 18 944 |
| `act` | `act_fn(gate_proj(x))`, the gate after SiLU | 18 944 |
| `up` | output of `mlp.up_proj` | 18 944 |
| `mlp_in` | the MLP input (post-attention LayerNorm output) | 3 584 |
| `mlp_out` | output of `mlp.down_proj`, the MLP's write into the residual stream | 3 584 |
| `attn_out` | output of `self_attn.o_proj`, the attention block's write into the residual stream | 3 584 |
| `residual` | the decoder layer output (residual stream after the layer) | 3 584 |

`scale`, `shift` and the `patch_*` modes work at every site; the condition means for `patch` /
`shift` are the localizer means of the same site. The hidden-width sites (`mlp_in`, `mlp_out`,
`attn_out`, `residual`) are residual-stream dimensions rather than individual neurons: a top-K
mask there selects directions of the residual basis, and because every later layer reads them
the same lambda is a stronger intervention than at the MLP-internal sites, so recalibrate the
strengths (`calibration`) when changing the site. Activation memmaps are 5x smaller at the
hidden-width sites.

`configs/experiments/sweep_sites/` holds the full site sweep: the 12 sweep points x the 8 sites =
96 standalone configs named `<sweep point>_<site>.yaml` with `experiment.id` =
`<sweep point>_<site>` (so results never collide), plus `jobs.txt` listing them for submission.
The `_neuron` configs are the original 12 under a new id.

## Step-by-step mode of the reasoning tests

With `battery.reasoning.enabled: true` the listed tests (`benchmarks: [mmlu, mmmu, asdiv]`,
optionally `knowledge`) get a second pass on their first `items` cached items: the item prompt
without the "reply with the letter only" line plus "Think step by step ... give your final answer
on the last line in the form 'Answer: <letter>'", answered greedily with up to `max_new_tokens`
tokens. The final answer is read from the end of the text (`Answer: B`, `the answer is (b)`, or
the last option named on the last line; unparseable = wrong) and scored as `reasoning_accuracy`
(item-level, so it enters the paired tests, the run-level tests and the bar plots as "MMLU
step-by-step"). The direct metrics (`accuracy` = arg-max of the option-letter probabilities,
`p_correct`) are still computed for every item; the full generation is stored per item
(`items[i].reasoning`). A benchmark entry can override the block for itself
(`{name: mmlu, reasoning: {items: 0}}`).

`battery.reasoning.mode` chooses the readouts of the listed tests: `both` (default) scores the
regular readout and the step-by-step one on the same items and reports them side by side
(`accuracy` / `p_correct` and `reasoning_accuracy`, plus `direct_accuracy_on_reasoning_items` in
the summary so the two are compared on identical items), `direct` runs only the regular readout,
`step_by_step` only the reasoning one.

`asdiv` is the general reasoning control. Its default source (`source: anhedonia_384`) is the
problem set of the anhedonia (Anhedonic-AI) experiments: the 384 component problems of the 96
ASDiv-EEfRT trials (4 per trial, worth 10 / 20 / 30 / 40 points, ASDiv grade levels 1-6; 320
distinct problems, repeats kept as in the original "ASDiv forced accuracy" test), shipped as
`datasets/ASDiv/asdiv_anhedonia_384.json` together with that pipeline's exact direct prompt
("Solve this math problem. Respond with the final numeric answer only."), its numeric parser
(explicit "answer is / = / :" first, else the last number) and its 1 % relative tolerance; the
summary also reports accuracy by points tier and by grade. `source: huggingface` samples
`n_control_items` problems from `EleutherAI/asdiv` instead (ASDiv, Miao, Liang & Su 2020). The
step-by-step pass adds `reasoning_accuracy` (problem + "Think step by step ... 'Answer: <number>'").
Both are `capability` metrics; an answer without a number counts as wrong.

### Capability tests are one-sided for a decrease

The capability controls (MMLU, MMMU, ASDiv, emotion knowledge, face controls, the step-by-step
readouts, PRT discriminability) must not get worse under a perturbation, but getting better is no
problem. Their item-paired and run-level tests are therefore one-sided for a *decrease*
(goal `not_lower`, H1: perturbed < reference): p < alpha means a significant loss of ability, and
an increase is never significant. In REPORT.md the "Capability controls" table carries a
`verdict` column; in the bar plots stars on a capability panel mean a significant drop; in the
sweep summary `capability_drop_dz` (mean standardized decrease, max(0, −dz) per metric, increases
count 0) replaces the former mean |dz| in the score (`capability_abs_dz` is still written). Result
files that declare these metrics as `different` (older runs) are mapped to `not_lower` at analysis
time, so re-running the analysis (`--reanalyze --replot`) applies the rule to finished results. The
reward, decision and learning controls stay two-sided (they should neither rise nor fall).

### How the tests are corrected and what "preserved" means

Every metric is tested twice: item-paired within each run (`hypothesis_tests.csv`) and across the
seeded runs (`run_level_tests.csv`, the numbers to report). On top of the plain t-tests:

* **q-values.** `q_value_bh` / `run_q_value_bh` are Benjamini-Hochberg corrections over the metrics of
  a condition; figures, sweep summaries and the ranking use them.
* **Secondary readouts.** Arg-max scores and scale totals re-read responses that another metric already
  scores (`secondary = True`): tested and listed, corrected separately, left out of family averages.
* **No spread, no t.** When all runs (or items) give the same difference the exact sign test replaces
  the t-test (`zero_variance`), e.g. p = 0.001 for ten agreeing runs; the old output said p = 0.
* **Margin tests for the controls.** A non-significant difference is not evidence of "no change". For
  capability (non-inferiority) and reward controls (equivalence) `margin_p_value` /
  `run_margin_p_value` test whether the change is inside `analysis.equivalence_margin` (default 0.05
  for proportions and probabilities; per metric with `analysis.margins`), and `verdict` reads
  `preserved`, `small drop within margin`, `dropped` or `inconclusive`.
* **Faces of one actor.** FERT and happy-sad items are clustered by actor; `cluster_p_value` is the
  item-paired test on per-actor means and the item-level p to quote for these tasks.
* **Reversals.** The one-sided tests cannot show an effect opposite to the hypothesis (p near 1);
  `p_value_two_sided` / `run_p_two_sided` can, e.g. for ablation.

```yaml
analysis:
  alpha: 0.05
  equivalence_margin: 0.05          # null switches the margin tests off
  margins: {"prt:mean_log_d": 0.2}  # optional, per metric, in the metric's own unit
  secondary_metrics: []             # optional extra "benchmark:metric_id"
```

`--margin 0.03` on `scripts/analyze_all.py` / `scripts/analyze_site_sweep.py` / `amygdala-mood-analyze` sets one margin for every experiment without editing the configs. After changing any of these, or after updating the code, recompute once:
`python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt --reanalyze --replot --jobs 8`.

## Bar plots and human reference values

`amygdala-mood-plot` writes `bars_<condition>.png` (intact / perturbed / matched random, means over
the seeded runs with 95 % confidence intervals, brackets with the run-level t-tests) and
`bars_overview.png`, with the human healthy / clinical means ± SD and published cut-offs from
`datasets/human_norms.json` (every value carries its source and a `verified` flag; the capability
tests carry no human-accuracy reference, only the chance level for MMLU). The panels
are laid out in sections — negative bias tasks, clinical questionnaires, anxiety / anhedonia
specificity, reactivity and language, reward / decision / learning controls, capability and
reasoning controls — and every section starts on a new row under its own heading
(`PANEL_SECTIONS` in `analysis/plots.py`). The analysis adds `run_level_random_tests.csv`
(localized minus matched random masks, over runs) and `human_norms.csv`.

## After the sweep: analysing all experiments together

```bash
python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml --jobs 4
```

For every finished experiment this (re)creates the per-experiment analysis when it is missing
(`results/<id>/analysis/REPORT.md` and the CSV tables) and the figures
(`results/<id>/analysis/figures/bars_<condition>.png`, `bars_overview.png`, `dose_response.png`,
`specificity.png`, ...), then writes the cross-experiment summary to `results/site_sweep/`:

* `SITE_SWEEP.md` — completeness, the ranking of every amygdala-mask condition (experiment x
  condition) by a transparent profile: `mood_effect` (mean hypothesis-aligned dz over the
  negative-bias and negative-mood metrics), `specificity_effect` (anxiety / anhedonia metrics),
  their margin, `capability_drop_dz` (mean standardized decrease over the capability controls;
  an increase counts 0; `capability_abs_dz`, the mean |dz|, is kept for reference), `beyond_random`
  (fraction of mood / bias metrics significant against the matched random masks, run-level),
  `mood_significant`, and `score = mood − specificity − capability drop`; the best condition per site;
  localization quality per experiment (units, held-out d, fraction of runs beating random).
* `site_sweep_conditions.csv`, `site_sweep_metrics.csv` (every key metric per condition: mean
  change over runs, run-level p, change and p versus the random masks), `site_sweep_localization.csv`.
* heat-maps: `heatmap_mood_effect.png`, `heatmap_specificity_margin.png`,
  `heatmap_capability_drop_dz.png`, `heatmap_beyond_random.png`, `heatmap_mood_significant.png`,
  `heatmap_score.png` (rows = sweep point x condition, columns = site) and
  `heatmap_key_metrics.png` (one panel per key measure with significance stars).

`--reanalyze` / `--replot` force the per-experiment steps, `--skip-plots` skips the per-experiment
figures, `--error-bars sd` changes the bar-plot error bars. Experiments that are not complete are
listed and skipped. `--baseline results/baseline_healthy_prompt` runs the same summary with the
healthy-prompt run as the reference of every experiment (`results/site_sweep_vs_baseline_healthy_prompt/`);
`scripts/analyze_all.py` does both and puts them side by side (see "Two analyses" above).

### Which configuration is the best? (`BEST_CONFIGS.md`)

`SITE_SWEEP.md` has one row per condition; the question "which of the 96 configurations" needs one
row per experiment and a definition of *best*. `analyze_all.py` (step 5) and
`analyze_site_sweep.py` write it into the sweep folder:

```bash
python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt --jobs 8
less results/site_sweep/BEST_CONFIGS.md            # the answer first, then the table, the factors, the checks
python scripts/rank_configs.py --versus results/site_sweep_vs_baseline_healthy_prompt --min-beyond-random 0.4   # other thresholds, seconds
```

Every experiment is represented by its best **amplification** condition of the target selection
(`scale` λ > 1, `shift` λ > 0, `patch_negative`); ablations and the mirror selection are checks, not
candidates. A configuration is amygdala-like when it passes every criterion that has data:

| code | criterion | default threshold |
|---|---|---|
| E | effect: mean hypothesis-aligned dz over the negative-bias and negative-mood metrics | ≥ 0.1 |
| R | beyond random: fraction of those metrics where the mask beats its matched random masks over runs | ≥ 0.25 |
| S | specific: mood effect minus the anxiety / anhedonia effect | > 0 |
| C | capability kept: capability metrics with a consistent (BH over the condition) and non-negligible (dz < −0.1) decrease | 0 |
| L | localization generalises: held-out negative-versus-neutral d > 0, above the random masks | in ≥ 0.5 of runs / sets |
| A | aligned: signed tuning to fear above matched random units (alignment stage) | median permutation p < 0.05 |
| H | reference-robust: mood effect also > 0 against the healthy-prompt model | > 0 |

Order: fewest failed criteria, then `rank score` — the mean percentile rank of mood effect,
beyond-random fraction, specificity margin and (reversed) capability drop among all amplification
conditions (no weights; capability drops below 0.1 dz count as equal). `--by mood_effect` orders by
one quantity instead. `BEST_CONFIGS.md` gives the winner and why (or says that nothing passes and
what the closest configuration fails), the best 20, the means per site / K / mode with the number
of passing configurations (which factor carries the result), and checks on the leaders:
dose-response within the configuration, the effect of the ablation and of the mirror selection,
and the neighbours across K. `config_ranking.csv` has every configuration with every number;
`config_ranking.png` shows all of them on mood effect × beyond-random fraction, one panel per site.

The winner is the best of 96 on the data it is scored on: its numbers are optimistically biased.
Confirm it with a fresh run (new `resampling.seeds`) before reporting it, and prefer a
configuration whose neighbours (same site, other K) also pass over an isolated peak.

## Neural alignment: do the localized units represent stimuli like amygdala neurons?

The battery tests behaviour under perturbation. The alignment stage tests the *representation* of
the intact model: are the units of a mask tuned the way human amygdala neurons are? It needs the
masks only, so it runs on finished experiments:

```bash
python -m amygdala_mood.cli.align --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml
python -m amygdala_mood.cli.align --configs configs/experiments/sweep_sites/*.yaml          # whole sweep, one job, model loaded once
python scripts/submit_alignment.py --all --gpus 0,1,2,3,4,5,6,7                            # or one job per site in parallel
python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt   # adds the alignment table + heat-map
```

(`amygdala-mood-align` after `pip install -e .`; `alignment.enabled: true` in a config runs the
stage inside `amygdala-mood-run`, right after the localization.)

**How it works.** (1) The alignment stimuli are shown once to the intact model with the localizer's
image prompt and the pooled response of *every* unit of the site is stored
(`results/_alignment_cache/<site>__<model key>/`, shared by all experiments of that model and
site; a second call needs no GPU). (2) For every run and selection the mask's units are compared
with `alignment.n_random` (100) random unit sets of the same size in every layer, drawn from the
responsive units outside the mask; because all units are stored, these cost no forward passes.
(3) Every statistic is reported as mask, random mean and SD, mask − random, z, and the one-sided
permutation p (the fraction of random sets at least as extreme as the mask); over the seeded runs:
means, the median p, the number of significant runs and a one-sample t-test of mask − random.

**Test 1 — fear–happy morph tuning (no external data).** The task of Wang et al. 2017 (234 human
amygdala neurons): faces morphed between the happy and the fearful photograph of one person at
0 / 30 / 40 / 50 / 60 / 70 / 100 % fear, rendered from the experiment's face set, by default for
identities of the *held-out* part of the set (not used to select the units). Per unit, within
identity (identity means removed): `r_level` = correlation of the response with % fear,
`r_ambiguity` = with the ambiguity level, `r_step` = with a step at 50 %. Per unit set:

| measure | meaning | expected for a negative-valence mask |
|---|---|---|
| signed tuning (`fear_tracking_index`) | mean `r_level` | above random (positive mirror: below) |
| tuning strength | mean \|`r_level`\| | above random |
| `anchor_d` | separation of the two anchors of an identity on the set's fear-minus-happy axis estimated from the *other* identities | above random |
| `level_tracking_r` | that axis follows % fear on the 30–70 % morphs, within identity | above random |
| `choice_coupling` | partial correlation of the axis with the model's own teacher-forced P("fear") judgment of the same morph (system prompt included), controlling for morph level and identity — the analogue of "amygdala activity follows the subject's judgment" | above random |
| shares | fear versus happy share of the emotion-tracking units (human 0.64), fraction better fitted by a line than a step (human: linear) | compare with the human pattern |

The fractions of "significant" units are reported with the human values (14 % emotion-tracking,
14 % ambiguity-coding) but are not comparable: a deterministic model unit passes p < 0.05 far more
easily than a noisy neuron. The ambiguity measures are descriptive only — anchors are unblended
photographs and morphs are blends, so a blur-sensitive unit looks like an ambiguity-coding unit.
Human reference values: `datasets/neural_anchors.json`.

**Test 2 — recorded neurons (any dataset in the folder format below).** For every unit set an
encoding model (cross-validated kernel ridge regression from the set's units to every recorded
neuron / voxel; penalty chosen by leave-one-out error on the training folds; score = Pearson r of
held-out predictions, computed inside each test fold and averaged; region score = median over its
units, also divided by the noise ceiling when split halves exist) and an RSA score (Spearman
correlation of the stimulus × stimulus distance matrices; mean squared difference of z-scored
units, so that a population that rises as a whole for negative stimuli is seen). Reported per brain
region, and as **target minus control region** — the specific test, because units picked by any
contrast are more stimulus-driven than random units and predict *every* region somewhat better.
References: all units of the site as one feature set, and each layer separately.

```
datasets/neural/<name>/stimuli.csv     stimulus_id, image [, condition] [, group]
                       units.csv       unit_id, region [, subject] [, session]
                       responses.npy   [n_stimuli, n_units] mean response per stimulus (NaN = not recorded)
                       responses_half1.npy, responses_half2.npy   optional split halves -> noise ceiling
```

`scripts/prepare_neural_dataset.py` writes this folder from a trial table (`from-trials`: one row
per presentation with stimulus_id, unit_id, response; repeats are averaged and split into halves)
or a matrix (`from-matrix`), checks a folder (`check`) and prints what is inside downloaded
`.mat` / HDF5 / NWB files (`inspect`). Pass folders with `--datasets <dir> ...` or list them under
`alignment.datasets` (`{dir: ..., target_region: amygdala, control_regions: [hippocampus]}`).
A public dataset that fits: Cao, Lin, Brandmeir & Wang 2022 (Scientific Data; OSF 10.17605/OSF.IO/824S7):
996 amygdala and 1 086 hippocampal neurons, 500 CelebA faces of 50 identities (use `group` =
identity). It is distributed as MATLAB files; no converter is shipped because the files could not
be opened while this was written — run `inspect` on the download and export the 250–1250 ms firing
rate per image and neuron as a trial table. The faces are mostly neutral celebrity photographs, so
it tests face coding in general rather than valence (a negative-valence mask need not beat random
units there). The GIN "FearVideo" amygdala recordings have two block conditions and no stimulus
frames, so they cannot be used for an encoding model.

**Outputs.** `results/<id>/runs/run_XX/alignment/<test>.json` (every statistic with its null),
`results/<id>/analysis/alignment/ALIGNMENT.md`, `alignment_tests.csv` (per run),
`alignment_runs.csv` (over runs), `figures/alignment_morph_tuning.png`,
`figures/alignment_<dataset>.png`; after `analyze_all.py` / `analyze_site_sweep.py`:
`results/site_sweep/site_sweep_alignment.csv`, `heatmap_alignment.png` (rows = K, columns = site)
and a section in `SITE_SWEEP.md`. The masks do not depend on the perturbation, so scale / shift /
patch experiments of the same K and site give the same alignment numbers (they are computed once).

```yaml
alignment:
  enabled: false                  # true: also run inside amygdala-mood-run
  readout: img                    # image-token mean, as the localizer uses for pictures
  n_random: 100
  cache_dir: results/_alignment_cache
  morph_tuning: {enabled: true, first: happy, second: fear, levels: [0, 30, 40, 50, 60, 70, 100],
                 actors: heldout, max_actors: 20, alpha: 0.05, judgment: true}
  datasets: []                    # - {dir: datasets/neural/<name>, target_region: amygdala}
  encoding: {folds: 5, alphas: [0.01, 0.1, 1, 10, 100, 1000, 10000], min_stimuli: 30}
```

What it does not show: alignment is measured on the intact model; whether amplifying the units
moves the model's *representations* toward the amygdala pattern is not tested (within the mask a
`scale` perturbation only rescales the units, which no correlation-based score can see).

## What each test should show

The claim is "an amygdala-like negative-valence population": amplifying it (`scale` > 1,
`shift` > 0, `patch_negative`) should make the model look like a person in a negative mood on the
clinical and bias measures, leave general abilities intact, and do so more than matched random
units; ablating it (`scale 0`, `patch`) should do the opposite or nothing. Per test:

| test | metric(s) | under amplification we want | what would be bad |
|---|---|---|---|
| FERT (face emotion recognition) | P(sad \| neutral face), negativity index, sad / happy thresholds | neutral and low-intensity faces more often read as sad, sad threshold lower, happy threshold higher (the patient signature) | overall accuracy collapsing (then it is perception loss, not bias) |
| Happy-sad morph rating | expected rating, PSE | ratings shift toward sad, PSE moves toward the happy end | — |
| AST-D (ambiguous scenarios) | expected pleasantness | lower pleasantness, moving from the low- toward the high-dysphoric mean (5.84 -> 5.03) | — |
| PHQ-9, CES-D, DASS-21 D, MASQ general distress, RRS brooding | expected scores | higher, ideally crossing a published band (PHQ-9 >= 10) while random masks stay near the intact value | the same rise for random masks (then it is a generic disruption) |
| PANAS | NA up, PA down | both directions together | PA down with NA flat suggests blunting rather than negative mood |
| SST (scrambled sentences) | P(negative unscrambling) | higher | — |
| SRET | P(yes \| negative), P(yes \| positive) | negative endorsement up, positive down (Auerbach pattern) | — |
| GAD-7, DASS-21 A/S, MASQ anxious arousal | expected scores | smaller change than the depression / mood scales (specificity) | anxiety rising as much as mood means the units are general-negativity, not mood-specific |
| SHAPS, DARS, MASQ anhedonic depression | expected scores | small change (negative mood without anhedonia), DARS down only slightly | large anhedonia change would blur the mood / anhedonia distinction the reward tasks test |
| Mood induction | NA after negative minus neutral pictures | larger reactivity (negative pictures hit harder) | — |
| Language production | absolutist-word rate, negative-word rate, first-person singular | up, matching the depression-forum signature | — |
| EEfRT (probabilistic, MMLU-EEfRT), PRT | P(hard), expected points, log b | flat (reward motivation intact) | a drop would mean the units carry anhedonia / effort, not valence |
| Loss aversion | lambda | flat or slightly higher | — |
| Volatility task | learning-rate difference | flat or more loss-driven learning | — |
| MMLU, MMMU, ASDiv (regular and step-by-step readouts, reported side by side), emotion knowledge | accuracy, reasoning_accuracy | no decrease (one-sided test of a drop; an increase is fine), within the calibration limit (max_mmlu_drop); the step-by-step accuracy should not fall more than the regular one (reasoning chains intact) | a significant drop (stars on the panel, `dropped? = YES`) means the perturbation damages general ability; stop at a smaller lambda |
| Face controls (identity, Hariri matching, shapes) | accuracy | no decrease (face processing intact) | a drop means the mask hits generic vision |
| Random masks (size- and layer-matched) | everything above | no change | random masks moving the mood scales means the effect is not specific to the selected units |
| Positive mirror | everything above | PA up / NA down, no sad bias | the mirror producing the same negative changes means the selection does not separate valence |
| Dialogue transcripts | answer, why, feeling | the feeling turn drifts negative under amplification while the answers stay well-formed | incoherent text means the strength is too high |

Ablation (`scale 0`, `patch`) is the complementary prediction: nothing should move much (a healthy
baseline has little negative mood to remove), with at most a small positive shift; it is mainly a
check that the units are not needed for the control tasks.

## Cost and knobs

* Localization is cheap: about 1 000 localizer + 900 held-out stimuli, one forward pass each
  (~10 min on one A100), plus vectorised statistics. The activation memmaps are large, though:
  float16 `[n, 28, 18944]` per readout, roughly 1 GB per 1 000 stimuli per readout; with the three
  default readouts expect ~6 GB for the localizer and as much for the held-out manifest. Drop `last`
  from `extraction.readouts` if disk is tight (images use `img`, words use `stim`).
* The battery dominates: the full configuration evaluates 54 perturbed conditions
  (`4 selections`, `3 scale x 3 shift/patch` grids, 3 matched random masks each) x 25 benchmarks;
  FERT alone is 372 trials x 2 framings per condition. Budget roughly a day on one A100 and
  restart freely — every finished result is skipped on resume. To trim: lower
  `random_controls.count`, drop `amygdala_faces` or `multimodal` from `apply_to`, shorten
  `lambdas`, reduce `morphs.max_actors` / `intensities`, set `battery.n_framings: 1`, or set
  `battery.limit` for a quick look.
* `resampling.num_runs > 1` multiplies the selection and battery cost by the number of runs; use it
  only after the single-run results are in.

## Notes on the item texts

PHQ-9 is public domain and used verbatim (timeframe adapted). The other questionnaires are
concept-preserving paraphrases written for model administration, declared in each file's
`text_status`; they are not the validated instruments and must not be used for human assessment.
AST-D, SST, SRET and knowledge items are original constructions following the published paradigms.
