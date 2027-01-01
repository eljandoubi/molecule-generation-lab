# molecule-generation-lab

At a budget that a laptop CPU can run, how do the molecular string representation (SMILES or SELFIES) and the model family (autoregressive Transformer or absorbing-state masked diffusion) change the quality of generated molecules? Do two published statements and one hypothesis hold at this scale?

This is toy scale: 50,000 training molecules, Transformers of about half a million parameters, and minutes of CPU per model. The published results are at a very different scale, so only statements that do not depend on scale are compared.

## Results

[table-headline]: # (begin)

- The share of the 10,000 samples that are valid, distinct and new molecules, mean of 3 seeds, is SMILES autoregressive 55.3 %, SMILES diffusion 0.4 %, SELFIES autoregressive 99.9 %, SELFIES diffusion 94.2 %.
- The diffusion bound minus the exact autoregressive NLL, per token, with a 95% interval over test molecules, is SMILES +0.709 [+0.702, +0.717], SELFIES +0.920 [+0.912, +0.928] nats.
- 10,000 of 10,000 random SELFIES strings of 5 to 40 tokens decode to a molecule that RDKit parses, against 22 of 10,000 random SMILES token strings.

[table-headline-end]: # (end)

Every table on this page is printed by `scripts/report.py` from the files in `results/`, and a test compares them with this text. Numbers in round brackets are standard deviations over the three seeds; numbers in square brackets are 95% intervals. A sample is valid when it decodes (SELFIES) and RDKit parses it into a molecule with at least one atom; novel means not in the 50,000 training molecules.

### The three statements

[table-verdicts]: # (begin)

- S1, in the form tested: does not hold. 10,000 of 10,000 random SELFIES strings and 59,965 of 60,000 samples of the trained SELFIES models decode to a molecule that RDKit parses. The failed samples: 0 decoder errors, 35 empty strings, 0 RDKit failures.
- S2, experimental form: the 95% interval of the per-token gap (diffusion bound minus exact autoregressive NLL) is above zero for both representations.
- S3, the hypothesis of this repository (validity lower and novelty higher at tau 1.15 than at tau 0.7): holds in all three seeds for 0 of 4 configurations.

[table-verdicts-end]: # (end)

The unit forms of S2 and S3 are tests with the hand calculation written next to each assertion. For S2: `test_bound_at_the_optimal_denoiser_is_the_entropy_of_the_law` (length 1 over three symbols with law 0.5, 0.3 and 0.2, whose entropy is 1.029653 nats, and the estimator within four standard errors of it), `test_two_token_bound_is_above_the_exact_likelihood_and_the_estimator_finds_it` (length 2, bound 2.557998 nats against an exact 2.525729) and `test_sampler_reproduces_the_likelihood_of_the_two_token_model`. For S3: the metric tests in `tests/test_metrics.py`, on sets small enough to count by hand. They pass.

### E1: four configurations

10,000 samples per run at temperature 1; the diffusion models use 32 network calls.

[table-e1]: # (begin)

| Configuration | Valid % | Unique % | Novel % | Valid, distinct, new % | IntDiv | W1 logP | W1 QED | New scaffolds % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMILES autoregressive | 55.32 (0.18) | 99.98 (0.03) of 5,532 | 99.99 (0.01) | 55.30 (0.19) | 0.869 (0.002) | 0.131 (0.022) | 0.006 (0.003) | 84.5 (0.6) |
| SMILES diffusion | 0.66 (0.21) | 67.86 (22.87) of 66 | 100.00 (0.00) | 0.42 (0.11) | 0.912 (0.010) | 1.548 (0.253) | 0.262 (0.048) | 87.6 (7.9) |
| SELFIES autoregressive | 99.99 (0.01) | 99.87 (0.04) of 9,999 | 100.00 (0.00) | 99.86 (0.04) | 0.896 (0.001) | 0.437 (0.147) | 0.150 (0.011) | 95.7 (0.0) |
| SELFIES diffusion | 99.89 (0.10) | 94.34 (0.32) of 9,989 | 100.00 (0.00) | 94.24 (0.41) | 0.923 (0.002) | 0.884 (0.143) | 0.340 (0.007) | 98.6 (0.1) |

Unique % is the share of distinct molecules among the valid samples, and 'of N' their mean number over the three seeds. The unique@10,000 metric of MOSES asks for 10,000 valid samples, which 1 of the 12 runs reaches, so the cells rest on different numbers of molecules.

[table-e1-end]: # (end)

![Share of valid, unique, novel and valid-distinct-new samples](results/figures/e1_samples.png)

Paired differences between two configurations of the same seed, in percentage points for the first three columns, with a 95% bootstrap interval over the three seeds. With three seeds that interval is the range of the three differences, so each cell is their mean and their smallest and largest value:

[table-paired]: # (begin)

| Comparison | Valid, points | Novel, points | Valid, distinct, new, points | IntDiv | W1 logP |
| --- | --- | --- | --- | --- | --- |
| SELFIES minus SMILES, autoregressive | +44.68 [+44.47, +44.83] | +0.01 [+0.00, +0.02] | +44.56 [+44.38, +44.67] | +0.027 [+0.026, +0.028] | +0.306 [+0.125, +0.438] |
| SELFIES minus SMILES, diffusion | +99.23 [+99.02, +99.55] | +0.00 [+0.00, +0.00] | +93.82 [+93.50, +94.28] | +0.010 [+0.002, +0.019] | -0.664 [-0.801, -0.496] |
| Diffusion minus autoregressive, SMILES | -54.66 [-54.76, -54.47] | +0.01 [+0.00, +0.02] | -54.88 [-55.18, -54.69] | +0.044 [+0.037, +0.052] | +1.417 [+1.152, +1.607] |
| Diffusion minus autoregressive, SELFIES | -0.10 [-0.21, -0.03] | +0.00 [+0.00, +0.00] | -5.62 [-6.06, -5.17] | +0.027 [+0.026, +0.028] | +0.447 [+0.299, +0.567] |

[table-paired-end]: # (end)

SELFIES raises the share of valid, distinct, new samples in both families: by 44.56 points for the autoregressive model and by 93.82 points for the diffusion model. Diffusion lowers it in both representations: by 54.88 points for SMILES and by 5.62 points for SELFIES. SMILES diffusion produces almost no valid molecule (0.66 % of its samples, 197 valid samples in 30,000 over the three seeds). With SELFIES, diffusion is valid 99.89 % of the time, and its loss against the autoregressive model is in uniqueness (94.34 % against 99.87 %); validity is almost the same (99.89 % against 99.99 %).

Valid, distinct and new counts validity and novelty. It does not say that the samples look like the test set. The W1 columns show that the valid samples differ from the test set in their properties, and more so for SELFIES: W1 of QED is 0.006 for SMILES autoregressive, 0.150 for SELFIES autoregressive and 0.340 for SELFIES diffusion. W1 is computed on the valid samples only, so a model that loses almost half of its samples to the parser is scored on the molecules that survive, and the comparison across representations is not like for like. For SMILES diffusion the uniqueness, IntDiv, W1 and scaffold columns rest on 197 valid samples in total and are not reliable estimates.

### S2: the diffusion bound against the exact likelihood

Test set of 5,000 molecules. Per token means per predicted token, the tokens of the molecule plus its end token.

[table-nll]: # (begin)

| Representation | Autoregressive NLL per token | Diffusion bound per token | Gap per token [95% interval] | Gap per seed | Interval |
| --- | --- | --- | --- | --- | --- |
| SMILES | 0.797 (0.000) | 1.507 (0.022) | +0.709 [+0.702, +0.717] | +0.690, +0.732, +0.706 | above zero |
| SELFIES | 0.999 (0.002) | 1.919 (0.036) | +0.920 [+0.912, +0.928] | +0.938, +0.879, +0.942 | above zero |

[table-nll-end]: # (end)

[table-nll_molecule]: # (begin)

| Representation | Predicted tokens per molecule | Autoregressive NLL, nats per molecule | Diffusion bound, nats per molecule | Monte Carlo SE of the bound |
| --- | --- | --- | --- | --- |
| SMILES | 38.8 | 30.89 (0.02) | 58.38 (0.84) | 0.210 |
| SELFIES | 37.9 | 37.82 (0.08) | 72.64 (1.37) | 0.206 |

[table-nll_molecule-end]: # (end)

S2 holds in its experimental form. The bound is above the exact autoregressive likelihood in both representations, by 0.709 nats per token for SMILES and 0.920 for SELFIES, and the gap is positive in every seed. The Monte Carlo error of the bound (0.210 and 0.206 nats per molecule) is small next to these gaps. This compares two different models. It does not show that the bound is above the diffusion model's own likelihood, which cannot be computed here; the unit tests above check that on cases small enough to count.

The diffusion model predicts every position of the padded sequence while the autoregressive likelihood predicts the tokens and the end token only, so part of the bound pays for padding. Each position carries its own term of the sum, so the same draws split the bound exactly: `scripts/padding_split.py` recomputes it with the models, molecules, seeds and draws of the table above and writes the two parts. Their sum is compared with the bound stored for each test molecule, and the largest difference is in `results/padding/*.json`.

[table-padding]: # (begin)

| Representation | Padded positions per molecule | Padding share of the bound % | Bound per padded position | Bound per token, real positions only | Gap over the real positions [95% interval] |
| --- | --- | --- | --- | --- | --- |
| SMILES | 18.2 | 1.9 | 0.062 | 1.477 | +0.680 [+0.673, +0.687] |
| SELFIES | 19.1 | 1.6 | 0.061 | 1.888 | +0.889 [+0.881, +0.897] |

[table-padding-end]: # (end)

Padding is cheap for the model: 0.062 nats per padded position for SMILES and 0.061 for SELFIES, against 1.477 and 1.888 per real position, which is 1.9 % and 1.6 % of the bound. Over the real positions alone the gap is +0.680 for SMILES and +0.889 for SELFIES.

The gaps are larger than in the source, with or without the padding. Sahoo et al. give the bound and the autoregressive baseline as perplexities: 27.04 against 22.32 on LM1B (their Table 1) and 23.21 against 17.54 on OpenWebText (their Table 2). The log of each ratio is a gap of 0.192 and 0.280 nats per token (derived here, the paper does not print them). Their OpenWebText sequences are concatenated and wrapped to 1,024 tokens without padding, while their LM1B sequences are padded and truncated to 128 tokens (their Supplement D.4), so only the OpenWebText pair is free of padding. The gaps over the real positions measured here are between 2.4 and 4.6 times the two source gaps, so padding accounts for little of the difference. This experiment cannot say what does: a gap holds the looseness of the bound and the weaker fit of a diffusion model after 1,200 steps. Read a gap only inside a representation, because SMILES and SELFIES models give probability to different strings.

### S1: random strings and the samples of the trained models

[table-robustness]: # (begin)

| Set | Strings | Valid | Decoder error | Empty | RDKit failure | Valid % |
| --- | --- | --- | --- | --- | --- | --- |
| Random SMILES strings | 10,000 | 22 | 0 | 0 | 9,978 | 0.22 |
| Random SELFIES strings | 10,000 | 10,000 | 0 | 0 | 0 | 100.00 |
| SMILES samples, autoregressive | 30,000 | 16,595 | 0 | 0 | 13,405 | 55.32 |
| SMILES samples, diffusion | 30,000 | 197 | 0 | 14 | 29,789 | 0.66 |
| SELFIES samples, autoregressive | 30,000 | 29,998 | 0 | 2 | 0 | 99.99 |
| SELFIES samples, diffusion | 30,000 | 29,967 | 0 | 33 | 0 | 99.89 |

Measured with python 3.12.13, selfies 2.2.0, rdkit 2026.9.3.

[table-robustness-end]: # (end)

S1 does not hold in the form fixed in advance, and all 35 failures are empty strings. Every SELFIES row has 0 decoder errors and 0 RDKit failures: the decoder handled every string it was given, and RDKit parsed every molecule it returned. All 10,000 random SELFIES strings gave a molecule, against 22 of 10,000 random SMILES token strings. Of the 60,000 samples of the trained SELFIES models, 35 decoded to nothing (2 autoregressive, 33 diffusion). The rule written before the runs asks for a molecule with at least one atom from every sample, so these count as failures. An empty result comes from a sample with no token before its first end or padding token, or from tokens that carry no atom; the result files do not separate the two. The decoder ran with the default valence constraints of the installed library, which `results/selfies_robustness.json` lists next to the library versions.

### S3: temperature sweep

[table-temperature]: # (begin)

| Configuration | tau 0.7 | tau 0.85 | tau 1 | tau 1.15 | Hypothesis holds in |
| --- | --- | --- | --- | --- | --- |
| SMILES autoregressive | 82.05 / 99.92 / 100.00 / 0.28 | 71.20 / 99.98 / 99.98 / 0.15 | 55.05 / 100.00 / 100.00 / 0.12 | 38.65 / 100.00 / 100.00 / 0.29 | 0 of 3 seeds |
| SMILES diffusion | 1.10 / 100.00 / 100.00 / 0.77 | 0.73 / 95.66 / 100.00 / 0.57 | 0.57 / 84.62 / 100.00 / 1.31 | 0.80 / 66.98 / 100.00 / 1.94 | 0 of 3 seeds |
| SELFIES autoregressive | 100.00 / 99.97 / 100.00 / 0.31 | 100.00 / 99.98 / 99.98 / 0.15 | 99.98 / 99.97 / 100.00 / 0.44 | 99.98 / 99.80 / 100.00 / 0.83 | 0 of 3 seeds |
| SELFIES diffusion | 100.00 / 98.40 / 100.00 / 0.82 | 100.00 / 97.75 / 100.00 / 0.44 | 99.92 / 96.98 / 100.00 / 0.91 | 99.85 / 95.86 / 100.00 / 1.45 | 0 of 3 seeds |

Each cell is valid % / unique % / novel % / W1 distance of logP to the test set over the valid samples, the mean of 3 seeds. The last three numbers rest on the valid samples of a run, 8 to 2,000 of the 2,000 drawn.

[table-temperature-end]: # (end)

![Valid and novel samples against the temperature](results/figures/temperature.png)

The hypothesis does not hold for any configuration. Validity does fall with temperature where there is validity to lose: SMILES autoregressive goes from 82.05 % at tau 0.7 to 38.65 % at tau 1.15. Novelty stays between 99.98 % and 100.00 % in every cell, which is what one expects from models trained for about 1.5 passes over the data, so the strict inequality on novelty cannot hold. The price of the low temperature shows in the properties: SMILES autoregressive at tau 0.7 is the most valid, and its W1 of logP is 0.28 against 0.12 at tau 1. SMILES diffusion stays between 0.57 % and 1.10 % valid at every temperature, and both SELFIES models are valid at every temperature, so the temperature decides little for them. A trade-off between validity and novelty needs a generator that copies training molecules at low temperature, and these models do not.

### E2: network calls of the diffusion sampler

[table-steps]: # (begin)

| Sampler | Network calls | Valid % | Novel % | Valid, distinct, new % | W1 logP | W1 QED | Seconds per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| autoregressive | 56.8 | 99.98 (0.03) | 100.00 (0.00) | 99.95 (0.05) | 0.442 (0.170) | 0.151 (0.012) | 0.6 (0.2) |
| diffusion | 8 | 99.93 (0.08) | 100.00 (0.00) | 97.02 (0.85) | 0.885 (0.134) | 0.346 (0.012) | 1.8 (0.3) |
| diffusion | 16 | 99.92 (0.06) | 100.00 (0.00) | 96.85 (0.79) | 0.891 (0.100) | 0.341 (0.002) | 3.4 (0.2) |
| diffusion | 32 | 99.92 (0.03) | 100.00 (0.00) | 96.90 (0.48) | 0.909 (0.140) | 0.341 (0.008) | 6.8 (0.3) |
| diffusion | 64 | 99.90 (0.17) | 100.00 (0.00) | 96.97 (0.51) | 0.900 (0.130) | 0.339 (0.009) | 14.7 (1.2) |
| diffusion | 128 | 99.93 (0.08) | 100.00 (0.00) | 97.08 (0.55) | 0.891 (0.095) | 0.342 (0.009) | 27.6 (1.1) |

Representation: SELFIES, 2,000 samples per seed. The diffusion counts are exact; the autoregressive sampler stops a chunk of 250 when every sequence in it has ended, so its count is the mean over the chunks of the three seeds. The autoregressive samples and the 32-step diffusion samples were drawn a second time here and matched the first 2,000 samples of E1 in 6 of 6 runs. One-minute load average at the end of these runs: 4.9 to 6.2.

[table-steps-end]: # (end)

![Sample quality against the number of network calls](results/figures/steps.png)

More network calls buy nothing measurable at this scale. From 8 to 128 calls the share of valid, distinct, new samples stays between 96.85 % and 97.08 %, and W1 of logP between 0.885 and 0.909. Both move less than the spread over seeds (0.095 to 0.140 for W1 of logP). The time per 1,000 samples grows from 1.8 s to 27.6 s. The autoregressive model is at least as good on every column and faster than the 8-call sampler: 99.95 % valid, distinct, new, W1 of logP 0.442, 0.6 s per 1,000 samples. Its calls are single-token calls on a cache, so a call there costs less than a full-sequence call of the diffusion sampler. It stops a chunk of 250 when every sequence in it has ended, which almost never happens early: the measured mean is 56.8 calls of the 57 positions. The quality of the diffusion samples is set by the trained denoiser, not by the number of calls. E2 ran for SELFIES diffusion only, the configuration the E1 rule selects, so nothing here says whether more calls help SMILES diffusion.

### Exploratory budget check

Seed 0 only: the four configurations trained for four times as many steps at the same peak rates, then sampled 2,000 times at temperature 1 (32 network calls for diffusion) and scored on the test set. The 1,200-step rows are the first 2,000 samples of E1 and the test likelihood of the same seed-0 models. One seed gives a direction, not an interval.

[table-budget]: # (begin)

| Configuration | Steps | Valid % | Valid, distinct, new % | W1 logP | W1 QED | NLL or bound per token | Gap per token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMILES autoregressive | 1,200 | 54.65 | 54.65 | 0.138 | 0.004 | 0.797 | - |
| SMILES autoregressive | 4,800 | 85.70 | 85.70 | 0.073 | 0.007 | 0.684 | - |
| SMILES diffusion | 1,200 | 0.65 | 0.50 | 1.665 | 0.283 | 1.487 | +0.690 |
| SMILES diffusion | 4,800 | 2.20 | 2.20 | 0.661 | 0.061 | 1.157 | +0.473 |
| SELFIES autoregressive | 1,200 | 99.95 | 99.90 | 0.596 | 0.157 | 0.997 | - |
| SELFIES autoregressive | 4,800 | 100.00 | 100.00 | 0.245 | 0.074 | 0.802 | - |
| SELFIES diffusion | 1,200 | 99.90 | 96.35 | 1.052 | 0.338 | 1.936 | +0.938 |
| SELFIES diffusion | 4,800 | 100.00 | 99.70 | 0.628 | 0.258 | 1.373 | +0.572 |

[table-budget-end]: # (end)

Four times the steps lowers the NLL or bound of every configuration and leaves the order of E1 unchanged. SMILES autoregressive goes from 54.65 % to 85.70 % valid and from 0.797 to 0.684 nats per token. SMILES diffusion goes from 0.65 % to 2.20 % valid, which is still almost no valid molecule. The SELFIES models stay valid and move closer to the test set in properties: W1 of QED falls from 0.157 to 0.074 for the autoregressive model and from 0.338 to 0.258 for diffusion. The gap of the diffusion bound to the autoregressive likelihood shrinks with the steps, from +0.690 to +0.473 nats per token for SMILES and from +0.938 to +0.572 for SELFIES. So part of the gaps of S2 is the fit of the diffusion model at 1,200 steps, and they stay above the 0.192 and 0.280 of the source. This is one seed and one extra budget; it does not say where the curves flatten.

### Cost, data, pilot and property check

[table-compute]: # (begin)

| Configuration | Parameters | Peak rate | Training s, 1,200 steps | Sampling s, 10,000 | Validation NLL at step 600 / 1,200 |
| --- | --- | --- | --- | --- | --- |
| SMILES autoregressive | 458,208 | 0.003 | 130 (22) | 10 (1) | 36.6 / 31.0 |
| SMILES diffusion | 458,208 | 0.003 | 118 (35) | 99 (1) | 69.2 / 58.7 |
| SELFIES autoregressive | 461,664 | 0.003 | 99 (9) | 12 (2) | 43.0 / 37.7 |
| SELFIES diffusion | 461,664 | 0.003 | 111 (10) | 110 (5) | 84.3 / 72.3 |

One-minute load average at the end of the training runs: 11 to 77 on a shared 10-core machine, so the timings are rough. Resident memory is read as the peak of a whole process, not of one run: the process that trained the twelve runs peaked at 495 MB and the process that sampled and scored them at 1,013 MB.

[table-compute-end]: # (end)

[table-data]: # (begin)

| Item | Value |
| --- | --- |
| Rows of the file processed | 61,542 |
| Molecules kept | 60,000 |
| Train / validation / test | 50,000 / 5,000 / 5,000 |
| Failed the SELFIES round trip | 0 |
| Dropped for over 56 tokens: SMILES / SELFIES / either | 2.27 % / 1.76 % / 2.50 % |
| Skipped for a token absent from the training set | 5 |
| Vocabulary with 4 special tokens: SMILES / SELFIES | 54 / 90 |
| Training tokens per molecule, mean (95th percentile): SMILES / SELFIES | 37.8 (51) / 36.9 (50) |

[table-data-end]: # (end)

[table-pilot]: # (begin)

| Family | Peak rate | Validation NLL per molecule | Monte Carlo SE | Chosen |
| --- | --- | --- | --- | --- |
| autoregressive | 0.001 | 48.4 | 0.0 | no |
| autoregressive | 0.003 | 42.0 | 0.0 | yes |
| diffusion | 0.001 | 91.3 | 0.5 | no |
| diffusion | 0.003 | 84.1 | 0.5 | yes |

[table-pilot-end]: # (end)

[table-property]: # (begin)

| Column | Mean absolute difference | Largest difference | Share of rows within 0.01 (%) | Correlation |
| --- | --- | --- | --- | --- |
| logP | 0.0000 | 0.0000 | 100.0 | 1.00000 |
| qed | 0.0122 | 0.0404 | 50.3 | 0.99459 |

[table-property-end]: # (end)

## Protocol and method notes

This section was written and committed before any reported model was trained. The numbers in it are decisions, not results. Every later change is listed under "Changes to the protocol" at the end of the section.

### Claims and the form tested

| Id | Source | Form tested here |
| --- | --- | --- |
| S1 | Krenn, Haese, Nigam, Friederich, Aspuru-Guzik (2020), Self-referencing embedded strings (SELFIES): a 100% robust molecular string representation, Machine Learning: Science and Technology 1, 045024 | A string of 5 to 40 tokens drawn uniformly from the SELFIES alphabet of the training molecules decodes (selfies library) to a string that RDKit parses into a molecule with at least one atom. 10,000 random strings. The same count for random SMILES token strings, and the validity of the samples of the trained models. |
| S2 | Sahoo, Arriola, Schiff, Gokaslan, Marroquin, Chiu, Rush, Kuleshov (2024), Simple and effective masked diffusion language models, NeurIPS 2024, with Austin, Johnson, Ho, Tarlow, van den Berg (2021), Structured denoising diffusion models in discrete state-spaces | The negative log-likelihood of an absorbing-state diffusion model is at most the continuous-time bound of Sahoo et al., Eq. (12) for one token and Eq. (13) for a sequence: the expectation over t in (0,1) and over masked latents of the weight alpha'(t) / (1 - alpha(t)) times the sum over the masked positions of log of the probability the denoiser gives to the true token. The paper writes that sum over all positions; its carry-over unmasking copies a token that is not masked, so those terms are log 1 = 0 and the two sums are equal. The denoiser here returns network logits at every position, so the code sums over the masked positions. Linear schedule alpha(t) = 1 - t, so the weight is -1/t. |
| S3 | Polykovskiy, Zhebrak, Sanchez-Lengeling, Golovanov, Tatanov, Belyaev, Kurbanov, Artamonov, Aladinskiy, Veselov, Kadurin, Johansson, Chen, Nikolenko, Aspuru-Guzik, Zhavoronkov (2020), Molecular Sets (MOSES): a benchmarking platform for molecular generation models, Frontiers in Pharmacology 11:565644 | The definitions of validity, unique@K, novelty and internal diversity of that paper, and the hypothesis that a sampler that raises validity lowers novelty, tested as a temperature sweep. The paper reports low novelty for autoencoder models and reads it as overfitting; the parts read here do not state the validity and novelty trade-off in those words, so the sweep is a hypothesis of this repository and not a replication. |

What was read: the SELFIES paper in its arXiv HTML version (abstract, introduction, supplement on the grammar); Sahoo et al. in its arXiv HTML version, v2 (Sections 2 to 5, Eq. (5) to (13), Supplements A to E); the MOSES paper on the publisher page (metrics, results, discussion) and the metric code of its repository; only the abstract of Austin et al. The references listed for the data and the method (Gomez-Bombarelli et al. 2018, Irwin and Shoichet 2005, Bemis and Murcko 1996, Rogers and Hahn 2010, Vaswani et al. 2017) are cited and were not read for this repository.

### Data

ZINC250k as distributed by the chemical_vae repository of the Aspuru-Guzik group (licence Apache-2.0, file `models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv`, 22,606,589 bytes, sha256 `35e3f1a52b1badc0697e373d73a18ad773f415936ff992f4c6baa2e067b3e6ae`, 249,455 molecules, columns smiles, logP, qed, SAS). The molecules come from ZINC (Irwin and Shoichet 2005) and the subset was used by Gomez-Bombarelli et al. (2018). `scripts/fetch_data.py` downloads the file and checks the hash.

Fixed subset, seed 0. The rows are put in the order of `numpy.random.default_rng(0).permutation` and processed one by one:

1. RDKit canonical isomeric SMILES (the file's own strings are not all canonical in the installed RDKit).
2. SELFIES from that canonical SMILES; the molecule is kept only if decoding the SELFIES gives back the same canonical SMILES. One molecule set serves all four configurations.
3. Duplicated canonical SMILES are skipped.
4. Token cap 56 (tokens before the end token). It is the smallest multiple of 8 that drops at most 3 percent of the molecules in the union of the two representations, read from the length distribution of an exploratory draw of 20,000 rows. A molecule is dropped when its SMILES or its SELFIES is longer than the cap. The share dropped in each representation and in the union is reported in `results/data_subset.json`.
5. The first 50,000 kept molecules are the training set. The token vocabularies are built from them. The next 5,000 kept molecules whose tokens are all in the vocabularies are the validation set, the next 5,000 the test set.

Tokens. SMILES: the usual regular expression (bracket atoms, Br and Cl, ring-closure digits, bonds and branches are single tokens). SELFIES: `selfies.split_selfies`. Each sequence is the tokens, one end token, then padding up to 57 positions. The end token and the padding token are part of the vocabulary, next to a start token (autoregressive model) and a mask token (diffusion model).

### Models, same body, two objectives

Pre-norm Transformer body: 4 layers, 96 dimensions, 4 heads, feed-forward width 384, learned position embeddings, tied input and output embeddings, no dropout. About 0.46 million parameters. `scripts/model_sizes.py` prints the four counts and a test requires them within 5 percent of each other.

- Autoregressive: causal attention, start token in front, loss on the tokens and the end token (padding after the end token is not predicted). A test shows that the logits of a position do not depend on later tokens.
- Masked diffusion: the same body without the causal mask and without a time input (Sahoo et al. report that time conditioning changes the perplexity very little, their Table 12). Absorbing-state forward process with the linear schedule alpha(t) = 1 - t, so a token is masked with probability t. Reverse process as in Sahoo et al., Eq. (9) and Sec. 3.2.3: the mask logit is removed (zero masking probabilities) and unmasked tokens are copied (carry-over unmasking). Padding is a token that is masked and predicted like any other, so the bound covers the whole padded sequence.

### Training

AdamW with betas (0.9, 0.98) and weight decay 0.01. The peak learning rate is chosen on validation loss among the values listed under "Pilot". There are 60 warm-up steps, then cosine decay to 10 percent of the peak. Gradient clipping at 1.0, batch 64, 1,200 steps (about 1.5 passes over the training set), 4 CPU threads. The data order depends on the seed only (a fresh permutation per pass from `numpy.random.default_rng(seed)`). The four configurations of a seed see the same molecules in the same order, and all twelve runs take the same number of optimizer steps. Seeds 0, 1 and 2.

The diffusion loss is the estimator of Eq. (13) with the weight -1/t. With t uniform on (0,1) this estimator has infinite variance under the linear schedule (the integrand is 1/t times a masked count of order t, so the second moment behaves like the integral of 1/t). It is therefore computed with an importance density for t, a half and half mixture of the uniform density and the Beta(1/2, 1) density, and the estimate is divided by that density. It stays unbiased, and a test checks this on a case with a known answer.

Pilot. Short runs of 300 steps with seed 100 on the SMILES molecules choose the peak learning rate of each family among 1e-3 and 3e-3 by validation loss. The test molecules are not used. Results go to `results/pilot_lr.json`.

### Sampling and metrics

- Autoregressive sampling is ancestral with a key-value cache, temperature tau. Diffusion sampling is ancestral over T steps of the reverse process: at step i of T (counted from 0) each masked token is unmasked with probability 1/(T - i), which is Eq. (9) with alpha(t) = 1 - t, and is then drawn from the denoiser at temperature tau. Each step is one network call. The default is T = 32.
- E1: 10,000 samples per run at tau = 1. Validity: the string decodes (SELFIES) and RDKit parses it to a molecule with at least one atom. Uniqueness: distinct canonical SMILES over the valid samples divided by the number of valid samples (unique@10,000 of MOSES, which is computed on all valid samples when fewer than K are valid). Novelty: among the distinct valid samples, the share that is not in the training set (the MOSES code computes it on the set). Internal diversity: IntDiv_1 of Eq. (4) of MOSES on 2,000 distinct valid samples drawn with a fixed seed, with Morgan fingerprints of radius 2 and 1024 bits. Wasserstein-1 distance between all valid samples and the test set for Crippen MolLogP and for QED, both from RDKit. Scaffold novelty: the share of the distinct Bemis-Murcko scaffolds (RDKit, non-isomeric SMILES, molecules with at least one ring) of the distinct valid samples that are absent from the training scaffolds. The file's own logP and qed columns are compared with RDKit on 1,000 molecules.
- NLL on the 5,000 test molecules. Autoregressive: exact, in nats per molecule and per token (the tokens plus the end token). Diffusion: the estimator above with 8 draws per molecule, with its Monte Carlo standard error, and a bootstrap over molecules.
- Temperature sweep, tau in 0.7, 0.85, 1.0 and 1.15, every configuration and every seed, 2,000 samples each; the tau = 1 row uses the first 2,000 samples of E1.
- E2: the diffusion configuration with the highest mean share of valid, distinct, new samples in E1; T in 8, 16, 32, 64 and 128 network calls, 2,000 samples per seed at tau = 1, compared with the autoregressive model of the same representation (one call per token, with a cache).
- E3: the robustness test of S1, with a fixed seed.

Statistics. Mean and standard deviation over the three seeds. Comparisons between two methods are paired: the difference is taken per test molecule (NLL) or per seed (sample metrics), with a 95 percent percentile interval from 2,000 bootstrap resamples with a fixed seed.

### What would count as a failure of each claim

- S1 fails if at least one of the 10,000 random SELFIES strings does not give a non-empty molecule that RDKit parses, or if at least one sample of a trained SELFIES model does not. The measured count is reported either way, with the versions of the libraries.
- S2 fails in its unit form if the bound at the optimal denoiser for a sequence of length 1 over 3 symbols differs from the entropy of the law, if the estimator is not unbiased on that case, or if for a sequence of length 2 the bound is below the exact negative log-likelihood of the model (tests, with the calculation written next to the assertion). In the experiment, the expected sign comes from the source, which reports the diffusion bound above the autoregressive perplexity at equal size and a similar token budget (its Tables 1 and 2). The statement fails at this scale for a representation if the 95 percent interval of the per-token difference (bound minus autoregressive NLL) is not above zero.
- S3 fails in its metric form if a metric disagrees with a hand calculation on a hand-made set. The trade-off hypothesis fails for a configuration unless, in all three seeds, validity at tau = 0.7 is above validity at tau = 1.15 and novelty at tau = 0.7 is below novelty at tau = 1.15.

### Changes to the protocol

Entries 1 to 5 were written while the twelve models were training. Before them, 500 to 1,000 samples were drawn from the seed-0 models of three configurations (SMILES autoregressive, SMILES diffusion, SELFIES diffusion) to time the samplers, and scored against the first 500 test molecules. They are the first samples of the same runs in E1, no entry answers to them, and the protocol text above the entries was not edited. An entry made after the E1 numbers were seen says so.

1. Per-token values of the diffusion bound were not defined above. The bound of a molecule is divided by the number of its tokens plus the end token, the same count as for the autoregressive NLL of that molecule. The gap per token is the sum over the test molecules of (bound minus exact NLL) divided by the sum of those counts. Its interval resamples molecules, after the three seeds of each family are averaged per molecule; the gap of each seed is listed next to it.
2. Sampling and likelihood evaluation run in chunks of 250 sequences, drawn in order from one seeded generator. A chunk of 1,000 took a diffusion process to 1.3 GB of memory. Because the chunks consume the generator in order, the first 2,000 samples of a 10,000-sample run are the same strings as a 2,000-sample run. The tau = 1 row of the temperature sweep and the 32-step row of E2 use this: they are checked against E1 instead of being drawn again. The pilot was run twice, with chunks of 1,000 and then 250, and chose 3e-3 for both families each time.
3. During training the validation NLL of the first 500 validation molecules is recorded every 200 steps. It is a log; no choice depends on it.
4. With three seeds, a percentile bootstrap of a mean of three paired differences gives the range of the three values (the chance that a resample repeats the smallest value three times is 1/27, above 2.5 percent). The paired table therefore prints the mean and that range, and the three values it comes from are the per-seed metrics of `results/e1/*.json`. The gap table, whose interval resamples test molecules instead, lists its per-seed gaps in a column.
5. Two details the text above leaves open. The standard deviation over seeds divides by n - 1. Weight decay applies to weight matrices and embeddings but not to biases or normalization parameters.
6. Added after the probes described above and the first E1 results had shown almost no valid sample from SMILES diffusion: the exploratory budget check of the results section, one seed and four times the steps. It was queued with the temperature and E2 runs, before their numbers existed. It is not part of the protocol above, it cannot change a verdict, and it is reported apart.
7. Added after every number above had been read: the split of the diffusion bound between the real and the padded positions, in the S2 section. It is a decomposition of the bound already reported, from the same models, molecules, seeds and draws, so it changes no verdict; it was added because the comparison with the source gaps is only fair on the positions the autoregressive model also predicts.

## Limits

- Scale. The models have about half a million parameters and train for 1,200 steps, about 1.5 passes over 50,000 molecules of one dataset. The results behind S2 in the source are for models and corpora many orders of magnitude larger, so nothing here says how the two families rank at that scale.
- Equal steps, not equal quality. All configurations get the same number of optimizer steps, so every comparison is specific to this budget. The budget check (one seed, four times the steps) raised the validity of SMILES autoregressive from 54.65 % to 85.70 % and shrank the gaps of S2, so a longer run changes the size of the differences; it left the order of E1 unchanged.
- Three seeds. A standard deviation over three values is rough, and the bootstrap interval of three paired differences is their range. The bootstrap over test molecules covers the variation of the test set only, not the variation of training.
- Tuning. The learning rate comes from a 300-step pilot on SMILES with two values per family, and the SELFIES runs use the SMILES choice, so the best rate at 1,200 steps may differ. The number of sampling steps, 32, is not tuned, and E2 covers SELFIES diffusion only.
- Likelihoods across representations. SMILES and SELFIES models assign probabilities to different strings, so their NLL values are not comparable with each other. Only the gap between the bound and the exact value inside one representation is read. The diffusion bound also covers the padding positions, which the autoregressive likelihood does not need to predict: 1.9 % of the bound for SMILES and 1.6 % for SELFIES, reported apart in the S2 section.
- Few and filtered samples. SMILES diffusion has 197 valid samples in 30,000, so its uniqueness, IntDiv, W1 and scaffold values are not reliable. W1 is computed on the valid samples only, so a representation with lower validity is scored on a filtered sample.
- Definitions. New means not in the 50,000 training molecules, so a molecule from the rest of the ZINC250k file counts as new. Properties are recomputed with the installed RDKit because the qed column of the file does not match it (see the table above). Scaffold novelty is the share of distinct generated scaffolds that no training molecule has; it is not the Scaf metric of MOSES, and it counts molecules with one ring where the MOSES code (`compute_scaffold`) asks for at least two. Internal diversity is computed on distinct valid molecules, so a molecule drawn many times does not lower it, while the MOSES code takes all valid samples.
- S1 and S3. The 35 empty SELFIES samples count as failures of S1, as the protocol says, and the files do not tell a sample with no token from tokens without an atom. The temperature hypothesis is a hypothesis of this repository; the parts of the MOSES paper read here do not state it.
- Sources. Austin et al. was read as far as its abstract, and the references cited for the data and the method were not read. The argument that the plain uniform estimator has infinite variance under the linear schedule is written in the protocol above and is this repository's own, not a statement of Sahoo et al.
- Timings are rough: the machine was shared, and the load averages are in the table.

## What is in the repository

| Path | Content |
| --- | --- |
| `src/molecule_generation/` | Tokenizers, the subset draw, RDKit helpers, the Transformer, the autoregressive and diffusion objectives and samplers, the training loop, the metrics, the statistics, the random-string test, and the code that writes the tables above |
| `scripts/` | One script per step of the protocol, in the order of "Reproduce" |
| `tests/` | Unit tests with the calculation written next to each assertion, and the test that the tables above are the rendering of `results/` |
| `results/` | Every number of this page as json or npy: `runs/` (training), `e1/` (samples and likelihood), `temperature/`, `steps/`, `nll/` (per-molecule likelihoods of the test set), `padding/` (the bound split by position), `budget/`, `figures/` |
| `.github/workflows/ci.yml` | ruff and pytest on Python 3.11 and 3.12; the tests need neither the network nor the data file |

## Reproduce

Python 3.11 or later; the CPU build of torch is enough. The data file and the checkpoints are not in the repository (`data/` and `*.pt` are ignored). Everything runs on a laptop CPU with 4 threads; the cost table above lists the measured seconds per training run and per 10,000 samples.

The S1 count and the properties were measured with the selfies and RDKit versions printed under the S1 table, and `pyproject.toml` asks for those two series: the SELFIES grammar and the RDKit property code decide those numbers. The other libraries carry no bound.

```
pip install -e ".[dev]"
python scripts/fetch_data.py          # downloads the file and checks its hash
python scripts/make_subset.py         # data/subset.csv, results/data_subset.json
python scripts/model_sizes.py
python scripts/selfies_robustness.py  # E3
python scripts/property_check.py
python scripts/pilot_lr.py            # the peak learning rates
python scripts/train_models.py        # 12 runs, resumable, weights in checkpoints/
python scripts/eval_models.py         # E1 and the likelihoods
python scripts/padding_split.py       # the padding share of the bound
python scripts/temperature_sweep.py   # S3
python scripts/steps_sweep.py         # E2
python scripts/budget_check.py        # exploratory, see the budget check
python scripts/make_figures.py
python scripts/report.py --write      # rewrite the tables of this page
pytest
```

Training is deterministic on one machine with the same library versions: the autoregressive pilot gave the same validation values to four decimals in two runs. Sampling seeds are 1000 plus the run seed and likelihood seeds 2000 plus the run seed. The chunk size of 250 is part of the protocol because it decides how the generator is consumed.
