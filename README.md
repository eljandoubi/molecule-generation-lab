# molecule-generation-lab

At a budget that a laptop CPU can run, how do the molecular string representation (SMILES or SELFIES) and the model family (autoregressive Transformer or absorbing-state masked diffusion) change the quality of generated molecules, and do three published statements hold at this scale?

This is toy scale: 50,000 training molecules, Transformers of about half a million parameters, and minutes of CPU per model. The published results are at a very different scale, so only statements that do not depend on scale are compared.

## Protocol

This section was written and committed before any reported model was trained. The numbers in it are decisions, not results. Every later change is listed under "Changes to the protocol" at the end of the section.

### Claims and the form tested

| Id | Source | Form tested here |
| --- | --- | --- |
| S1 | Krenn, Haese, Nigam, Friederich, Aspuru-Guzik (2020), Self-referencing embedded strings (SELFIES): a 100% robust molecular string representation, Machine Learning: Science and Technology 1, 045024 | A string of 5 to 40 tokens drawn uniformly from the SELFIES alphabet of the training molecules decodes (selfies library) to a string that RDKit parses into a molecule with at least one atom. 10,000 random strings. The same count for random SMILES token strings, and the validity of the samples of the trained models. |
| S2 | Sahoo, Arriola, Schiff, Gokaslan, Marroquin, Chiu, Rush, Kuleshov (2024), Simple and effective masked diffusion language models, NeurIPS 2024, with Austin, Johnson, Ho, Tarlow, van den Berg (2021), Structured denoising diffusion models in discrete state-spaces | The negative log-likelihood of an absorbing-state diffusion model is at most the continuous-time bound of Sahoo et al., Eq. (14): the expectation over t in (0,1) and over masked latents of the weight alpha'(t) / (1 - alpha(t)) times the sum over positions of log of the probability the denoiser gives to the true token. Linear schedule alpha(t) = 1 - t, so the weight is -1/t. |
| S3 | Polykovskiy, Zhebrak, Sanchez-Lengeling, Golovanov, Tatanov, Belyaev, Kurbanov, Artamonov, Aladinskiy, Veselov, Kadurin, Johansson, Chen, Nikolenko, Aspuru-Guzik, Zhavoronkov (2020), Molecular Sets (MOSES): a benchmarking platform for molecular generation models, Frontiers in Pharmacology 11:565644 | The definitions of validity, unique@K, novelty and internal diversity of that paper, and the hypothesis that a sampler that raises validity lowers novelty, tested as a temperature sweep. The paper reports low novelty for autoencoder models and reads it as overfitting; the parts read here do not state the validity and novelty trade-off in those words, so the sweep is a hypothesis of this repository and not a replication. |

What was read: the SELFIES paper in its arXiv HTML version (abstract, introduction, supplement on the grammar); Sahoo et al. in its arXiv HTML version, v2 (Sections 2 to 5, Eq. (5) to (14), Supplements A to E); the MOSES paper on the publisher page (metrics, results, discussion) and the metric code of its repository; only the abstract of Austin et al. The references listed for the data and the method (Gomez-Bombarelli et al. 2018, Irwin and Shoichet 2005, Bemis and Murcko 1996, Rogers and Hahn 2010, Vaswani et al. 2017) are cited and were not read for this repository.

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
- Masked diffusion: the same body without the causal mask and without a time input (Sahoo et al. report that time conditioning changes the perplexity very little, their Table 12). Absorbing-state forward process with the linear schedule alpha(t) = 1 - t, so a token is masked with probability t. Reverse process as in Sahoo et al., Eq. (10) and Sec. 3.2.3: the mask logit is removed (zero masking probabilities) and unmasked tokens are copied (carry-over unmasking). Padding is a token that is masked and predicted like any other, so the bound covers the whole padded sequence.

### Training

AdamW with betas (0.9, 0.98) and weight decay 0.01. The peak learning rate is chosen on validation loss among the values listed under "Pilot". There are 60 warm-up steps, then cosine decay to 10 percent of the peak. Gradient clipping at 1.0, batch 64, 1,200 steps (about 1.5 passes over the training set), 4 CPU threads. The data order depends on the seed only (a fresh permutation per pass from `numpy.random.default_rng(seed)`). The four configurations of a seed see the same molecules in the same order, and all twelve runs take the same number of optimizer steps. Seeds 0, 1 and 2.

The diffusion loss is the estimator of Eq. (14) with the weight -1/t. With t uniform on (0,1) this estimator has infinite variance under the linear schedule (the integrand is 1/t times a masked count of order t, so the second moment behaves like the integral of 1/t). It is therefore computed with an importance density for t, a half and half mixture of the uniform density and the Beta(1/2, 1) density, and the estimate is divided by that density. It stays unbiased, and a test checks this on a case with a known answer.

Pilot. Short runs of 300 steps with seed 100 on the SMILES molecules choose the peak learning rate of each family among 1e-3 and 3e-3 by validation loss. The test molecules are not used. Results go to `results/pilot_lr.json`.

### Sampling and metrics

- Autoregressive sampling is ancestral with a key-value cache, temperature tau. Diffusion sampling is ancestral over T steps of the reverse process: at step i of T (counted from 0) each masked token is unmasked with probability 1/(T - i), which is Eq. (10) with alpha(t) = 1 - t, and is then drawn from the denoiser at temperature tau. Each step is one network call. The default is T = 32.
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

Entries 1 to 5 were made before any test molecule was scored or any sample was drawn from a reported model. An entry made after that point would say so.

1. Per-token values of the diffusion bound were not defined above. The bound of a molecule is divided by the number of its tokens plus the end token, the same count as for the autoregressive NLL of that molecule. The gap per token is the sum over the test molecules of (bound minus exact NLL) divided by the sum of those counts. Its interval resamples molecules, after the three seeds of each family are averaged per molecule; the gap of each seed is listed next to it.
2. Sampling and likelihood evaluation run in chunks of 250 sequences, drawn in order from one seeded generator. A chunk of 1,000 took a diffusion process to 1.3 GB of memory. Because the chunks consume the generator in order, the first 2,000 samples of a 10,000-sample run are the same strings as a 2,000-sample run. The tau = 1 row of the temperature sweep and the 32-step row of E2 use this: they are checked against E1 instead of being drawn again. The pilot was run twice, with chunks of 1,000 and then 250, and chose 3e-3 for both families each time.
3. During training the validation NLL of the first 500 validation molecules is recorded every 200 steps. It is a log; no choice depends on it.
4. With three seeds, a percentile bootstrap of a mean of three paired differences gives the range of the three values (the chance that a resample repeats the smallest value three times is 1/27, above 2.5 percent). The per-seed differences are listed with every such interval.
5. Two details the text above leaves open. The standard deviation over seeds divides by n - 1. Weight decay applies to weight matrices and embeddings but not to biases or normalization parameters.
