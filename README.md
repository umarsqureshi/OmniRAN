# OmniRAN: Full Phase Space Unfolding with Reweighting Adversarial Networks

This is the official repository accompanying the paper _*Full Phase Space Unfolding with Reweighting Adversarial Networks*_.

OmniRAN learns particle-level event weights by comparing the corresponding
reweighted detector events with data. This release contains the non-saturating
BCE formulation and PFN implementations of the OmniFold and AUSSIE baselines.
The networks take particle sets as inputs; observables are constructed after
unfolding.

| Experiment | Simulation / Generation | Data / Truth | Methods |
|---|---|---|---|
| Z + jets, leading jet | Pythia 8.243, tune 26 | Herwig 7.1.5 | OmniRAN, OmniFold, AUSSIE |
| Parton-level `pp → tHj` | Mixture of CP angles | CP angle π/4 | OmniRAN, OmniFold, AUSSIE |
| H1 deep inelastic scattering | Rapgap 3.1 | Djangoh 1.4 | OmniRAN, OmniFold |

Each configuration runs four training seeds, `17, 23, 41, 59`, with a fixed
75% / 10% / 15% train / validation / test split. The split seed is `12345` and
the two members of every simulated detector–particle pair stay together.
Target truth is used only for the final closure evaluation. H1 uses the
matched-selection benchmark and retains the nominal simulation weights.

## Installation

Use Python 3.10 or newer and install a PyTorch build appropriate for your GPU.
From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The paper plots use Computer Modern through LaTeX. Install a TeX distribution
with `latex`, `pdflatex`, `dvipng`, `booktabs`, `geometry`, and `bold-extra`.
A full TeX Live installation supplies these packages. Training does not require
LaTeX. `plot.py --no-tex` creates a Matplotlib preview without compiling the
combined document.

## Data

### Z + jets

Download all Pythia26 and Herwig shards from the public
[OmniFold dataset](https://doi.org/10.5281/zenodo.3548091), then prepare the cache:

```bash
python download.py --raw-dir data/leading_jet/raw
python prepare.py --experiment leading_jet --raw-dir data/leading_jet/raw
```

Downloads are checksum-verified and can resume partial transfers. The default
downloads the complete samples; it does not select a small development cache.
The PFNs use the constituent transverse momentum, jet-relative rapidity and
azimuth, and particle-identity encoding.

### Yukawa

Obtain the paired files used for the AUSSIE Yukawa study:

```text
data/yukawa/raw/nompi_sampled_new.h5
data/yukawa/raw/cp_vio_yukawa_nompi_fixed.h5
```

 Then prepare the dataset:

```bash
python prepare.py --experiment yukawa --raw-dir data/yukawa/raw
```

All source angles are retained; the target is restricted to 45 degrees.
Inputs are three partons at truth level and eight reconstructed object slots,
using four-momentum components and an object-type encoding. The CP angle is
not an input.

### H1

Obtain the paired Eminus06 files in the
[H1Unfold](https://github.com/ViniciusMikuni/H1Unfold) format:

```text
data/h1/raw/Rapgap_Eminus06.h5
data/h1/raw/Djangoh_Eminus06.h5
```

Each file must contain `reco_particle_features`, `gen_particle_features`,
`reco_event_features`, and `gen_event_features`, with corresponding rows.
Then prepare the data:

```bash
python prepare.py --experiment h1 --raw-dir data/h1/raw
```

The cache keeps events passing both supplied selections, includes the scattered
electron as a separate token, and preserves the nominal Monte Carlo weights.
AUSSIE is not included for H1.

Data preparation never overwrites a cache. Use `--reuse-existing` to validate
and reuse one. An existing paper cache can also be passed directly to training
and plotting with `--processed-dir /path/to/cache`; the original raw files are
not needed once the complete cache has been prepared.

## Reproduce the comparisons

```bash
python run.py --config configs/leading_jet.json
python run.py --config configs/yukawa.json
python run.py --config configs/h1.json
```

Each command trains the configured methods and four seeds sequentially, then
builds the comparison report. In total there are 32 fits. A GPU is recommended.
All paths in the configurations are relative to the working directory.

For separate GPU jobs, select one method and seed and make the report after
all runs finish:

```bash
python run.py --config configs/leading_jet.json --methods omniran --seed 17 --no-plots
python run.py --config configs/leading_jet.json --methods omnifold --seed 17 --no-plots
python run.py --config configs/leading_jet.json --methods aussie --seed 17 --no-plots
# Repeat for seeds 23, 41, and 59.
python plot.py --config configs/leading_jet.json
```

Use the corresponding configuration for Yukawa or H1. H1 accepts only
`omniran` and `omnifold`. Jobs write separate directories, so the same commands
can run concurrently. No scheduler or institutional paths are required.

Useful options:

```bash
# Inspect the resolved run configurations without training.
python run.py --config configs/yukawa.json --dry-run

# Use an existing cache and a different output location.
python run.py --config configs/h1.json --processed-dir /path/to/cache --output-root results

# Continue an interrupted run using its saved state.
python run.py --config configs/leading_jet.json --methods omniran --seed 17 --resume --no-plots

# Rebuild a report, or explicitly select a completed subset.
python plot.py --config configs/h1.json
python plot.py --config configs/h1.json --seeds 17 --methods omniran omnifold
```

Reports require every requested run; a missing or incomplete seed is not silently
dropped. Configuration files contain the training settings and can be edited
for new studies. Use a new output directory when changing the recipe.

## Outputs and paper observables

```text
runs/<experiment>/<method>/seed_<seed>/
    config.json
    training_summary.json
    weights.npz
    ... checkpoints and validation history
runs/<experiment>/comparison/
    comparison.tex
    comparison.pdf
    metrics.json
    metrics.csv
    figures/
```

`weights.npz` contains test-event identifiers and learned correction factors.
For H1 the physical event weight is the correction multiplied by the nominal
Monte Carlo weight. Reports check event alignment before combining seeds.

Plots use the paper's fixed bins, colors, solid lines, LaTeX labels, and
`9 × 9` observable panels with a `3:1` main/ratio split. Ratio limits are
`0.8–1.2`. Error bars combine training-seed variation and finite-test-sample
uncertainty; the shared test sample is not treated as independent across seeds.
Panels are arranged three per row, up to six observables per figure.

Only the paper observables are exported:

- **Z + jets (15):** jet mass, multiplicity, width, ln ρ, τ₂₁, z_g, jet p_T,
  rapidity, Les Houches angularity, λ₂, τ₂, soft-drop mass, photon and charged
  p_T fractions, and p_T dispersion. Both detector and particle plots.
- **Yukawa (21):** top E, p_x, p_y, p_z, p_T, η; Higgs E, p_z, η;
  light-parton p_x, p_y, p_T; top–Higgs Δη and ΔR; Higgs–jet and top–jet
  Δφ, Δη, ΔR; and x₂. Parton-level plots only.
- **H1 (12):** HFS p_x, p_y, p_z, E, invariant mass, scalar p_T;
  p_T-weighted hadron η, hadron φ width, leading-hadron p_T, hadron η width,
  charged multiplicity, and p_T dispersion. Both detector and particle plots.

Tables contain particle/parton-level `100 D_VLC` and unbinned `W₁` only, with
means and sample standard deviations across training seeds. They include
Generation and the requested unfolded methods. The best value is bold and
the second best is italicized. Detector observables used internally for
checkpoint selection are not added to the report. Timing summaries use the
completed runs' measured elapsed times, including training I/O, validation,
checkpointing, and weight export, but excluding data preparation and plotting.

## Tests

```bash
python -m pip install pytest
python -m pytest
```

Tests use small synthetic samples in the real input formats. They check paired
splits, masking, H1 nominal weights, training losses, checkpoint continuation,
and the reported metrics. They do not download data or launch production fits.

## References

- [Reweighting Adversarial Networks](https://arxiv.org/abs/2606.06603)
- [OmniFold](https://arxiv.org/abs/1911.09107)
- [Particle Flow Networks](https://arxiv.org/abs/1810.05165)
- [AUSSIE](https://arxiv.org/abs/2602.24282)
- [AUSSIE implementation](https://github.com/heidelberg-hepml/aussie)
- [Schedule-Free learning](https://github.com/facebookresearch/schedule_free)

The implementation is self-contained; no original experiment repository is
required. Data and third-party libraries retain their own access and
license terms.
