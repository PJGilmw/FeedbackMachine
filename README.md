# FeedbackMachine

**Model environmental feedback loops in Life Cycle Assessment — dynamically and
prospectively — on top of [Brightway](https://docs.brightway.dev/),
[bw_timex](https://docs.brightway.dev/projects/bw-timex/) and
[premise](https://github.com/polca/premise).**

Life Cycle Assessment has traditionally relied on a strict separation between the
environment and the economy. Weidema et al. (2018) proposed relaxing this boundary
and unifying economic activities and environmental mechanisms within an extended
techno-biosphere matrix, so that environmental feedbacks become input/output flows
between environmental mechanisms and economic activities: emissions trigger
environmental mechanisms, which in turn generate feedback flows back to the
technosphere, closing the loop.

`FeedbackMachine` operationalizes this idea. An elementary flow acts as an initial
perturbation (analogous to a functional-unit demand), and the package propagates
its feedbacks through time, producing a time-resolved, characterized inventory. It
rigorously separates **endogenous** effects (attributable to the initial emission)
from **exogenous** system dynamics using partial derivatives within a matrix-based
LCA formulation, which lets multiple feedback loops interact consistently.

## Installation

```bash
pip install FeedbackMachine
```

or, from source:

```bash
git clone https://github.com/PJGilmw/FeedbackMachine.git
cd FeedbackMachine
pip install -e .
```

To also build prospective background databases with premise (heavy, and gated by
a key you request from the premise authors):

```bash
pip install -e ".[prospective]"
```

For development (tests):

```bash
pip install -e ".[dev]"
```

### Requirements

- Python ≥ 3.10
- A Brightway 2.5 project (`bw2data`, `bw2calc`), with a biosphere database and, for
  realistic use, ecoinvent and premise-built prospective databases.
- `bw_timex`, `bw_temporalis`, `dynamic_characterization` for the dynamic/temporal
  inventory and characterization.

`premise` is an **optional** dependency: it is only needed to generate the
prospective background databases and requires a decryption key (email
`romain.sacchi@psi.ch`).

## Quickstart

```python
import logging
import FeedbackMachine as fb

logging.basicConfig(level=logging.INFO)  # optional: see propagation progress

# 1. Response / modulation models (how the technosphere responds to drivers)
registry = fb.ModelRegistry()
# ... register fb.ExactModel(...) / fb.build_nd_rbf_from_samples(...) ...

# 2. Driver/demand time-patterns (how a driver or induced demand evolves over
#    time after an emission)
lookup = fb.PatternLookup(patterns, param_points=points, param_names=names)

# 3. Assemble the full input dictionary (settings + feedbacks) and run
machine = fb.FeedbackMachine(dict_feedbacks)
machine.propagate()

# 4. Assemble and characterize the total impact
machine.prepare_computation_total_feedback_impact()
machine.compute_impact_feedback_dynamic(perturbation_amount, metric, method)
```

See the full worked example — including building the initialization databases,
response functions, exogenous trajectories, and premise prospective databases —
in [`examples/demonstration.ipynb`](examples/demonstration.ipynb).

## Examples

The [`examples/`](examples/) folder contains notebooks (outputs cleared):

- `demonstration.ipynb` — full walkthrough of the framework.
- `demonstration_quickstart.ipynb` — minimal single-feedback run.
- `demonstration_two_feedbacks.ipynb`, `demonstration_three_feedbacks.ipynb`,
  `demonstration_merged_feedbacks.ipynb`, `demonstration_many_feedbacks.ipynb` —
  multiple coupled feedbacks.
- `demonstration_two_feedbacks_pGWP.ipynb` — the two-feedbacks case with prospective
  pGWP characterization (MESSAGE SSP2-4.5).
- `demonstration_batch_parallel.ipynb` — running scenario batches in parallel with
  Ray (`pip install "FeedbackMachine[parallel]"`).
- `verification_trivial_cases.ipynb` — hand-solvable regression checks.
- `explore_coupling_matrix.ipynb` — step-by-step walk-through of the coupling matrix
  built in `FeedbackMachine.propagate()`.
- `exiobase_health_FR_air_emissions.ipynb` — derives the EXIOBASE emission profile
  used in the two-feedbacks examples (results in `exiobase_health_FR_results/`).

Most notebooks need a Brightway project with ecoinvent and premise databases, and
some read external input data (temperature trajectories, REMIND scenarios, yield
sensitivities) from local paths that you must adapt.

## Public API

Engine:

- `FeedbackMachine` — propagate feedbacks and assemble the total impact.
- `FeedbackMatrixGenerator` — build the per-time-step temporalized feedback database.

Response / modulation utilities:

- `create_curve`, `make_derivative`
- `ExactModel`, `NDRBFModel`, `build_nd_rbf_from_samples`
- `ModelRegistry`
- `PatternLookup`
- `numerical_partial`, `finite_difference_partial`, `check_partial_consistency`

Project / batch utilities (for running independent scenario batches in
parallel processes/kernels — see `project_batches.py`'s module docstring for
why each process needs its own Brightway project, not a shared one):

- `create_project_copies`, `setup_project_batches` — make N independent
  copies of a Brightway project (via `bw2data`'s own `copy_project`), one per
  worker process/kernel.
- `estimate_project_size` — check a project's on-disk size before copying.
- `merge_batch_results` — combine multiple pickled per-batch result dicts
  into one, detecting keys that collide across batches.
- `delete_project_copies` — clean up batch project copies afterward.

> **Safety note.** Never call these functions from more than one process
> against the same source project at the same time — they call
> `bd.projects.set_current` internally, the exact call documented as unsafe
> for concurrent, cross-process use in `machine_faster.py`'s module
> docstring. Call them once, from a single script, before spawning workers
> and again after they finish; it is the resulting project *copies* that are
> then safe to use concurrently, not these functions themselves.

> **Deprecation note.** The classes were previously named `Feedback_machine` and
> `Feedback_Matrix_Generator`. These names still work as aliases but are
> deprecated; use `FeedbackMachine` and `FeedbackMatrixGenerator`.

## Tests

The response/modulation utilities are covered by a Brightway-free test suite:

```bash
pytest
```

(The full end-to-end propagation needs a configured Brightway project with
ecoinvent + premise databases and is demonstrated in the notebook.)

## Citation & references

If you use this package, please cite the underlying frameworks and the
methodological references it builds on:

- Weidema, B. P. et al. (2018) — extended techno-biosphere matrix.
- Müller, J. et al. (2025) — `bw_timex`, time-explicit LCA.
- Sacchi, R. et al. (2022) — `premise`, prospective LCA databases.
- Maes et al. (2023) — marginal consequential prospective databases.
- Barbosa Watanabe & Cherubini (2026) — prospective dynamic GTP factors.
- Rosenzweig, C. et al. (2014) — global gridded crop models.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
