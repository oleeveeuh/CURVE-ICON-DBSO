# CURVE-ICON-DBSO

**Abstract.** I audit intraoperative ECoG prediction of DBS outcomes under
subject-grouped validation. A historical R2 does not survive grouped splits,
and neural features do not beat baselines. The serving layer is load-tested
separately (589 tests, p95 110ms, 34,177 requests, zero failures). The result is negative and I report it that way.

## Contents

- [Results](#results)
- [Data and cohort](#data-and-cohort)
- [Methods](#methods)
- [Running it](#running-it)
- [Serving layer (synthetic-only, by contract)](#serving-layer-synthetic-only-by-contract)
- [Tests](#tests)
- [Repository structure](#repository-structure)
- [Responsible use](#responsible-use)
- [Known limitations](#known-limitations)
- [Next (cohort-and-design work, not tuning)](#next-cohort-and-design-work-not-tuning)
- [Data citation and license](#data-citation-and-license)


**CURVE** -- The Center for Undergraduate Research in Viterbi Engineering ·
**ICON** -- Informatics and Computing in Neuroscience Lab, USC ·
**DBSO** -- Deep Brain Stimulation Outcome (prediction)

Exploratory, subject-grouped machine-learning analyses on intraoperative ECoG
and clinical measures -- prespecified targets, naive baselines, and predeclared
promotion rules, reporting nulls as results. No valid DBS-outcome performance
estimate exists; nothing here is for clinical use.

> ### note: exploratory research prototype -- not for clinical use
> Retrospective, single-center research with two small cohorts. No valid **DBS-outcome**
> performance estimate exists: the historical n = 8 result was invalidated by a
> prediction-alignment bug plus data leakage. A separate n = 31 real-data analysis of
> concurrent finger-tapping behavior produced a negative exploratory result; it is
> not a treatment-outcome study. Nothing here supports clinical decision-making,
> counseling, patient selection, or DBS programming.
>
> **Independent personal project.** This repository is not sponsored by,
> conducted for, or represented as affiliated with any former lab or
> institution (the acronyms above are historical naming only), and nothing
> here implies endorsement by them. The owner is solely responsible for
> ensuring that any data and resources used are lawful and appropriate --
> see [docs/approvals.md](docs/approvals.md) for the non-blocking notices.

[![CI](https://github.com/oleeveeuh/CURVE-ICON-DBSO/actions/workflows/ci.yml/badge.svg)](https://github.com/oleeveeuh/CURVE-ICON-DBSO/actions/workflows/ci.yml)

## Results

| Study | Cohort | Design | Result | Report |
|---|---|---|---|---|
| DBS outcome | 8 subjects / 9 recordings | prespecified 7-feature schema, subject-grouped CV | **paused -- no valid estimate exists**; the historical R² 0.713 / 0.845 were artifacts of a fold-order alignment bug + leakage and are retracted (figures archived under [`figures/archive/`](figures/archive/README.md)) | [methodology](docs/methodology.md) |
| Kinematic screen | 31 subjects / 31 recordings | 5-fold subject-grouped CV, 3 fixed models vs mean/median baselines | **null** -- best candidate (gradient boosting) 0.523 MAE [0.393, 0.664] vs the median-baseline rule 0.484; corrected permutation null: best raw p = .064 → Holm .642 | [results_kinematic_real.md](docs/results_kinematic_real.md) |
| Three-arm follow-on | 31 subjects; 29 recordings with usable MOVE windows; 38,078 causal windows | frozen contract v1.0.0 → corrective v1.0.1; nested subject-grouped CV; predeclared promotion rule | **global null** -- zero promotions in seven blocks; ten-test Holm minimum adjusted p = 1.0; movement transfer NOT successful in code (decoder MAE 0.721 vs persistence 0.282, 2.6×) | [results_followon_real.md](docs/results_followon_real.md) |
| Adaptive transfer v2 | 31 recordings | frozen contract 2.1.0; 4 primary endpoints, one Holm family; definitive-run gate | **global null rejected -- 3 of 4 endpoints SUCCESS**, but delta-MAE vs the kinematic AR baseline = .000 (Holm 1.0): the calibrated forecast is autoregressive history; neural features added no measurable error reduction. Event-level claims negative; all ablations Holm 1.0 | [results_adaptive_transfer_real.md](docs/results_adaptive_transfer_real.md) |

Correction of record: predictions in the historical pipeline were written in
fold order and later paired with subjects in original row order; the defect was
compounded by full-dataset feature selection, imputation, scaling, and
placeholder features. The corrected evaluation, the tests that pin it
([tests/test_alignment.py](tests/test_alignment.py)), and the archived invalid
figures are the provenance for every number above.

The v1.0.1 follow-on verdicts come from a corrective rerun on inputs proven
identical by byte-equal SHA-256 manifests (contract hash `5e0e2566…`, pinned in
[tests/test_protocol_contract.py](tests/test_protocol_contract.py)); every
unchanged block reproduced v1.0.0 exactly. The v2 study ran under a separately
versioned, explicitly exploratory protocol
([docs/adaptive_transfer_protocol.md](docs/adaptive_transfer_protocol.md)) with
span-local calibration/test isolation and a definitive-run gate (only
exact-draw, ablations-on runs can write the results document). v1.0.1 and its
results are immutable history; confirmatory status is reserved for an external
cohort under an unchanged contract.

What is verifiable without any private data is the evaluation machinery itself,
on deterministic synthetic data
([`figures/synthetic_oof_verification.png`](figures/synthetic_oof_verification.png);
committed metrics in
[`docs/synthetic_demo_metrics.csv`](docs/synthetic_demo_metrics.csv); regenerate
via the quick start below -- seeded, byte-identical across runs):

| Model (LOSO, synthetic cohort) | MAE | RMSE | R² | Pearson r |
|---|---|---|---|---|
| Mean baseline | 5.29 | 6.37 | −0.256 | -- |
| Median baseline | 5.37 | 6.33 | −0.242 | -- |
| Linear Regression | 3.42 | 5.34 | 0.116 | 0.813 |
| Random Forest | 4.37 | 4.92 | 0.249 | 0.556 |
| Gradient Boosting | 4.49 | 4.72 | 0.310 | 0.561 |

*Synthetic data with a planted linear signal -- these numbers demonstrate that
the evaluation is correctly aligned and leakage-controlled; they say nothing
about real DBS outcomes.* All three models beat both baselines by construction
(the generator plants a learnable signal).

## Data and cohort

| Item | Value |
|---|---|
| Source | USC DABI (Data Archive for the BRAIN Initiative) -- processed locally under the owner's independent distributor authorization; **data not included in this repository** (see [docs/data_access.md](docs/data_access.md)) |
| Modalities | UPDRS assessments (pre/post) · intracranial ECoG + recording metadata · cortical thickness (MRI) · HFO features · sensor-glove kinematics |
| Historical DBS-outcome cohort | **8 unique subjects, 9 recordings** -- unverified against source data (tracked artifacts only) |
| Kinematic / follow-on cohort | **31 subjects / 31 recordings** (from 32 local folders; 1 excluded); 29 recordings yielded usable MOVE windows |
| Privacy | No participant data, subject identifiers, raw signals, or per-subject outputs are committed; `data/`, `outputs/`, `*.csv`, `*.mat` are gitignored |

![Cohort and modality flow](figures/cohort_modality_flow.png)

Two questions, kept strictly separate: the paused DBS-outcome question above,
and the active neural–motor question -- ECoG features vs *concurrent
finger-tapping behavior* (motor state during the session, explicitly not
treatment response).

## Methods

Per ECoG channel ([`src/curve_icon_dbso/hfo.py`](src/curve_icon_dbso/hfo.py)):
4th-order zero-phase Butterworth band-pass (default **80–500 Hz**), validated
below Nyquist; Welch PSD → band power and peak frequency; per-channel QC status
+ failure reason -- failures are never zero-filled. Per subject
([`features.py`](src/curve_icon_dbso/features.py)): a **prespecified set of 7
features** -- fixed a priori, no data-driven selection. **Not implemented,
therefore not claimed:** phase-amplitude coupling, artifact rejection, SNR,
stability metrics, spatial summaries. (The historical "18 neural biomarkers" /
"108 features" were unsupported -- artifacts show 32 engineered columns, 2
HFO-derived.)

Validation design (corrected):

1. **Subjects are the evaluation units**: leave-one-subject-out CV -- every fold
   holds out *all* recordings of one subject.
2. **Fold-local preprocessing**: median imputation + standardization inside an
   sklearn `Pipeline`, fit on each training fold only.
3. **Baselines**: `DummyRegressor` mean and median through the identical
   procedure; a model is not called useful unless it beats both.
4. **Aligned out-of-fold predictions**: `oof[test_idx] = pipe.predict(X_test)` --
   regression-tested with nonsequential fold indices.
5. **Metrics**: MAE, RMSE, R², Pearson r + per-subject OOF predictions.
6. **Uncertainty**: subject-cluster bootstrap CIs (2,000 resamples, fixed seed)
   and label-permutation nulls through the complete CV workflow (protocol floor
   200 permutations; the reporting minimum is 1,000 -- pinned in
   [`curve_icon_dbso.protocol`](src/curve_icon_dbso/protocol.py)). Descriptive
   at pilot n, never confirmatory.
7. **No tuning**: hyperparameters fixed and documented.

Small-sample caveat: LOSO on 8 subjects yields exactly 8 held-out predictions;
R² and correlation are unstable at that size (expected R² under the null is
negative), and a single subject can flip any ranking.

![Pipeline architecture](figures/pipeline_architecture.png)

## Running it

```bash
git clone https://github.com/oleeveeuh/CURVE-ICON-DBSO.git
cd CURVE-ICON-DBSO

# locked environment (uv; reproducible per uv.lock; `.python-version` pins
# Python 3.11 -- the same interpreter CI matrix and the Dockerfile use).
# These four extras cover the entire offline test suite plus the demo and
# service (the fifth, `cloud`, is only needed for the Locust load test in
# docs/runbook.md §8c):
uv sync --locked --extra dev --extra api --extra tracking --extra analysis \
  && source .venv/bin/activate
# ...or plain pip, which still works:
# python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,api,tracking,analysis]"

# deterministic synthetic end-to-end run (~seconds; adds bootstrap CIs and a
# label-permutation null -- raise --permutations past the SCI-009 floor of 200;
# reporting p-values requires the protocol's 1,000 reporting minimum, pinned
# in curve_icon_dbso.protocol and tests/test_protocol_contract.py)
curve-icon-demo --output-dir outputs/synthetic_demo

# regenerate README figures
python scripts/make_figures.py
```

Real (authorized, local) data is never in the repository. With a local copy,
two entry points print a non-blocking data-use reminder and default outputs
outside the repository (contracts in each script's `--help`;
[docs/data_access.md](docs/data_access.md)):

```bash
# outcome-analysis HFO features from per-subject .mat folders:
python scripts/run_hfo_extraction.py \
  --input-dir /local/path/to/all_subs_preprocessed_data \
  --output-csv /local/outputs/hfo_channels.csv \
  --aggregated-csv /local/outputs/hfo_subjects.csv \
  --band-low 80 --band-high 500 --fs-override 1200

# kinematic analysis: per-recording .npz files -> feature table ->
# grouped-CV evaluation
python scripts/build_kinematic_table.py \
  --input-dir /local/path/to/recordings_npz \
  --output-csv /local/outputs/kinematic_recordings.csv
python scripts/evaluate_real_kinematics.py \
  --features-csv /local/outputs/kinematic_recordings.csv \
  --output-dir /local/outputs/kinematic_results \
  --stage exploratory
```

## Serving layer (synthetic-only, by contract)

A strictly validated FastAPI service serves a **synthetic-trained**
demonstration model -- an engineering artifact, not a clinical or scientific
result ([docs/api.md](docs/api.md)). One versioned 7-feature schema shared by
training, API, and manifest; hash-verified artifact loading that fails
readiness on any mismatch; batches of 1–256 rows with order-preserving
predictions; payloads, predictions, and feature values never logged (enforced
by tests); non-root single-worker container with a readiness-gated health
check; no `/explain` endpoint
([ADR-002](docs/decisions/ADR-002-explanation-endpoint.md)); the Docker image
trains the model inside the build.

```bash
python scripts/train_synthetic_model.py               # deterministic synthetic artifact

# 1) local service
uvicorn curve_icon_dbso.api.main:app --workers 1 --no-access-log &
sleep 3
curl -fsS http://127.0.0.1:8000/ready        # 200 once the artifact hash chain verifies
curl -fsS http://127.0.0.1:8000/model-info | python3 -m json.tool
curl -fsS -X POST -H 'content-type: application/json' \
  --data @tests/fixtures/synthetic_predict_request.json \
  http://127.0.0.1:8000/predict              # schema-valid synthetic batch, 1–8 rows

# 2) container (image retrains the model internally during the build)
docker build --build-arg SOURCE_SHA=$(git rev-parse HEAD) \
    -t curve-icon-dbso-api:local .
docker run --rm -d -p 8001:8000 curve-icon-dbso-api:local
curl -fsS http://127.0.0.1:8001/ready
curl -fsS -X POST -H 'content-type: application/json' \
  --data @tests/fixtures/synthetic_predict_request.json \
  http://127.0.0.1:8001/predict

# 3) stop both
docker stop $(docker ps -q --filter ancestor=curve-icon-dbso-api:local)
kill %1
```

CI/CD ([.github/workflows/ci.yml](.github/workflows/ci.yml)): every PR runs a
locked install, Ruff, the offline suite with coverage, secret +
subject-identifier scanning, a real container build with SBOM generation and an
exceptions-aware HIGH/CRITICAL vulnerability gate
([docs/vulnerability-exceptions.yml](docs/vulnerability-exceptions.yml)), an
image-content privacy check, and Terraform format/validate/lint/security
scans.

The deployment path
([.github/workflows/deploy.yml](.github/workflows/deploy.yml)) is OIDC-only
(no long-lived keys) and targets the Terraform stack in [infra/](infra/):
CloudFront → ALB (locked to CloudFront) → ECS Fargate, scale-to-zero by
default. **Deployment status:** deployed once, verified end to end,
exercised, then **destroyed** -- the environment is ephemeral by design.
Measured 2026-11-15 ([docs/deployment_report.md](docs/deployment_report.md)):

| Area | Measured result |
|---|---|
| Load test (1→50 users over 5 min, 50 sustained 10 min; synthetic payloads only) | 34,177 requests, **0 failures**, **p95 110 ms** (median 88), max 350 ms, **zero restarts**, memory flat ≈ 24 % |
| Container | image **189.5 MB** (ECR-measured), cold start **0.85 s median** |
| Failure → rollback exercise | failing image unhealthy in ~40 s → alarm fired → circuit breaker rolled back in ~70 s with **zero dropped requests** |
| Drift demonstration | clean sample max PSI **0.005**; shifted sample max PSI **12.6** (all 7 features) -- 0.2 is an *educational* threshold, not validated clinical monitoring |
| Observability | 4 alarms → SNS topic, 2 low-cardinality log metric filters, dashboard; application logs metadata-only, enforced by tests |
| Cost | ≈ $0.84/day with a task running; ≈ $0.54/day scaled to zero; **≈ $0 now** after teardown |

Honesty notes that travel with the numbers: the load-test ramp tops out at
~38 measured req/s, so the 50 req/s acceptance target was **not reached** and
the p95 is valid at the measured load only; alarm→SNS delivery plumbing was
verified by forcing alarm states, but human-visible **email** delivery was
never confirmed; deployment was validated through **local Terraform applies** --
this account's managed SCP denies `iam:CreateOpenIDConnectProvider`, so the
keyless GitHub → AWS deploy path cannot run here and remains explicitly
**unverified** (`enable_github_oidc = false`; the workflow ships for standard
accounts). Full teardown evidence (50-to-0 plan, empty orphan check) and the
step-by-step runbook: [docs/deployment_report.md](docs/deployment_report.md),
[docs/runbook.md](docs/runbook.md).

A local Kubernetes rendering on `kind`
([docs/kubernetes.md](docs/kubernetes.md) + [deploy/](deploy/)) measured p95
19 ms vs ECS's 110 ms -- a shorter network path, not a better service; no
measured problem for Kubernetes to solve. No EKS or cloud Kubernetes exists.

## Tests

```bash
pytest             # offline suite; no private data needed (the project sets -q
                   # via pyproject addopts, so plain `pytest` prints the count)
ruff check src tests scripts
```

**589 offline tests** in the locked quickstart environment above (6 heavy
scientific-tier tests carry the `slow` marker); live status is the CI badge.
With `--extra cloud`, the two Locust-profile tests run; without it they skip.
Container tests build and measure a real image wherever a Docker daemon exists
(local target < 2 s cold start; CI uses a 10 s gross-regression ceiling).
Coverage includes OOF alignment under nonsequential folds, subject-group
integrity, fold-local fitting, hand-calculated metrics, bootstrap and
permutation-null conventions, leakage and governance checks, and an end-to-end
determinism check. CI runs the definitive full suite on Python 3.11 and a
focused compatibility suite on Python 3.12.

## Repository structure

```
src/curve_icon_dbso/   package: config, synthetic cohort, features, HFO, kinematics,
                       evaluation, bootstrap, tracking, reporting, schema,
                       artifact, training, drift (PSI demonstration),
                       api/ (inference service)
scripts/               CLI entry points (demo, synthetic model training, HFO
                       extraction, kinematic table builder + evaluation,
                       figure generation, drift demonstration, security scan,
                       vulnerability gate)
locust/                load-test profile + committed results_stats_history.csv
deploy/                optional local-kind Helm chart + cluster config
tests/                 offline test suite (count printed by pytest)
infra/                 Terraform for the public synthetic AWS track (single root
                       module + one-time remote-state bootstrap; ADR-005)
configs/               example YAML configuration
docs/                  data access, methodology, limitations, compliance notices,
                       API guide, architecture, deployment report, runbook,
                       decisions/, vulnerability exceptions, results reports,
                       protocols
figures/               verified figures (+ archive/ of invalid historical figures)
legacy/                archived original scripts, known-buggy, superseded -- do not run
```

Documentation by goal: system & decisions --
[architecture](docs/architecture.md),
[decision records](docs/decisions/README.md); science --
[methodology](docs/methodology.md), [limitations](docs/limitations.md), the
three results reports above; serving -- [api.md](docs/api.md); deployment --
[deployment report](docs/deployment_report.md) +
[runbook](docs/runbook.md); privacy --
[data_access.md](docs/data_access.md). Historical plans/prompts
([docs/mlops_extension_plan.md](docs/mlops_extension_plan.md) and
implementation-prompt files) are provenance, not current-status summaries.

## Responsible use

This code and its outputs are exploratory research artifacts. They must not be
used for patient care, counseling, cohort selection, or device programming, and
must not be presented as clinically validated. If you build on this work,
preserve subject-grouped evaluation, report baselines, label synthetic vs real
results, and keep participant data out of version control.

## Known limitations

Single-center selection effects; the n = 8 outcome cohort (unverified against
source data) and the 31-subject kinematic cohort; selection effects from
requiring complete multi-modal data; REST/MOVE, anesthesia, and medication
confounds unmodeled; uncalibrated glove measurements; limited movement
duration; version-dependent numerical determinism; percentile bootstrap
intervals that under-cover at this n. Any "top feature" ranking at these n is
noise -- the pipeline refuses to rank features. Details:
[docs/limitations.md](docs/limitations.md).

## Next (cohort-and-design work, not tuning)

1. Replicate on an independent external cohort; pre-register the requirement to
   beat persistence/block-mean/AR baselines, not merely a zero-correlation null.
2. Grow the MOVE cohort to order 10² subjects with longer movement segments;
   the observed subject-level effect near r = .1 would need roughly 800
   subjects for conventional 80 %-power (an illustrative scale marker, not a
   minimum -- size replications on the paired MAE difference vs persistence).
   New data collection or institutional involvement would be a scope change
   ([docs/approvals.md](docs/approvals.md)).
3. Replace band-power summaries with validated, artifact-controlled HFO
   detection.
4. Only then consider uncertainty quantification and interpretation tooling.

## Data citation and license

- **Data:** the pilot dataset (USC DABI) is used locally under the
  owner's independent authorization -- analysis and publication of
  research findings are authorized; the data itself is not
  redistributable. Its citation facts (collection title/accession, DOI,
  access date, required attribution) are recorded in the register
  ([docs/data_access.md](docs/data_access.md)); fields not yet looked
  up are marked `UNKNOWN` / `TO BE VERIFIED` there and filled in
  whenever the public page or agreement text is at hand.
- **License:** [MIT](LICENSE). The code is MIT-licensed; no dataset is
  included or distributed with this repository, and any third-party data
  you bring remains governed by its own recorded terms.
