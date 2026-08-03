# Multiomics CFTR Outcome Forecasting

> **Pre-publication research code.** This repository is shared for portfolio
> and research-visibility purposes only and is not open source. Reuse,
> redistribution, or derivative use requires prior written permission.

This repository is the public code companion to my Computer Science master's thesis on forecasting individual clinical outcomes after
elexacaftor/tezacaftor/ivacaftor (ETI) therapy in cystic fibrosis (CF). The study integrates irregular longitudinal clinical records, respiratory shotgun metagenomics, and systemic inflammatory-marker profiles to predict the next recorded value of five continuous outcomes: BMI, FEV1pp, MEF25, Lung Clearance Index (LCI), and sweat chloride.

To the best of the literature reviewed for this study, prior work in this space has largely fallen into a few categories: clinical-only prognostic models that lose accuracy under external validation ([Qin et al., 2023](https://doi.org/10.1371/journal.pdig.0000179)); single-omics predictors such as microbiome-based classifiers ([Acosta et al., 2018](https://doi.org/10.1136/thoraxjnl-2018-211510); [Zhao et al., 2021](https://doi.org/10.1093/infdis/jiaa655)) or targeted proteomics ([Quon et al., 2016](https://doi.org/10.1136/thoraxjnl-2014-206710)); single-modality transcriptomic response prediction ([Yue et al., 2024](https://doi.org/10.1165/rcmb.2024-0103OC)); or descriptive multi-omics integration that characterizes host–microbe biology without forecasting future outcomes ([Lee et al., 2020](https://doi.org/10.3389/fphar.2020.569821); [O'Connor et al., 2022](https://doi.org/10.3389/fcimb.2022.805170); [Kruk et al., 2024](https://doi.org/10.1128/msystems.00929-23); [Frey et al., 2025](https://doi.org/10.1038/s41598-025-32565-y)). Multi-omics benchmarking work has also shown that no single integration strategy is uniformly best, and that missing modality overlap and batch effects remain major obstacles ([Hauptmann & Kramer, 2023](https://doi.org/10.1186/s12859-023-05166-7); [Flores et al., 2023](https://doi.org/10.3389/frai.2023.1098308); [Yu et al., 2024](https://doi.org/10.1186/s13059-024-03401-9)). Longitudinal, patient-level forecasting of continuous ETI outcomes from multiple integrated modalities remains largely unaddressed.
This study fills that gap: it formulates response prediction as patient-level, multi-target regression using all information available up to the current visit, and evaluates whether the resulting models generalise to unseen patients, age cohorts, and clinical sites.



## Project Context

The research was conducted within **DigiStrucMed** (Else Kroener
Promotionskolleg Hannover, "Digitale Transformation in der Medizin"), funded
by the **Else Kroener-Fresenius Foundation** (2020_EKPK.20).

The computer-science work was carried out by **Shreya Ghosh** at the
**L3S Research Center, Leibniz University Hannover**, in collaboration with
the Pediatric Pulmonology team at **Hannover Medical School (MHH)** led by
**Prof. Dr. Anna-Maria Dittrich**. **Miriam Lisa Caterina Rehband** conducted
parallel medical doctoral research on the same clinical study. **Ilona
Rosenboom** supervised that work and contributed to the wet-lab and
metagenomic components. The master's thesis was supervised at L3S by
**Johanna Schrader**, with **Prof. Dr. Wolfgang Nejdl** as first examiner.

The modelling work and its extension toward a manuscript are not yet
published. The code is therefore currently made visible as a research preview,
without an open-source licence. Licensing can be reconsidered after publication
and approval by the responsible project and data-owning institutions.

## Research Questions

The project asks:

1. Can current clinical and molecular measurements predict the next recorded
   clinical state better than carrying forward the patient's last value?
2. Does explicit longitudinal history improve forecasting under small,
   irregular, and incomplete multimodal data?
3. Do biologically engineered descriptors or latent factors improve upon raw
   high-dimensional omics histories?
4. Can TabPFN exploit compact patient histories more effectively than
   conventional linear and tree-based regressors?
5. Which findings remain stable for unseen patients, younger cohorts, and
   external clinical sites?

## Study Data

The descriptions below document the analytical design without distributing
patient-level or molecular data.

### Cohorts and Clinical Records

The harmonised study population comprised **106 people with CF receiving ETI**
and **449 clinical visit records**. A clinical row represents one patient at
one visit anchor and contains the available cohort, site, age, sex, treatment
and visit timing, respiratory sample annotation, and clinical measurements.
Follow-up was irregular and treatment-aligned rather than a uniform time grid.
Of the 106 patients, 104 had at least two clinical visits and could contribute
to next-observation modelling.

| Age cohort | Site(s) | Patients | Clinical records | Median visits per patient |
|---|---|---:|---:|---:|
| 2-5 years | Giessen, Hannover, Heidelberg | 60 | 289 | 4 |
| 6-11 years | Hannover | 16 | 46 | 3 |
| 12+ years | Hannover | 30 | 114 | 4 |
| **Total** | Three centres | **106** | **449** | |

The 2-5-year cohort was the only multicentre cohort:

| Site in the 2-5 cohort | Patients | Clinical records |
|---|---:|---:|
| Giessen | 12 | 93 |
| Hannover | 28 | 107 |
| Heidelberg | 20 | 89 |

This design means that age, site, follow-up density, sample type, and modality
availability are partly coupled. Site-transfer experiments are consequently
also tests of cohort and measurement-regime shift, not pure geographic
validation.

### Prediction Targets

Each supervised row uses information available at a current visit and earlier
visits to predict the next observed target value. Availability differed
substantially by endpoint:

| Target | Non-missing clinical rows | Patients represented | Adjacent transitions |
|---|---:|---:|---:|
| BMI | 427 | 105 | 306 |
| FEV1pp | 285 | 87 | 191 |
| MEF25 | 255 | 82 | 166 |
| LCI | 240 | 93 | 138 |
| Sweat chloride | 270 | 103 | 160 |

After the complete transition-building rules were applied, the target-wise
forecasting tables contained 320 BMI, 216 FEV1pp, 193 MEF25, 169 LCI, and
172 sweat-chloride rows. These are repeated observations, not independent
patients, which is why splitting and inference were performed at patient
level.

### Respiratory Metagenomics

The project received **245 respiratory shotgun-metagenomic abundance
profiles** processed with the alignment-based
[Wochenende](https://doi.org/10.1186/s12864-022-08985-9) workflow. Abundances
were supplied as reads per million mapped (RPMM). In each delivered matrix,
columns represented respiratory samples and rows represented microbial taxa.

| Cohort | Raw profiles | Clinically linked profiles | Linked patients | Raw taxa rows |
|---|---:|---:|---:|---:|
| 2-5 years | 98 | 95 | 41 | 304 |
| 6-11 years | 42 | 42 | 16 | 196 |
| 12+ years | 105 | 105 | 30 | 208 |

The matrices required taxon harmonisation because their raw taxonomic spaces
were cohort-specific. Respiratory sampling also differed by cohort and visit:
the 2-5-year data were dominated by throat swabs (`Rachenabstrich`), while the
12+ cohort contained deep cough swabs and induced sputum. Sample type was
retained as a technical and biological context variable rather than assumed to
be interchangeable.

Metagenomic preprocessing included common-taxon CLR features, rare-taxon
presence/hurdle representations, genus-level CLR features, ecological
descriptors, and reduced representations. Descriptor features included alpha
diversity, community dominance, dysbiosis distance, pathogen burden, and
community/module summaries.

### Systemic Inflammatory Profiles

The secretomic branch comprised **160 visit-linked systemic inflammatory
profiles**, all linked to clinical rows:

| Cohort | Profiles | Patients | Visit coverage |
|---|---:|---:|---|
| 6-11 years | 46 | 16 | V1, V2, V4 |
| 12+ years | 114 | 30 | V1-V5 |

No secretomic file was available for the 2-5-year cohort. Secretome
availability is therefore structurally cohort-dependent, not randomly missing.

The delivered 15-variable panel contained leukocytes, neutrophils,
lymphocytes, monocytes, CRP, G-CSF, GM-CSF, IL-10, IL-13, IL-17, IL-1 beta,
IL-4, IL-6, IL-8, and MCP-1. Marker completeness varied: 131 profiles
contained at least one inflammatory measurement, while 64 contained all 15.
These profiles represent systemic inflammatory measurements; they are not an
additional modality separate from the inflammatory-marker secretome.

### Modality Overlap

At patient level, 46 patients had clinical, metagenomic, and secretomic data
available at least once; 41 had clinical and metagenomic data; and 19 had
clinical data only. At visit level, 147 clinical rows had all three modalities
before target-specific filtering. Models therefore used explicit availability
information and target-specific tables instead of treating the study as a
complete multi-omics matrix.

## Data Provenance and Availability

**No patient-level clinical data, molecular profiles, intermediate datasets,
model-ready matrices, trained models, or derived result tables are distributed
with this repository.**

The analysis used pseudonymised data supplied through collaborating clinical
and biomedical groups. The data are not owned by the repository author, and
permission to redistribute them has not been granted. The public scripts show
the analytical logic and expected data flow, but the repository is not
end-to-end reproducible without authorised access to the original inputs.

Published components and closely related airway-metagenome resources include:

- Pallenberg et al. (2022),
  [Impact of Elexacaftor/Tezacaftor/Ivacaftor Therapy on the Cystic Fibrosis Airway Microbial Metagenome](https://doi.org/10.1128/spectrum.01454-22).
  This paper describes early longitudinal ETI-associated metagenomic
  measurements in the Hannover 12+ cohort.
- Halle et al. (2025),
  [Reduction of Systemic Inflammation by Elexacaftor/Tezacaftor/Ivacaftor Correlates with Lung Function Improvement in Cystic Fibrosis](https://doi.org/10.1183/13993003.00150-2025).
  This paper provides clinical and inflammatory context for the older
  ETI-treated cohorts.
- Pienkowska et al. (2023),
  [The Cystic Fibrosis Upper and Lower Airway Metagenome](https://doi.org/10.1128/spectrum.03633-22).
- Pust et al. (2020),
  [The Human Respiratory Tract Microbial Community Structures in Healthy and Cystic Fibrosis Infants](https://doi.org/10.1038/s41522-020-00171-7).

The latter two publications provide related/reference airway-metagenome data
and methodological context. They are not the source of the complete
longitudinal ETI prediction dataset used here.

Additional cohort data, longitudinal follow-up, metagenomic processing, and
medical analyses form part of ongoing work in Miriam Lisa Caterina Rehband's
medical doctoral thesis at MHH. Data availability and the appropriate citation
for that work will be determined by the responsible investigators and future
publication. This repository cannot grant data access.

## Analytical Workflow

```text
site-specific clinical tables       respiratory RPMM matrices
              |                               |
              +---- identifier and visit harmonisation ----+
                                      |                    |
                            inflammatory profiles          |
                                      |                    |
                                      +---- multimodal visit index
                                                   |
                                      target-wise transitions
                                                   |
                     +-----------------------------+------------------+
                     |                             |                  |
              raw history                  compressed omics     compact history
                     |                             |                  |
              classical models          classical models         TabPFN
                     +-----------------------------+------------------+
                                                   |
                         patient-level evaluation, inference, and SHAP
```

The original implementation retains `Setup-A`, `Setup-B`, `Setup-B2`,
`Setup-C`, `Setup-C2`, and `Setup-D` names. These names identify experimental
table families; the thesis groups them into four conceptual phases:

| Thesis phase | Internal setup names | Question and representation |
|---|---|---|
| **Phase 1: no-history screening** | Setup A; Setup B `raw-features-simple` | Same-state feasibility and current-to-next-visit prediction from one visit plus minimal timing/previous-target context. |
| **Phase 2: raw longitudinal history** | Setup B and B2 `raw-features-int-ext` | Full-history and compact L2C summaries with raw-reduced omics. |
| **Phase 3: compressed omics history** | Setup B/B2 `descriptor-features`; Setup C/C2 MOFA, MOFA+, MEFISTO | Biologically engineered descriptors or latent factors under full-history and L2C containers. |
| **Phase 4: TabPFN** | Setup D1, D2, D2.1, D2.2 | Pretrained and fine-tuned TabPFN with compact L2C history and raw-reduced omics; balanced-support sensitivity analyses. |

### History Representations

- **Full history** expands each prior feature into previous value, historical
  mean, minimum, maximum, net change, recent slope, and recency summaries.
- **L2C history** converts variable-length trajectories into a smaller,
  fixed-width representation using the most recent value, time since that
  value, recent change, and historical range.
- **Descriptor history** replaces many taxon- and marker-level variables with
  interpretable ecological and inflammatory summaries.
- **Latent history** uses MOFA, MOFA+, or MEFISTO factors to represent shared
  multimodal structure.
- **TabPFN history** retains raw-reduced molecular variables while using the
  compact L2C container to remain within the model's practical feature budget.

## Evaluation Design

The evaluation was designed around the effective number of independent
patients rather than the larger number of repeated rows.

- **Grouped holdout:** unseen patients are held out from model development.
- **Age-cohort transfer:** models trained on the 6-11 and 12+ cohorts are
  evaluated on the 2-5 cohort.
- **Site transfer:** Hannover-to-Giessen/Heidelberg and the reverse direction
  test distribution shift.
- **Persistence baseline:** the patient's most recent target value is carried
  forward to the next visit.
- **Primary error:** patient-weighted NRMSE prevents patients with many visits
  from dominating the result.
- **Inference:** patient-block permutation tests, false-discovery-rate
  correction, bootstrap uncertainty/stability analysis, and overfitting
  diagnostics.
- **Interpretability:** permutation reliance and SHAP analyses are restricted
  to selected, statistically supported models and describe model reliance, not
  causality.

The classical benchmark covered additive and regularised linear models,
decision trees, bagging and randomised tree ensembles, and gradient-boosted
trees. Phase 4 compared pretrained TabPFN with one-shot, few-shot (three rows
per patient), and full-shot fine-tuning.

## Results by Phase

### Phase 1: No-History Screening

Same-state multimodal screening found usable signal for BMI, LCI, and sweat
chloride, but not consistently for FEV1pp or MEF25. In the stricter
current-to-future task, minimal previous-state and timing information supported
BMI, FEV1pp, and LCI, while MEF25 and sweat chloride remained dominated by
persistence. The phase showed that apparent cross-sectional signal does not
automatically translate into next-visit generalisation.

### Phase 2: Full Raw-History Modelling

Expanding raw multimodal history did not produce a consistent gain. In grouped
holdout, only BMI retained a selected learned model, and it did not improve on
persistence at patient level; the remaining targets reverted to persistence.
Neither full-history nor L2C was uniformly superior. The full raw-history table
contained roughly 3,010 predictors for only about 40-65 training patients per
target, making the feature-to-patient ratio the central limitation.

### Phase 3: Compressed Omics

Compression recovered signal that raw history had obscured. Descriptor
full-history ExtraTrees produced the strongest LCI result
(patient-weighted NRMSE 0.443, q = 0.030), and descriptor ExtraTrees also
replaced persistence for grouped-holdout FEV1pp (NRMSE 0.702, q = 0.007).
MOFA+ was the most consistent latent branch, supporting FEV1pp and LCI in
grouped holdout and MEF25 in older-to-2-5 transfer. BMI remained dominated by
its previous value, and the MEFISTO sweat-chloride result was overfit-limited.

### Phase 4: TabPFN

TabPFN was useful for selected targets rather than a universal replacement for
the classical pipelines. Few-shot grouped-holdout fine-tuning was strongest for
BMI (NRMSE 0.115, q = 0.011). Full-shot grouped holdout was selected for
FEV1pp (NRMSE 0.214, q = 0.011), but was nearly identical to pretrained
TabPFN. Sweat chloride reached NRMSE 0.272 in grouped holdout across pretrained,
few-shot, and full-shot configurations, so fine-tuning added no clear gain and
balanced-support significance was not retained. MEF25 was supported only in
few-shot older-to-2-5 transfer (NRMSE 0.245, q = 0.048). LCI did not pass the
significance gate in any TabPFN setting, reinforcing the importance of the
descriptor representation found in Phase 3.

## Target-Level Summary

| Target | Strongest supported setting | Interpretation |
|---|---|---|
| BMI | Few-shot TabPFN, grouped holdout; NRMSE 0.115, q = 0.011 | A slow-moving outcome dominated by personal historical range, recent BMI, and age. |
| FEV1pp | Full-shot TabPFN, grouped holdout; NRMSE 0.214, q = 0.011 | Predictive reliance centred on recent FEV1pp range and related respiratory history; transfer was less stable. |
| LCI | Descriptor full-history ExtraTrees, grouped holdout; NRMSE 0.443, q = 0.030 | Community-level microbiome and inflammatory descriptors were more useful than compact raw taxa history. |
| MEF25 | Few-shot TabPFN, older-to-2-5 transfer; NRMSE 0.245, q = 0.048 | Sparse direct support led the model to rely on correlated LCI and FEV1pp history; evidence was split-specific. |
| Sweat chloride | Pretrained/fine-tuned TabPFN, grouped holdout; NRMSE 0.272 | Signal reflected treatment stage and recent response but was sensitive to support and cohort composition. |

These results are conditional research findings from a small, heterogeneous
cohort. They do not establish a clinically deployable prediction system.

## Repository Guide

Only source code, selected notebooks, and environment specifications are
included. Restricted data, generated result directories, fitted models,
checkpoints, embeddings, and patient-level outputs are excluded.

```text
.
|-- README.md
|-- environment.full.yml
|-- requirements.pip.txt
|-- src/
|   |-- analysis/                       # QC and longitudinal-support notebooks
|   |-- data_handling/
|   |   |-- preprocessing/              # Cohort harmonisation and feature preparation
|   |   |-- integration/                # Clinical-metagenome-secretome integration
|   |   `-- visualization/              # Modality-specific and integrated EDA
|   `-- scripts/
|       |-- build-tables/                # Source-table standardisation
|       |-- data/                        # Splits, histories, and training-table builders
|       |-- modelling/                   # Classical and TabPFN training pipelines
|       `-- inference/                   # Aggregation and interpretability utilities
`-- results/
    `-- Analysis-Notebooks/
        `-- final-analyses.ipynb         # Final cross-phase analysis logic
```
Folder and script naming (e.g., setup-A through setup-E) reflects the experimental configurations explored during the thesis and predates a consistent naming scheme. The repository is being consolidated as the work is extended toward publication.

### Suggested Code Walk-Through

1. **Source-table construction:** start with
   [`src/scripts/build-tables/`](src/scripts/build-tables/) to see how cohort
   workbooks and molecular matrices are normalised into modality-specific
   tables.
2. **Cohort harmonisation and QC:** inspect
   [`src/data_handling/preprocessing/`](src/data_handling/preprocessing/) and
   [`src/analysis/`](src/analysis/) for visit alignment, target support,
   overlap, batch, and depth checks.
3. **Multimodal EDA:** the notebooks in
   [`src/data_handling/visualization/`](src/data_handling/visualization/)
   cover clinical trajectories, metagenomic diversity and composition,
   secretomic distributions, and integrated associations.
4. **Feature and transition construction:** the scripts in
   [`src/scripts/data/`](src/scripts/data/) build the master index,
   patient-level split maps, current-to-next-visit targets, raw/full/L2C
   histories, descriptor tables, latent-factor spines, and TabPFN inputs.
5. **Model training:** [`src/scripts/modelling/`](src/scripts/modelling/)
   contains the shared regression framework, setup-specific classical runs,
   latent-feature runs, TabPFN training, and model diagnostics.
6. **Inference and interpretation:**
   [`src/scripts/inference/`](src/scripts/inference/) contains result
   consolidation and TabPFN SHAP utilities.
7. **Cross-phase synthesis:**
   [`results/Analysis-Notebooks/final-analyses.ipynb`](results/Analysis-Notebooks/final-analyses.ipynb)
   records the final selection and comparison logic. Raw inputs and generated
   result tables referenced by this notebook are intentionally absent.

The historical `Setup-*` names are preserved in filenames and path defaults so
that the public code remains traceable to the submitted thesis implementation.
They should be read using the phase mapping above.

## Environment

The original environment can be inspected or recreated with:

```bash
conda env create -f environment.full.yml
conda activate cftr-thesis
```

Alternatively, the Python dependencies are listed in:

```bash
pip install -r requirements.pip.txt
```

Some components, especially TabPFN fine-tuning and large permutation runs,
require substantial memory and GPU/HPC resources. Environment creation alone
does not make the study reproducible because the restricted inputs and
generated intermediate tables are not included.

## Methodological Limitations

- The effective sample size is the number of patients, not the number of rows.
- Outcome support and follow-up depth differ by target and age cohort.
- Secretomic measurements are unavailable in the youngest cohort.
- Respiratory sample type changes across cohorts and treatment visits.
- Site, cohort, age, and modality availability are partially confounded.
- Raw longitudinal omics histories are high-dimensional relative to patient
  support.
- External splits test combined site/cohort shifts and are directionally
  asymmetric.
- SHAP and feature-reliance analyses explain model behaviour, not biological
  causality.

## Publication, Citation, and Reuse

This work is currently unpublished and is being expanded toward publication.
Until an approved publication and licensing decision are available:

- the repository is **not open source**;
- no licence is granted to use, reproduce, redistribute, modify, train on, or
  create derivative work from the code;
- viewing the repository for assessment, portfolio review, and potential
  collaboration is permitted;
- any other use requires prior written permission from Shreya Ghosh and may
  also require approval from the collaborating institutions or data owners.

For research collaboration or permission enquiries, please contact the
repository author through GitHub.

## Acknowledgements

This project was possible through the clinical, laboratory, metagenomic, and
computational contributions of the DigiStrucMed and MHH collaborators, the
participating clinical centres in Hannover, Giessen, and Heidelberg, and the
patients and families whose data supported the research.
