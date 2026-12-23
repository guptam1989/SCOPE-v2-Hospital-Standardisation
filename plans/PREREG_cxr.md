# Pre-registration: many-site confirmatory chest radiograph evaluation of the revised SCOPE layer

Written 2026-12-19, before any chest radiograph was downloaded, embedded or scored. Before this date only Kaggle search listings (titles and archive sizes) were read. Label and file-list metadata are read after this date only to build the sample. The layer is the one frozen in DESIGN_scope_revision.md and code/scope_rev.py and used unchanged for the glaucoma test (PREREG_glaucoma.md). Nothing below may be changed after the first result is seen. Any deviation will be reported as such in the paper.

## Purpose
The glaucoma and CT evaluations showed gains that are significant when the studied hospitals are held fixed, but not when the hospitals are treated as a sample (site-level random effects, audit v6). This test asks whether the gain of the revised layer over ERM generalises over sites. For that reason, the primary endpoint is the site-level one.

## Task and sites
- **Task:** normal versus abnormal frontal chest radiograph. Each source's own reference standard defines the labels, as listed below.
- **Sites:** one site per public source (11 candidate sources). Each source is fetched with the fixed Kaggle mirror named below. Only the sampled images are fetched, file by file, or the whole archive when it is below 1 GB. All images stay in job-local temporary storage and are deleted at the end of the job.

| Site | Kaggle mirror | Normal | Abnormal |
|---|---|---|---|
| NIH ChestX-ray14 (USA) | nih-chest-xrays/data | Finding Labels = No Finding | any other finding |
| CheXpert (USA) | ashery/chexpert | No Finding = 1 | any of the 13 findings other than No Finding and Support Devices = 1. Rows with neither are excluded. |
| Indiana University (USA) | raddar/chest-xrays-indiana-university | Problems = normal | any other entry |
| PadChest (Spain) | raddar/padchest-chest-xrays-sample | labels = [normal] only | any other label set. Empty or "exclude" labels are excluded. |
| VinDr-CXR (Vietnam) | xhlulu/vinbigdata | every reader row = No finding | any finding by any reader |
| SIIM-FISABIO-RSNA COVID-19 | xhlulu/siim-covid19-resized-to-512px-jpg | Negative for Pneumonia | typical, indeterminate or atypical appearance |
| Shenzhen (China) | kmader/pulmonary-chest-xray-abnormalities | file suffix _0 | file suffix _1 (tuberculosis) |
| Montgomery (USA) | kmader/pulmonary-chest-xray-abnormalities | file suffix _0 | file suffix _1 (tuberculosis) |
| TBX11K (China) | vbookshelf/tbx11k-simplified | healthy | sick but not TB, or TB |
| JSRT (Japan) | raddar/nodules-in-chest-xrays-jsrt | non-nodule | nodule |
| Guangzhou paediatric (China) | paultimothymooney/chest-xray-pneumonia | NORMAL | PNEUMONIA |

- **Views:** frontal only (PA or AP) where the view is recorded.
- **Patients:** where a patient identifier exists, one image per patient is kept. It is the first image in file order after sorting.
- **Unavailable sources:** a source is dropped if its mirror or its label file cannot be obtained by the fixed means above. Every drop is reported with its reason. No substitute source is added.

## Sampling and eligibility
- **Sampling:** at most 600 images per source, drawn at the source's natural prevalence after shuffling with seed 0. This is the same rule as the glaucoma test.
- **Eligible test sites:** every source with at least 30 normal and 30 abnormal sampled images. Other sources are used for training only.
- **Unit of analysis:** the image, which is one per patient where identifiers exist.

## Layer
The revised SCOPE layer is used unchanged.
- **Phase 1:** no colour or intensity transform. Grey-scale images are replicated to three channels, reduced to at most 1024 px, then resized to 448 px.
- **Phase 2:** MedSigLIP-448 and BiomedCLIP.
- **Phases 3-4:** gate m = 5, C = 0.05, cell-balanced weights, and training-only leave-one-hospital-out expert weights with floor 0.02 (`scope_rev`).

## Primary endpoint (site level)
The primary quantity is the per-site difference in AUC between `scope_rev` and `erm_rev` (ERM on the same experts with equal weights), computed under leave-one-site-out evaluation for every eligible test site. These per-site differences are pooled by a Hartung-Knapp random-effects model. Per-site variances come from 2000 bootstrap resamples of images within the site. The test is two-sided at alpha = 0.05.

**Hypothesis H1:** the pooled site-level difference is > 0.

## Secondary endpoints
- Wilcoxon signed-rank test over sites, and the number of sites with a positive difference.
- Mean leave-one-site-out difference with the paired image-level bootstrap (B = 2000), as in the glaucoma test.
- Per-site differences, Holm-corrected.
- `scope_rev` minus `erm_rev_w`, which isolates per-hospital standardisation.
- Balanced accuracy at the default threshold, and after five-label calibration (k = 5, 50 draws), for `scope_rev` against `erm_rev`.
- Controlled confounding at rho = 0.95 and 1, 3 draws, over at most 30 ordered triples of eligible sites. The triples are drawn with seed 0 when there are more than 30.

## Known limitation, declared in advance
MedSigLIP was pre-trained on public chest radiograph collections that may include some of these sources. This affects `scope_rev` and the ERM reference equally, because both use the same frozen features.

## Reporting
All endpoints are reported in the main text whatever their direction.

## Amendment 1 (2026-12-19, before any image was fetched or embedded)
These changes concern only how the data are accessed and one wording error. They were made after the Kaggle API rate-limited the file listings and before any image was seen.
1. **Archive size:** mirrors below 4.5 GB (PadChest sample, VinDr, SIIM, Shenzhen/Montgomery, TBX11K, JSRT, Guangzhou) are downloaded whole to job-local temporary storage and deleted after the sampled images are resized. NIH, CheXpert and Indiana are fetched file by file. Only the sampled images, resized to 448 px, are kept until embedding. They are kept in node-local temporary storage and deleted after embedding.
2. **CheXpert wording:** CheXpert has 12 findings besides No Finding and Support Devices, not 13. The abnormal rule uses those 12.
3. **Patient identifiers:** identifiers are used for NIH, CheXpert, Indiana, PadChest and SIIM (study). Shenzhen, Montgomery, TBX11K, JSRT, VinDr and Guangzhou have no consistent patient identifier in the mirror. They are treated as in the glaucoma test, one image per file.

## Access outcome (recorded 2026-12-19, before any image was embedded)
This section applies the rules above. It does not change them.
- **VinDr dropped:** the fixed mirror (xhlulu/vinbigdata) contains only image sizes (train_meta.csv) and no findings.
- **SIIM dropped:** the fixed mirror contains no study-level label file.
- **PadChest training only:** the fixed mirror is a 24-image sample, of which 16 are frontal (10 abnormal, 6 normal). This is below the 30-per-class eligibility rule.
- **Stored:**

| Source | Images | Normal | Abnormal |
|---|---|---|---|
| Shenzhen | 600 | 297 | 303 |
| Montgomery | 138 | 80 | 58 |
| TBX11K | 600 | 265 | 335 |
| JSRT | 247 | 93 | 154 |
| Guangzhou | 600 | 147 | 453 |

- NIH, CheXpert and Indiana are still being fetched file by file.
