# 01. Problem Formulation (Task 1)

Course: DS311 Data Mining, NUST SEECS, BSDS-02 Fall 2026 (Dr. Rabia Irfan). Lab Project / CEA, CLO 4.
Dataset: **CrisisMMD v2.0** (Alam, Ofli, Imran, ICWSM 2018), CC BY-NC-SA 4.0.
Decision IDs (D01...) refer to `DECISIONS.md`.

> Status: real counts are marked `[REAL: ...]` and are filled in from the audit (Chunk 2) once the annotation files are processed. Everything else is final.

## 1. Mining objective (answers: "what are we mining?")

**Primary objective:** supervised **humanitarian category classification** of a tweet-image pair into one of 8 classes (D01).
**Central research question:** does combining tweet text and image give a *meaningful* advantage over either modality alone, and is the extra cost and complexity justified?

Phase 1 (this repository, Person 1) answers the unimodal half: how well does text alone do, how well does image alone do, and at what feature dimension and compute cost. Phase 2 (Person 2) adds fusion, missing-modality tests, complexity analysis and the engineering decision.

The same objective, same labels, same official splits (D03) and same metrics (D08) are used in every configuration (text only, image only, fused). If the target or splits changed between configurations the comparison would be invalid, so they are fixed once, here.

## 2. Why humanitarian classification

- It is a genuine data-mining task (classification on noisy, imbalanced, user-generated data), not a toy label.
- The label is defined at **pair level** and depends on both modalities: some tweets are informative only through their words, some only through the photo, some need both. That makes it a fair test of the unimodal-versus-multimodal question.
- It has a real consumer: disaster-response organisations need to route incoming posts to the right team quickly.
- It is imbalanced (a few classes dominate), which forces the correct choice of metric (macro-F1) and class-weighting (D08, D14).

**Secondary objective (extra, D15 / Chunk 8):** *informative vs not informative* (binary), run through the identical pipeline. It is reported separately and never mixed into the primary comparison.

## 3. Modalities and what each carries

| | Modality 1: Text | Modality 2: Image |
|---|---|---|
| Raw form | Tweet string (short, noisy, URLs, @mentions, hashtags, emoji, RT markers) | JPEG attached to the tweet (varied sizes, aspect ratios, possible screenshots, memes, text overlays) |
| What it carries well | Explicit meaning: "need blood donors", "roads closed", "missing: John", donation links | Visual evidence: flooded streets, collapsed buildings, damaged vehicles, people, scale of damage |
| What it carries badly | Ambiguity, sarcasm, very short text, no context | Abstract needs (donation appeals, missing-person notices) that are often not visible |
| Primary features (D04, D05) | `all-mpnet-base-v2`, 768-d, L2-normalised | CLIP ViT-B/32 image encoder, 512-d, L2-normalised |
| Ablation features (D06) | TF-IDF word 1-2 grams, up to 20,000 dims, fit on train only | ResNet-50 ImageNet, 2048-d |
| Typical cost | Cheap (CPU friendly) | Expensive (image download, decode, CNN/ViT forward pass; GPU preferred) |

Alignment rule (D02): the unit of analysis is the **tweet-image pair**, keyed `pair_key = {tweet_id}_{image_id}`. A tweet with several images yields several pairs, each with its own label. Row alignment across modalities is guaranteed by one master table and `features/index.csv`.

## 4. Target variable and classes

Target: `label` from the Hugging Face config `humanitarian` (official `train`, `dev`, `test`). All 8 classes are kept; none are silently merged (D01). A merged-class view may be added later as a clearly labelled extra.

| Class | Meaning (annotation guideline paraphrase) |
|---|---|
| `affected_individuals` | People directly affected by the disaster (displaced, stranded, evacuated, in need). |
| `infrastructure_and_utility_damage` | Damage to roads, bridges, buildings, power, water, telecom. |
| `injured_or_dead_people` | Reports or pictures of injured or dead people. |
| `missing_or_found_people` | Missing-person appeals or reports of people found. |
| `rescue_volunteering_or_donation_effort` | Rescue operations, volunteering, donation drives and fundraising. |
| `vehicle_damage` | Damaged or submerged vehicles. |
| `other_relevant_information` | Relevant to the disaster but fits none of the categories above. |
| `not_humanitarian` | Not useful for humanitarian aid (unrelated, commentary, not informative). |

Label names and index order shown above match the **published Hugging Face dataset-card metadata**. The loader must verify the actual `Dataset.features["label"].names` mapping in checkpoint 2B; any mismatch is logged as a new decision. Class counts per split: `[REAL: see docs/02_dataset_audit.md]`.

## 5. Intended outcome: disaster-response triage

During a disaster, thousands of posts arrive per hour. The intended outcome of the mining result is an **automatic triage**: assign each incoming tweet to the responder-relevant category (medical, search and rescue, logistics/donations, infrastructure) so humans read the right queue first.

Practical consequences that shape the evaluation:
- Image processing is **costly or unavailable** at scale (bandwidth, GPU, broken links). So the key question is whether text alone is "good enough", and what the image adds for the extra cost. This is why we record feature dimension and **execution time**, including CPU time per sample (D10).
- Rare but critical classes (injured or dead, missing or found) matter more than the majority class. Accuracy would hide failure on them, so macro-F1 is primary.

## 6. Success criteria

- **Primary metric: macro-F1** on the official test split (equal weight per class, robust to imbalance), reported with a **bootstrap 95% CI** (1000 resamples, D08).
- Supporting: accuracy, weighted-F1, per-class precision/recall/F1, confusion matrices, per-event macro-F1 (D17).
- Cost columns: feature dimension, extraction time, fit time, predict time, CPU ms per sample.
- A modality is "better" only if its macro-F1 CI does not overlap the other's or the difference holds across the 5 MLP seeds. Differences inside the CI are reported as "no clear difference".
- Phase 1 is successful when: both feature sets are validated and aligned, both unimodal baselines are trained with identical protocol, and results plus costs are recorded in one table Person 2 can extend.

## 7. Evaluation design

- **Splits:** official `train`/`dev`/`test` used untouched (D03). Hyperparameters and model selection use **dev only**; test is scored once (D09).
- **Same classifier families** on both modalities: Logistic Regression (class-balanced, C grid on dev) and a small MLP (5 seeds) (D07).
- **Same preprocessing rules:** scalers or vocabularies fit on train only.
- **Same rows:** a pair with an unreadable image is dropped from every configuration (D05), so differences cannot come from different data.
- **Leakage audit:** duplicates and near-duplicates across splits (tweet id, normalised text, image hash) are measured and a dedup-sensitivity evaluation is reported as an extra (D03).
- **Out-of-fold probabilities** (5-fold on train), dev and test probabilities are saved so Person 2 can do late fusion and stacking without leakage (D08).

## 8. Scope

In scope: `humanitarian` (primary) and `informative` (secondary) tasks; text and image modalities; frozen pretrained encoders plus classical classifiers.
Out of scope:
- The `damage` config (image-only damage severity). It has no text modality, so it cannot support a text-versus-image-versus-fusion comparison.
- Fine-tuning large encoders end to end (not feasible in the time and compute budget, and not needed to answer the research question).
- Deployment and real-time streaming.

## 9. Assumptions and risks

| Assumption / risk | Impact | Handling |
|---|---|---|
| Official labels are correct and consistent | Label noise caps achievable macro-F1 | Audit label consistency for duplicate text/images (Chunk 2). |
| Heavy class imbalance | Accuracy misleading, rare classes ignored | Macro-F1, class weights (D14), per-class report. |
| Retweets and near-duplicate images across splits | Optimistic test score | Leakage audit and dedup-sensitivity evaluation (D03). |
| Some images missing or corrupt | Misaligned or unequal data | Drop from all configs, log count (D05). |
| Dataset not in the course's suggested pool | Might not be accepted | Needs instructor approval before implementation (user action). |
| Frozen encoders may underfit domain slang | Lower scores than fine-tuning | Acknowledged limitation; TF-IDF ablation shows the effect. |
| Sandbox has no HF access or GPU | Cannot extract neural features locally | One Colab "run all" notebook extracts and pushes features (D13). |

## 10. Ethical and licensing notes

- **Licence:** CC BY-NC-SA 4.0. Use is **non-commercial**, requires attribution, and derived data must carry the same licence. Citation: Alam, Ofli, Imran, "CrisisMMD: Multimodal Twitter Datasets from Natural Disasters", ICWSM 2018. (See `LICENSE_NOTE.md`.)
- **Sensitive content:** images may show injured or dead people. They are used only for model input; no raw images are committed to the repository (D12), and none are shown in reports unless needed and anonymised.
- **Privacy:** the data are public tweets, but we do not try to identify users. Only tweet/image ids, not usernames, appear in outputs. Error-analysis examples show text only, with @mentions already stripped.
- **Fairness and misuse:** a triage model can miss urgent cases (false negatives for injured/missing people). It should support, not replace, human responders. Per-class recall is therefore reported, not only the average.
- **Reproducibility:** fixed seeds (D11), recorded hardware and versions, manifest with SHA-256 for every feature file (D12).

---

## Problem card (read aloud in the demo, about 60 seconds)

**Problem.** After a disaster, responders are flooded with tweets that often carry a photo. We want to automatically sort each tweet-image pair into one of 8 humanitarian categories, such as injured people, infrastructure damage, or rescue and donation efforts, so the right team sees it first.

**Data.** CrisisMMD v2.0: real tweets from 7 disasters (California wildfires, Hurricanes Harvey, Irma and Maria, Iraq-Iran and Mexico earthquakes, Sri Lanka floods), each with its image, with official train, dev and test splits.

**Two modalities.** Text carries explicit meaning; the image carries visual evidence. Text is cheap to process; images are expensive.

**Target.** The 8-class humanitarian label, kept identical for text-only, image-only and combined models.

**Question.** Does adding the image give a meaningful gain over text alone, and is the extra cost worth it?

**How we judge it.** Macro-F1 with a 95% confidence interval, because classes are imbalanced, plus feature size and run time.

**What I built (Phase 1).** Cleaned and aligned both modalities, validated the features, and trained identical text-only and image-only baselines with all probabilities saved for my teammate's fusion work.

**Caveats.** Non-commercial licence, sensitive images, possible duplicate tweets across splits (audited), and a model that should assist humans, not replace them.
