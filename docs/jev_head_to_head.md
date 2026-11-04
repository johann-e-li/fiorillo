# Jev head-to-head
Study: ed-decision-model (open medical typed-decision encoder built on Laya)   Prepared: 28 September 2026; results 29 September 2026
Sources: docs/prompt_session6.md (step 0); TypeSafe's Master Customer Agreement (https://typesafe.ai/legal/mca, effective 23 September 2026), Acceptable Use Policy (https://typesafe.ai/legal/acceptable-use-policy, updated 23 September 2026), Privacy Policy (https://typesafe.ai/legal/privacy-policy, updated 19 November 2025) and Data Processing Agreement (https://typesafe.ai/legal/data-processing, updated 24 April 2026); https://docs.typesafe.ai/api.md; https://docs.typesafe.ai/models.md; https://docs.typesafe.ai/model-jaggedness/jev-1.13.md (reviewed 17 September 2026); https://github.com/pubmedqa/pubmedqa; https://archive.ics.uci.edu/dataset/296; Strack et al. 2014 (https://doi.org/10.1155/2014/781670); all read 28 September 2026; for the results (29 September 2026): results/jev_head_to_head/ (comparison.json, reported_zeros.json, timing_fiorillo.json, jev_choice.json, testpreds_log.json, cost.json, calls/ and predictions/), results/fiorillo_v0_2/release_candidate.json and git log
Status: complete (steps 0, 5 and 11); nothing here is published unless TypeSafe answers yes in writing (correction 2)

Abbreviations: API is application programming interface; HIPAA is the Health Insurance Portability and Accountability Act; BAA is a business associate agreement; DPA is TypeSafe's Data Processing Agreement; MCA is TypeSafe's Master Customer Agreement; UCI is the University of California, Irvine, Machine Learning Repository; ECE is expected calibration error; CC BY is the Creative Commons Attribution licence; AUROC is the area under the receiver operating characteristic curve; CPU is central processing unit; HTTP is Hypertext Transfer Protocol; SHA-256 is Secure Hash Algorithm 256; UTC is Coordinated Universal Time; ms is milliseconds and s seconds.

## TypeSafe's terms and API (read 28 September 2026)

| Point | What the terms say |
|---|---|
| 1. Benchmarking, publishing evaluation results or naming the service | Silent. The MCA, the Acceptable Use Policy, the Privacy Policy and the DPA say nothing about benchmarks, evaluation, comparison or publishing results. |
| 2. Research or academic use | Silent in all four. |
| 3. Using outputs to build, train or compare with competing models | MCA section 2.3(b): the customer may not use the Services or their outputs for model distillation, to train a model to imitate their outputs, or to "develop (or to facilitate the development of) a similar or competing product or service". Fiorillo is a similar product. Using Jev's outputs only to measure Jev (the plan's Jev rule 3) is neither distillation nor imitation training; the text does not say whether measuring Jev against Fiorillo counts as facilitating Fiorillo's development. MCA section 4.2: TypeSafe claims no ownership of inputs, disclaims ownership of outputs and assigns any rights in them to the customer. |
| 4. How long request content is kept, and training on it | MCA section 4.1: no training on customer data without the customer's prior consent; section 10.3: TypeSafe need not keep customer data and may delete it at any time. Privacy Policy: no training or fine-tuning on inputs; inputs are disclosed only to TypeSafe's service providers; how long they are kept is not stated. DPA (part of the agreement for every customer): personal data kept as long as the processing needs; sub-processors listed at https://trust.typesafe.ai/subprocessors. |
| 5. Health information, HIPAA and BAAs | Silent in all four; the DPA's Schedule I lists the sensitive data transferred as not applicable. |
| 6. Model versions, pinning and retirement | The models page lists one version, jev-1.13.0, which jev-latest and jev-preview point to; a request can name jev-1.13.0. No page says how long a version is kept or how versions are retired. |
| 7. Known issues of Jev 1.13 | Instructions read literally; unreliable with numbers and counts (the readmission state is mostly counts); dates read as text; accuracy falls with large irrelevant state; content in the state written to mislead can steer answers; confusion when instructions and criteria conflict; the probability of a yes-or-no answer and one minus that of its negation may not match; not trained to generate text. |

The API as documented on 28 September 2026 matches the plan's FIXED INPUTS: POST https://api.typesafe.ai/v1/systemone with a bearer key; a request carries model, state and named questions of type choice, score or noul; a choice or score answer carries probabilities and confidence; the response carries the model and usage; errors 401, 422, 429 and 529.

Checked again on 29 September 2026, at my request, after the first pilot was refused with HTTP 401: TypeSafe's agent skill (https://github.com/typesafe-ai/skills, skills/typesafe-ai/SKILL.md, MIT licence, read directly rather than installed) sends integrators to the live documentation as the source of truth, and the live API page (https://docs.typesafe.ai/api.md) still gives the same endpoint, the header `Authorization: Bearer <API_KEY>`, the same request and answer shapes, and 401 as "missing or invalid API key". Keys are made on TypeSafe's console (https://console.typesafe.ai/keys). The client already sends exactly that header, so a 401 means the stored key; jev_run.py now also drops spaces or line breaks pasted around the key.

## Licences of the data sent (read at the source, 28 September 2026)

- PubMedQA: MIT licence (https://github.com/pubmedqa/pubmedqa); nothing there restricts commercial use.
- UCI Diabetes 130-US Hospitals for Years 1999-2008: CC BY 4.0 (the UCI dataset page). The page says the data contain sensitive information (age, sex and race) and does not itself say they are de-identified. The dataset's introductory paper (Strack et al., BioMed Research International 2014, sections 2.1 and 2.5) states that all data were de-identified in compliance with HIPAA before being provided to the investigators and that the dataset contains no personally identifiable information. Race is not in the states sent to Jev: session 4's records keep it outside the state, for subgroup analysis only.

## Method (fixed in docs/prompt_session6.md before any Jev call)

- Model: jev-1.13.0, pinned; a response naming another model stops the run.
- Records sent: session 4's records, unchanged (their SHA-256 values are checked against results/public_v0/checksums.json before every stage): the 150 PubMedQA validation items marked calibrate and the 500 test items; the 6,997 readmission validation records and the 6,998 test records. Each record's state is sent as the JSON object stored in the record, the same state v0.1 reads. Race is not in any state.
- One question per request: each request asks one named question (its qid) about one record's state.
- Wordings (src/configs/jev_questions_session6.yaml): base is the question bank's entry, the question v0.1 was trained and tested on; w1 and w2 are the two variants fixed in the plan. Every wording keeps the bank's type and option order.
- Reading answers: a choice answer's probabilities by option name; a score answer's by level, after checking that the legend lists the wording's criteria in order. Jev reports each probability to two decimals, so the probabilities must sum to 1 within 0.005 per option and are then renormalized, and a reported 0 is read as 0.0025 before a second renormalization (correction 3 in docs/prompt_session6.md, after the pilot of 29 September 2026; the values as reported are kept and their effect is shown in reported_zeros.json); any other answer stops the run.
- Wording rule (after the validation stage): for each question, the wording with the lowest out-of-fold log loss with a temperature (calibration_family_cv.py's temperature family, 5 folds, 20 repeats, seed 20260927) on the validation items used for the temperature; an exact tie goes to base, then w1. The rule takes Jev's best wording, so any error in it favors Jev.
- Temperature: one per question, fitted on those validation items; decision weights for readmission fitted on the calibrated validation predictions, as in session 4's correction 3.
- Test: made once, after results/jev_head_to_head/jev_choice.json is written and committed; the test stage records that file's SHA-256 and its own start time in testpreds_log.json.
- Systems: jev (the chosen wording with its temperature), jev-raw (without it) and, when base is not chosen, jev_base and jev_base-raw (the sensitivity analysis).
- Comparisons (src/eval/compare_jev.py): J1, v0.1 minus Jev; J2, the v0.2 candidate minus Jev; J3, Jev against the prior, LightGBM and Laya not fine-tuned; J4, cost and speed (descriptive); subgroups for readmission. Session 4's metrics, 1,000 paired bootstrap resamples, seed 20260927. A difference whose interval includes zero is reported as no difference detected.
- Limits: at most 10 requests a second and 8 in flight; 429 and 529 retried with backoff (6 tries from 2 seconds); 401 and 422 stop at once; other failures retried 3 times; 20 failures in a row stop the run; the run stops before any request that would take the spend past $5.

The three wordings as sent, character for character (src/configs/jev_questions_session6.yaml). Step 5 asked for them here; this table was added on 29 September 2026, when the method section was found to name the file without giving them. Choice criteria are listed as option: description, score levels in order.

| Question | Wording | Type | Instructions | Criteria |
|---|---|---|---|---|
| pubmedqa_answer | base | choice | Based only on this abstract, what is the answer to the research question? | yes: the reported results support yes; no: the reported results support no; maybe: the reported results are inconclusive |
| pubmedqa_answer | w1 | choice | Read the research question and the results reported in this abstract. Using only those results, answer the research question with yes, no or maybe. | yes: the reported results answer the research question with yes; no: the reported results answer the research question with no; maybe: the reported results are mixed or inconclusive, so they do not settle the research question |
| pubmedqa_answer | w2 | choice | Answer the research question in `question` using only the abstract text in `contexts`. | yes: yes; no: no; maybe: maybe |
| readmit_window | base | score | How soon after this hospital discharge is the patient readmitted? | no readmission after this discharge; readmitted more than 30 days after this discharge; readmitted within 30 days of this discharge |
| readmit_window | w1 | score | This record describes one hospital stay of a patient with diabetes, from admission to discharge. After this discharge, is the patient readmitted to a hospital, and if so, how soon? | not readmitted after this discharge; readmitted more than 30 days after this discharge; readmitted within 30 days of this discharge |
| readmit_window | w2 | score | Predict this patient's next hospital readmission after this discharge. | no readmission; readmission more than 30 days after discharge; readmission within 30 days of discharge |

## How each stage is run

1. Once: add the TypeSafe key to the Mac's Keychain with `security add-generic-password -a "$USER" -s eddm-typesafe -w` (it asks for the key and does not show it).
2. `bash scripts/run_jev_macos.sh pilot` (40 requests). Claude reads cost.json and stops the session if the projection is above $5.
3. `bash scripts/run_jev_macos.sh validation` (21,441 requests, 40 of them already answered by the pilot; about 36 minutes). Claude then runs `jev_run.py choose` and commits jev_choice.json.
4. `bash scripts/run_jev_macos.sh test` (7,498 or 14,996 requests). Claude then runs `jev_run.py predictions`, the Fiorillo timing (step 10) and compare_jev.py (step 11).

Estimated cost from the characters sent (derived, at 0.25 tokens a character before the pilot measures it): about $0.22 for the validation stage and at most $0.17 for the test stage.

## Step 0 outcome

Nothing in the terms forbids publishing benchmark results or sending the records in decision 1. MCA section 2.3(b) bars using the Services or their outputs to develop, or to facilitate the development of, a similar or competing product, and the text does not settle whether a head-to-head with Fiorillo falls under it. Under step 0 this was reported to me before step 1, at about 21:12 UTC on 28 September 2026; steps 1 onward waited for my decision. I decided at 17:32 Eastern (21:32 UTC) on 28 September 2026 to go ahead with steps 1 to 11 and to ask TypeSafe by email whether the benchmark and its publication are permitted; until TypeSafe answers yes in writing, nothing from this session is published and this repository stays private (correction 2).

## Results (test split)

Written on 29 September 2026 from results/jev_head_to_head/comparison.json, which src/eval/compare_jev.py wrote at about 02:18 UTC, with reported_zeros.json, timing_fiorillo.json, jev_choice.json, testpreds_log.json, cost.json, the calls files and the prediction files in the same folder, and v0.1's and the v0.2 candidate's PubMedQA test predictions (results/public_v0/predictions/ and results/fiorillo_v0_2/predictions/). Every number in this section is listed with its source in docs/jev_head_to_head_figure_check.md. Nothing in this section is published unless TypeSafe answers yes in writing (correction 2).

Known contamination: Jev's training data are not published; PubMedQA (2019) and the UCI data (2014) are public and may be in them, which would favor Jev; Laya's and ModernBERT's pretraining text may include PubMed pages; the notes of sessions 4 and 5 stand.

### The test stage

- Jev's test predictions were made once. The test stage began at 01:42:56 UTC on 29 September 2026 (testpreds_log.json), after jev_choice.json was committed at 01:32:01 UTC (commit 1456edc); the SHA-256 that testpreds_log.json records for jev_choice.json (1874eedd…) is the committed file's. All 14,496 test requests (500 PubMedQA items on base; 6,998 readmission encounters on w1 and again on base) returned HTTP 200 from jev-1.13.0, between 01:42:56 and 02:07:06 UTC (the calls files). The section How each stage is run gave the test stage 7,498 or 14,996 requests; that was incomplete, because each question's second wording is sent only when base is not chosen, and with one question on base and the other not, the count is 14,496.
- Other figures written in the method section before the runs: the pilot answered 30 of its 40 requests before correction 3, and the other 10 were sent by the validation stage; the estimate made before the pilot, at 0.25 tokens a character (about $0.22 for the validation stage and at most $0.17 for the test stage), was below the spend ($0.5571 for the pilot and validation stages together and $0.3816 for the test stage, cost.json); the pilot measured 0.4566 tokens a character.
- Chosen on validation (jev_choice.json): for PubMedQA the question bank's wording (base), temperature 2.1055; for readmission w1, temperature 4.2698, decision weights 1.0000, 2.8284 and 2.0000. Jev on base for readmission (jev_base) uses base's own temperature, 3.6831, and its own decision weights (1.0000, 2.8284 and 1.8340).
- Every Jev prediction file has a row for every test record (500 for PubMedQA, 6,998 for readmission), and compare_jev.py, which stops on a missing row or on a label that differs from the records, ran to the end.
- Two prediction files are missing by design, not NOT BUILT: jev_base and jev_base-raw for PubMedQA, which comparison.json lists once for each PubMedQA evaluation (four entries). Base was chosen for PubMedQA, so jev is Jev on base there and the test stage sent no second wording. comparison.json lists nothing as not built.
- The v0.2 candidate is s5_final_fresh_head (results/fiorillo_v0_2/release_candidate.json). It was not released: session 5's criterion 4 was not met (docs/closeout_session5.md).

### How to read the tables

- A cell gives the estimate and its 95 percent interval, rounded to four decimals from comparison.json, which keeps six. Intervals come from 1,000 bootstrap resamples of test rows (seed 20260927, percentile method); a difference, always "system minus reference", uses the same resamples for both (paired).
- Lower is better for log loss, Brier score and ECE. Higher is better for accuracy, macro-F1 (with or without decision weights), quadratic weighted kappa and AUROC. The calibration intercept is best at 0 and the slope at 1, so differences in these two are not ranked.
- A difference whose interval includes zero is read as no difference detected, never as equivalence.
- Resampling inflates ECE, so an ECE interval can lie above its estimate: v0.1's ECE on pubmedqa_answer is 0.0276, with an interval of 0.0301 to 0.0818.
- Decision weights (readmission, macro-F1 with decision weights) are fitted on each system's validation predictions and held fixed in the resamples, so those intervals leave out the uncertainty of choosing the weights. For jev-raw the fitted weight of the third level is 16.0000, the top of the grid session 4 fixed, so its macro-F1 with decision weights may be held down by the grid.
- pubmedqa_answer: the 500 official PubMedQA test items, three answers (yes, no, maybe). pubmedqa_yes_no: the 445 of them labeled yes or no, with each system's three-answer probabilities renormalized over yes and no. readmit_window: 6,998 test encounters, three levels (not readmitted; readmitted after more than 30 days; within 30 days); the 30-day metrics use the probability of the third level.

### Systems

| Name in the files | What it is |
|---|---|
| `jev`, `jev-raw` | Jev (jev-1.13.0), zero-shot, one question per request, on the chosen wording, with and without its temperature; both with correction 3's reading of reported zeros |
| `jev_base`, `jev_base-raw` | Jev on the question bank's wording, readmission only (sensitivity analysis) |
| `arm_laya`, `arm_laya-raw` | Fiorillo v0.1 (session 4, run 3; the released model), with and without its temperatures |
| `s5_final_fresh_head`, `s5_final_fresh_head-raw` | the v0.2 candidate (session 5; not released), with and without its temperatures |
| `laya_zeroshot`, `laya_zeroshot-raw` | Laya not fine-tuned (session 4), with and without a temperature fitted on validation |
| `lightgbm` | session 4's LightGBM on the readmission records (readmission only) |
| `prior` | the label frequencies of the training split |

### What the comparisons show

- PubMedQA, three answers (J1). Jev with its temperature had a lower log loss than v0.1, 0.5807 against 0.7428: v0.1 minus Jev 0.1621 (0.1030 to 0.2230). Its Brier score was lower, and its accuracy (0.7760 against 0.7140) and macro-F1 (0.6032 against 0.5005) were higher. For ECE no difference was detected: -0.0191 (-0.0392 to 0.0283), which excludes v0.1's ECE being more than 0.0283 above Jev's or more than 0.0392 below it.
- Jev gave maybe as its top answer for 36 of the 500 items and was right on 6 of the 55 maybe items; v0.1 and the v0.2 candidate never did (0 and 0 of 500 items). Jev's F1 on the maybe answer is 0.1319 against v0.1's 0.0000, which accounts for 0.0440 of the 0.1027 difference in macro-F1; the rest comes from the yes and no answers (all derived from the three prediction files).
- PubMedQA, yes-or-no items (J1). Jev's accuracy was 0.9101 against v0.1's 0.8022, and its log loss 0.2534 against 0.4412: v0.1 minus Jev 0.1878 (0.1305 to 0.2371). For ECE no difference was detected (-0.0022, -0.0261 to 0.0410), which excludes v0.1's ECE being more than 0.0410 above Jev's or more than 0.0261 below it.
- Without its temperature (jev-raw: Jev's probabilities without the temperature, with correction 3's reading of reported zeros; Table 10), Jev's three-answer log loss was 0.7757, and against v0.1 no difference was detected (-0.0329, -0.1445 to 0.0787), an interval that excludes an advantage larger than 0.1445 for v0.1 or larger than 0.0787 for Jev. Raw Jev's Brier score was still lower (v0.1 minus raw Jev 0.0675, 0.0212 to 0.1116), and v0.1's ECE was lower (0.0276 against 0.1444). On the yes-or-no items raw Jev's log loss was still lower than v0.1's (0.3225 against 0.4412; v0.1 minus raw Jev 0.1187, 0.0151 to 0.2118). A temperature does not change the top answer, so accuracy and macro-F1 are the same with and without it.
- Readmission (J1). Jev was worse than v0.1 on all eight ranked metrics. Its log loss was 0.9734 against 0.8524: v0.1 minus Jev -0.1210 (-0.1305 to -0.1109). Its AUROC for readmission within 30 days was 0.5556 against 0.6423 (v0.1 minus Jev 0.0867, 0.0619 to 0.1134). Jev's log loss was also above the prior's, 0.8861 (Jev minus the prior 0.0873, 0.0774 to 0.0961), and LightGBM's, 0.8400.
- Jev's top answer was "not readmitted" for 6,997 of the 6,998 test encounters, with and without its temperature. The other, a readmission within 30 days, was an exact tie between "not readmitted" and "within 30 days" (0.48 each as reported), which the metrics count as "not readmitted" (the first of equal values); so Jev's accuracy, macro-F1 and quadratic weighted kappa equal the prior's (derived from the prediction files). Its probabilities still ranked the encounters a little: AUROC within 30 days 0.5556 (0.5304 to 0.5802), above chance.
- Calibration for readmission within 30 days. Without its temperature, Jev's mean probability of readmission within 30 days was 0.0314; with it, 0.2360; the observed rate was 0.0869 (608 of 6,998 encounters; derived from the prediction files). One temperature flattens all three levels together: it brought Jev's ECE down from 0.3632 to 0.0448, but put readmission within 30 days well above the observed rate (calibration intercept -1.1815, against -0.0957 for v0.1). The same holds in every subgroup (Table 9): Jev's expected rate lies between 0.2321 and 0.2406 in every group, the observed rates between 0.0455 and 0.1204, and every group's observed/expected interval lies below 1 (the highest upper end is 0.5936).
- The v0.2 candidate (J2) gets the same reading as v0.1 on every metric of every evaluation (Table 4; log loss, candidate minus Jev: PubMedQA, three answers, 0.1440, 0.0860 to 0.2071; readmission -0.1192, -0.1283 to -0.1096), except ECE on readmission, where no difference was detected between the candidate and Jev (-0.0107, -0.0277 to 0.0083), an interval that excludes an ECE for the candidate more than 0.0277 below Jev's or more than 0.0083 above it.
- Sensitivity analyses. On readmission, v0.1 was better than Jev on all eight ranked metrics against Jev without its temperature and against Jev on the question bank's wording as well (Tables 5 and 6); so was the candidate, except ECE against Jev on the question bank's wording (no difference detected: -0.0152, -0.0321 to 0.0027). On PubMedQA the only sensitivity analysis is Jev without its temperature, above.
- J3 (Table 7). Jev's log loss was lower than that of Laya not fine-tuned, the other typed-decision model not trained on these questions, on every evaluation (Jev minus Laya -0.4624, -0.3933 and -0.1555), and lower than the prior's on PubMedQA (-0.5785; yes-or-no items -0.4106). Against LightGBM on readmission Jev was worse on all three metrics compared (AUROC within 30 days -0.0912, log loss 0.1334, ECE 0.0382).
- Reported zeros (correction 3). Jev reported 0 for the right answer on 28 of the 500 PubMedQA test items and on 223 of the 6,998 readmission encounters with w1 (1 with base). Read as reported, the log loss without the temperature would be 1.9845 and 2.4859 instead of 0.7757 and 1.7966 (Table 10).
- J4 (descriptive). The session's 35,937 Jev requests (validation and test, every wording) were billed 22,351,346 input tokens, $0.9388. Jev's median latency per request, timed on the Mac with the network included, was 228.9 ms for PubMedQA and 231.8 ms for readmission. v0.1's model took a median 0.9255 s and 0.6094 s per record on the linked shell's CPU (4 threads, batch 1), measured with a substitute for the script J4 names (the note under Table 8). The two were measured on different machines and in different ways and are not compared statistically.

### Table 1. pubmedqa_answer, every system (500 test items)

| System | Log loss | Brier score | ECE | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| `jev` | 0.5807 (0.5085 to 0.6538) | 0.3111 (0.2659 to 0.3545) | 0.0467 (0.0342 to 0.0834) | 0.7760 (0.7400 to 0.8140) | 0.6032 (0.5664 to 0.6436) |
| `jev-raw` | 0.7757 (0.6297 to 0.9235) | 0.3463 (0.2878 to 0.4031) | 0.1444 (0.1140 to 0.1780) | 0.7760 (0.7400 to 0.8140) | 0.6032 (0.5664 to 0.6436) |
| `arm_laya` | 0.7428 (0.6698 to 0.8164) | 0.4138 (0.3686 to 0.4582) | 0.0276 (0.0301 to 0.0818) | 0.7140 (0.6720 to 0.7560) | 0.5005 (0.4744 to 0.5258) |
| `arm_laya-raw` | 0.8749 (0.7514 to 0.9975) | 0.4432 (0.3824 to 0.5004) | 0.1371 (0.1084 to 0.1805) | 0.7140 (0.6720 to 0.7560) | 0.5005 (0.4744 to 0.5258) |
| `s5_final_fresh_head` | 0.7248 (0.6496 to 0.8011) | 0.4075 (0.3607 to 0.4545) | 0.0548 (0.0400 to 0.1008) | 0.7120 (0.6720 to 0.7520) | 0.4998 (0.4747 to 0.5242) |
| `s5_final_fresh_head-raw` | 0.7949 (0.6854 to 0.9013) | 0.4294 (0.3728 to 0.4872) | 0.1210 (0.0961 to 0.1657) | 0.7120 (0.6720 to 0.7520) | 0.4998 (0.4747 to 0.5242) |
| `laya_zeroshot` | 1.0431 (1.0207 to 1.0674) | 0.6250 (0.6098 to 0.6418) | 0.0797 (0.0440 to 0.1208) | 0.5140 (0.4700 to 0.5520) | 0.2889 (0.2518 to 0.3267) |
| `laya_zeroshot-raw` | 1.3564 (1.2452 to 1.4722) | 0.7193 (0.6627 to 0.7802) | 0.2458 (0.2078 to 0.2932) | 0.5140 (0.4700 to 0.5520) | 0.2889 (0.2518 to 0.3267) |
| `prior` | 1.1593 (1.0401 to 1.2920) | 0.5855 (0.5503 to 0.6208) | 0.0646 (0.0226 to 0.1086) | 0.5520 (0.5080 to 0.5940) | 0.2371 (0.2246 to 0.2484) |

### Table 2. pubmedqa_yes_no, every system (445 test items labeled yes or no)

| System | Log loss | Brier score | ECE | Accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| `jev` | 0.2534 (0.2060 to 0.3065) | 0.1402 (0.1069 to 0.1783) | 0.0461 (0.0318 to 0.0721) | 0.9101 (0.8831 to 0.9348) | 0.9048 (0.8757 to 0.9315) |
| `jev-raw` | 0.3225 (0.2266 to 0.4288) | 0.1487 (0.1070 to 0.1949) | 0.0626 (0.0420 to 0.0898) | 0.9101 (0.8831 to 0.9348) | 0.9048 (0.8757 to 0.9315) |
| `arm_laya` | 0.4412 (0.3966 to 0.4839) | 0.2833 (0.2475 to 0.3176) | 0.0439 (0.0329 to 0.0850) | 0.8022 (0.7640 to 0.8382) | 0.7977 (0.7597 to 0.8329) |
| `arm_laya-raw` | 0.4616 (0.3906 to 0.5327) | 0.2934 (0.2460 to 0.3412) | 0.0769 (0.0552 to 0.1130) | 0.8022 (0.7640 to 0.8382) | 0.7977 (0.7597 to 0.8329) |
| `s5_final_fresh_head` | 0.4280 (0.3758 to 0.4847) | 0.2765 (0.2365 to 0.3182) | 0.0495 (0.0325 to 0.0867) | 0.8000 (0.7640 to 0.8360) | 0.7972 (0.7602 to 0.8343) |
| `s5_final_fresh_head-raw` | 0.4667 (0.3940 to 0.5484) | 0.2912 (0.2433 to 0.3416) | 0.0821 (0.0579 to 0.1210) | 0.8000 (0.7640 to 0.8360) | 0.7972 (0.7602 to 0.8343) |
| `laya_zeroshot` | 0.6467 (0.6220 to 0.6734) | 0.4551 (0.4314 to 0.4808) | 0.0391 (0.0206 to 0.0861) | 0.6382 (0.5933 to 0.6831) | 0.4550 (0.4145 to 0.4958) |
| `laya_zeroshot-raw` | 1.0421 (0.9081 to 1.1714) | 0.6138 (0.5403 to 0.6912) | 0.2829 (0.2399 to 0.3319) | 0.6382 (0.5933 to 0.6831) | 0.4550 (0.4145 to 0.4958) |
| `prior` | 0.6640 (0.6419 to 0.6860) | 0.4711 (0.4495 to 0.4927) | 0.0001 (0.0001 to 0.0516) | 0.6202 (0.5753 to 0.6652) | 0.3828 (0.3652 to 0.3995) |

### Table 3. readmit_window, every system (6,998 test encounters)

| System | Log loss | Brier score | ECE | Accuracy | Macro-F1 | Macro-F1, decision weights | Quadratic weighted kappa | AUROC, 30 days | Calibration intercept, 30 days | Calibration slope, 30 days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `jev` | 0.9734 (0.9618 to 0.9856) | 0.5690 (0.5608 to 0.5775) | 0.0448 (0.0333 to 0.0559) | 0.5942 (0.5829 to 0.6047) | 0.2485 (0.2455 to 0.2512) | 0.3518 (0.3394 to 0.3646) | 0.0000 (0.0000 to 0.0000) | 0.5556 (0.5304 to 0.5802) | -1.1815 (-1.2647 to -1.0971) | 1.5356 (1.0286 to 2.0266) |
| `jev-raw` | 1.7966 (1.7466 to 1.8488) | 0.7613 (0.7411 to 0.7826) | 0.3632 (0.3528 to 0.3747) | 0.5942 (0.5829 to 0.6047) | 0.2485 (0.2455 to 0.2512) | 0.3028 (0.2922 to 0.3128) | 0.0000 (0.0000 to 0.0000) | 0.5684 (0.5441 to 0.5920) | 1.1779 (1.0796 to 1.2709) | 0.3259 (0.2281 to 0.4198) |
| `jev_base` | 0.9849 (0.9740 to 0.9968) | 0.5756 (0.5680 to 0.5835) | 0.0493 (0.0383 to 0.0609) | 0.5943 (0.5830 to 0.6050) | 0.2496 (0.2459 to 0.2534) | 0.3802 (0.3675 to 0.3923) | 0.0017 (0.0000 to 0.0048) | 0.5726 (0.5478 to 0.5958) | -1.2541 (-1.3372 to -1.1692) | 1.6663 (1.1981 to 2.1124) |
| `jev_base-raw` | 1.5520 (1.5120 to 1.5948) | 0.7283 (0.7091 to 0.7484) | 0.3268 (0.3164 to 0.3380) | 0.5943 (0.5830 to 0.6050) | 0.2496 (0.2459 to 0.2534) | 0.2968 (0.2884 to 0.3052) | 0.0017 (0.0000 to 0.0048) | 0.5754 (0.5510 to 0.5994) | 0.4496 (0.3569 to 0.5381) | 0.4099 (0.2954 to 0.5205) |
| `arm_laya` | 0.8524 (0.8384 to 0.8662) | 0.5149 (0.5063 to 0.5237) | 0.0169 (0.0101 to 0.0295) | 0.6045 (0.5935 to 0.6160) | 0.2934 (0.2863 to 0.3002) | 0.4261 (0.4125 to 0.4409) | 0.0537 (0.0422 to 0.0657) | 0.6423 (0.6185 to 0.6661) | -0.0957 (-0.1781 to -0.0103) | 1.1883 (1.0064 to 1.3756) |
| `arm_laya-raw` | 0.8531 (0.8375 to 0.8684) | 0.5159 (0.5065 to 0.5255) | 0.0303 (0.0219 to 0.0425) | 0.6045 (0.5935 to 0.6160) | 0.2934 (0.2863 to 0.3002) | 0.4272 (0.4139 to 0.4412) | 0.0537 (0.0422 to 0.0657) | 0.6422 (0.6184 to 0.6661) | 0.0751 (-0.0076 to 0.1605) | 1.0608 (0.8980 to 1.2290) |
| `s5_final_fresh_head` | 0.8542 (0.8404 to 0.8674) | 0.5165 (0.5080 to 0.5252) | 0.0340 (0.0240 to 0.0465) | 0.6019 (0.5905 to 0.6132) | 0.2894 (0.2826 to 0.2969) | 0.4260 (0.4126 to 0.4404) | 0.0459 (0.0357 to 0.0573) | 0.6408 (0.6163 to 0.6649) | -0.0744 (-0.1568 to 0.0122) | 1.1450 (0.9683 to 1.3095) |
| `s5_final_fresh_head-raw` | 0.8551 (0.8398 to 0.8699) | 0.5176 (0.5083 to 0.5270) | 0.0409 (0.0323 to 0.0524) | 0.6019 (0.5905 to 0.6132) | 0.2894 (0.2826 to 0.2969) | 0.4276 (0.4139 to 0.4421) | 0.0459 (0.0357 to 0.0573) | 0.6408 (0.6162 to 0.6650) | 0.1060 (0.0233 to 0.1929) | 1.0218 (0.8640 to 1.1685) |
| `laya_zeroshot` | 1.1289 (1.1277 to 1.1300) | 0.6866 (0.6858 to 0.6873) | 0.2207 (0.2125 to 0.2285) | 0.1296 (0.1219 to 0.1379) | 0.1312 (0.1228 to 0.1395) | 0.3138 (0.3054 to 0.3230) | -0.0033 (-0.0086 to 0.0018) | 0.5099 (0.4868 to 0.5330) | -1.7309 (-1.8136 to -1.6468) | 1.0256 (-1.6275 to 3.6682) |
| `laya_zeroshot-raw` | 1.5135 (1.5005 to 1.5250) | 0.8912 (0.8845 to 0.8972) | 0.3630 (0.3546 to 0.3711) | 0.1296 (0.1219 to 0.1379) | 0.1312 (0.1228 to 0.1395) | 0.3323 (0.3218 to 0.3429) | -0.0033 (-0.0086 to 0.0018) | 0.5084 (0.4849 to 0.5312) | -2.3138 (-2.4005 to -2.2300) | 0.0882 (-0.1966 to 0.3623) |
| `lightgbm` | 0.8400 (0.8254 to 0.8538) | 0.5059 (0.4969 to 0.5148) | 0.0066 (0.0071 to 0.0214) | 0.6096 (0.5975 to 0.6216) | 0.3494 (0.3396 to 0.3593) | 0.4417 (0.4285 to 0.4564) | 0.1081 (0.0912 to 0.1262) | 0.6469 (0.6226 to 0.6715) | -0.0306 (-0.1171 to 0.0549) | 0.9781 (0.8240 to 1.1292) |
| `prior` | 0.8861 (0.8734 to 0.8984) | 0.5377 (0.5298 to 0.5453) | 0.0017 (0.0002 to 0.0127) | 0.5942 (0.5829 to 0.6047) | 0.2485 (0.2455 to 0.2512) | 0.2485 (0.2455 to 0.2512) | 0.0000 (0.0000 to 0.0000) | 0.5000 (0.5000 to 0.5000) | -0.0299 (-0.1120 to 0.0537) | not computed (constant prediction) |

The prior's calibration slope cannot be computed because its prediction is the same for every encounter.

### Table 4. J1 and J2: Fiorillo minus Jev with its temperature (primary)

| Evaluation | Metric | v0.1 minus Jev (J1) | Reading | v0.2 candidate minus Jev (J2) | Reading |
| --- | --- | --- | --- | --- | --- |
| pubmedqa_answer | Log loss | 0.1621 (0.1030 to 0.2230) | Jev better | 0.1440 (0.0860 to 0.2071) | Jev better |
| pubmedqa_answer | Brier score | 0.1027 (0.0650 to 0.1406) | Jev better | 0.0964 (0.0604 to 0.1350) | Jev better |
| pubmedqa_answer | ECE | -0.0191 (-0.0392 to 0.0283) | no difference detected | 0.0081 (-0.0283 to 0.0499) | no difference detected |
| pubmedqa_answer | Accuracy | -0.0620 (-0.1000 to -0.0240) | Jev better | -0.0640 (-0.1020 to -0.0280) | Jev better |
| pubmedqa_answer | Macro-F1 | -0.1027 (-0.1471 to -0.0594) | Jev better | -0.1035 (-0.1462 to -0.0633) | Jev better |
| pubmedqa_yes_no | Log loss | 0.1878 (0.1305 to 0.2371) | Jev better | 0.1746 (0.1170 to 0.2293) | Jev better |
| pubmedqa_yes_no | Brier score | 0.1432 (0.1009 to 0.1797) | Jev better | 0.1363 (0.0941 to 0.1775) | Jev better |
| pubmedqa_yes_no | ECE | -0.0022 (-0.0261 to 0.0410) | no difference detected | 0.0034 (-0.0264 to 0.0432) | no difference detected |
| pubmedqa_yes_no | Accuracy | -0.1079 (-0.1438 to -0.0697) | Jev better | -0.1101 (-0.1483 to -0.0697) | Jev better |
| pubmedqa_yes_no | Macro-F1 | -0.1072 (-0.1434 to -0.0680) | Jev better | -0.1076 (-0.1460 to -0.0684) | Jev better |
| readmit_window | Log loss | -0.1210 (-0.1305 to -0.1109) | v0.1 better | -0.1192 (-0.1283 to -0.1096) | candidate better |
| readmit_window | Brier score | -0.0542 (-0.0587 to -0.0494) | v0.1 better | -0.0525 (-0.0567 to -0.0483) | candidate better |
| readmit_window | ECE | -0.0279 (-0.0418 to -0.0072) | v0.1 better | -0.0107 (-0.0277 to 0.0083) | no difference detected |
| readmit_window | Accuracy | 0.0103 (0.0057 to 0.0149) | v0.1 better | 0.0077 (0.0034 to 0.0121) | candidate better |
| readmit_window | Macro-F1 | 0.0449 (0.0382 to 0.0515) | v0.1 better | 0.0409 (0.0346 to 0.0478) | candidate better |
| readmit_window | Macro-F1, decision weights | 0.0743 (0.0577 to 0.0907) | v0.1 better | 0.0742 (0.0571 to 0.0897) | candidate better |
| readmit_window | Quadratic weighted kappa | 0.0537 (0.0422 to 0.0657) | v0.1 better | 0.0459 (0.0357 to 0.0573) | candidate better |
| readmit_window | AUROC, 30 days | 0.0867 (0.0619 to 0.1134) | v0.1 better | 0.0852 (0.0594 to 0.1121) | candidate better |
| readmit_window | Calibration intercept, 30 days | 1.0859 (1.0748 to 1.0962) | not ranked | 1.1072 (1.0958 to 1.1187) | not ranked |
| readmit_window | Calibration slope, 30 days | -0.3473 (-0.8014 to 0.1174) | not ranked | -0.3906 (-0.8542 to 0.0935) | not ranked |

### Table 5. Sensitivity: Fiorillo minus Jev without its temperature (jev-raw)

| Evaluation | Metric | v0.1 minus Jev (J1) | Reading | v0.2 candidate minus Jev (J2) | Reading |
| --- | --- | --- | --- | --- | --- |
| pubmedqa_answer | Log loss | -0.0329 (-0.1445 to 0.0787) | no difference detected | -0.0509 (-0.1567 to 0.0630) | no difference detected |
| pubmedqa_answer | Brier score | 0.0675 (0.0212 to 0.1116) | Jev better | 0.0612 (0.0163 to 0.1089) | Jev better |
| pubmedqa_answer | ECE | -0.1168 (-0.1306 to -0.0505) | v0.1 better | -0.0895 (-0.1130 to -0.0402) | candidate better |
| pubmedqa_answer | Accuracy | -0.0620 (-0.1000 to -0.0240) | Jev better | -0.0640 (-0.1020 to -0.0280) | Jev better |
| pubmedqa_answer | Macro-F1 | -0.1027 (-0.1471 to -0.0594) | Jev better | -0.1035 (-0.1462 to -0.0633) | Jev better |
| pubmedqa_yes_no | Log loss | 0.1187 (0.0151 to 0.2118) | Jev better | 0.1055 (0.0067 to 0.1948) | Jev better |
| pubmedqa_yes_no | Brier score | 0.1346 (0.0865 to 0.1782) | Jev better | 0.1277 (0.0791 to 0.1739) | Jev better |
| pubmedqa_yes_no | ECE | -0.0187 (-0.0456 to 0.0307) | no difference detected | -0.0131 (-0.0402 to 0.0258) | no difference detected |
| pubmedqa_yes_no | Accuracy | -0.1079 (-0.1438 to -0.0697) | Jev better | -0.1101 (-0.1483 to -0.0697) | Jev better |
| pubmedqa_yes_no | Macro-F1 | -0.1072 (-0.1434 to -0.0680) | Jev better | -0.1076 (-0.1460 to -0.0684) | Jev better |
| readmit_window | Log loss | -0.9443 (-0.9876 to -0.9034) | v0.1 better | -0.9424 (-0.9860 to -0.9021) | candidate better |
| readmit_window | Brier score | -0.2464 (-0.2612 to -0.2329) | v0.1 better | -0.2447 (-0.2591 to -0.2316) | candidate better |
| readmit_window | ECE | -0.3463 (-0.3544 to -0.3311) | v0.1 better | -0.3292 (-0.3397 to -0.3179) | candidate better |
| readmit_window | Accuracy | 0.0103 (0.0057 to 0.0149) | v0.1 better | 0.0077 (0.0034 to 0.0121) | candidate better |
| readmit_window | Macro-F1 | 0.0449 (0.0382 to 0.0515) | v0.1 better | 0.0409 (0.0346 to 0.0478) | candidate better |
| readmit_window | Macro-F1, decision weights | 0.1233 (0.1076 to 0.1394) | v0.1 better | 0.1232 (0.1069 to 0.1394) | candidate better |
| readmit_window | Quadratic weighted kappa | 0.0537 (0.0422 to 0.0657) | v0.1 better | 0.0459 (0.0357 to 0.0573) | candidate better |
| readmit_window | AUROC, 30 days | 0.0740 (0.0490 to 0.0993) | v0.1 better | 0.0724 (0.0471 to 0.0987) | candidate better |
| readmit_window | Calibration intercept, 30 days | -1.2736 (-1.3010 to -1.2435) | not ranked | -1.2523 (-1.2804 to -1.2217) | not ranked |
| readmit_window | Calibration slope, 30 days | 0.8624 (0.6980 to 1.0304) | not ranked | 0.8191 (0.6667 to 0.9778) | not ranked |

### Table 6. Sensitivity: Fiorillo minus Jev on the question bank's wording (jev_base), readmission only

| Evaluation | Metric | v0.1 minus Jev (J1) | Reading | v0.2 candidate minus Jev (J2) | Reading |
| --- | --- | --- | --- | --- | --- |
| readmit_window | Log loss | -0.1326 (-0.1423 to -0.1224) | v0.1 better | -0.1307 (-0.1399 to -0.1210) | candidate better |
| readmit_window | Brier score | -0.0607 (-0.0654 to -0.0558) | v0.1 better | -0.0590 (-0.0632 to -0.0546) | candidate better |
| readmit_window | ECE | -0.0324 (-0.0456 to -0.0139) | v0.1 better | -0.0152 (-0.0321 to 0.0027) | no difference detected |
| readmit_window | Accuracy | 0.0101 (0.0054 to 0.0147) | v0.1 better | 0.0076 (0.0031 to 0.0120) | candidate better |
| readmit_window | Macro-F1 | 0.0438 (0.0367 to 0.0510) | v0.1 better | 0.0397 (0.0331 to 0.0470) | candidate better |
| readmit_window | Macro-F1, decision weights | 0.0458 (0.0274 to 0.0650) | v0.1 better | 0.0458 (0.0275 to 0.0642) | candidate better |
| readmit_window | Quadratic weighted kappa | 0.0520 (0.0404 to 0.0645) | v0.1 better | 0.0442 (0.0335 to 0.0561) | candidate better |
| readmit_window | AUROC, 30 days | 0.0698 (0.0462 to 0.0942) | v0.1 better | 0.0683 (0.0417 to 0.0939) | candidate better |
| readmit_window | Calibration intercept, 30 days | 1.1585 (1.1474 to 1.1683) | not ranked | 1.1797 (1.1679 to 1.1911) | not ranked |
| readmit_window | Calibration slope, 30 days | -0.4780 (-0.8888 to -0.0702) | not ranked | -0.5213 (-0.9477 to -0.0913) | not ranked |

### Table 7. J3: Jev minus the prior, LightGBM and Laya not fine-tuned

| Evaluation | Reference | Metric | Jev minus reference | Reading |
| --- | --- | --- | --- | --- |
| pubmedqa_answer | `prior` | Log loss | -0.5785 (-0.6824 to -0.4797) | Jev better |
| pubmedqa_answer | `laya_zeroshot` | Log loss | -0.4624 (-0.5352 to -0.3891) | Jev better |
| pubmedqa_answer | `laya_zeroshot` | Brier score | -0.3139 (-0.3592 to -0.2699) | Jev better |
| pubmedqa_answer | `laya_zeroshot` | ECE | -0.0331 (-0.0739 to 0.0229) | no difference detected |
| pubmedqa_answer | `laya_zeroshot` | Accuracy | 0.2620 (0.2140 to 0.3160) | Jev better |
| pubmedqa_answer | `laya_zeroshot` | Macro-F1 | 0.3144 (0.2614 to 0.3727) | Jev better |
| pubmedqa_yes_no | `prior` | Log loss | -0.4106 (-0.4639 to -0.3493) | Jev better |
| pubmedqa_yes_no | `laya_zeroshot` | Log loss | -0.3933 (-0.4474 to -0.3352) | Jev better |
| pubmedqa_yes_no | `laya_zeroshot` | Brier score | -0.3150 (-0.3568 to -0.2719) | Jev better |
| pubmedqa_yes_no | `laya_zeroshot` | ECE | 0.0070 (-0.0417 to 0.0410) | no difference detected |
| pubmedqa_yes_no | `laya_zeroshot` | Accuracy | 0.2719 (0.2202 to 0.3236) | Jev better |
| pubmedqa_yes_no | `laya_zeroshot` | Macro-F1 | 0.4498 (0.3963 to 0.4957) | Jev better |
| readmit_window | `prior` | Log loss | 0.0873 (0.0774 to 0.0961) | prior better |
| readmit_window | `laya_zeroshot` | Log loss | -0.1555 (-0.1678 to -0.1422) | Jev better |
| readmit_window | `laya_zeroshot` | Brier score | -0.1176 (-0.1263 to -0.1084) | Jev better |
| readmit_window | `laya_zeroshot` | ECE | -0.1759 (-0.1878 to -0.1643) | Jev better |
| readmit_window | `laya_zeroshot` | Accuracy | 0.4646 (0.4480 to 0.4806) | Jev better |
| readmit_window | `laya_zeroshot` | Macro-F1 | 0.1172 (0.1074 to 0.1265) | Jev better |
| readmit_window | `laya_zeroshot` | Macro-F1, decision weights | 0.0380 (0.0235 to 0.0525) | Jev better |
| readmit_window | `laya_zeroshot` | Quadratic weighted kappa | 0.0033 (-0.0018 to 0.0086) | no difference detected |
| readmit_window | `laya_zeroshot` | AUROC, 30 days | 0.0457 (0.0132 to 0.0808) | Jev better |
| readmit_window | `laya_zeroshot` | Calibration intercept, 30 days | 0.5493 (0.5456 to 0.5531) | not ranked |
| readmit_window | `laya_zeroshot` | Calibration slope, 30 days | 0.5100 (-2.1136 to 3.1162) | not ranked |
| readmit_window | `lightgbm` | AUROC, 30 days | -0.0912 (-0.1192 to -0.0624) | LightGBM better |
| readmit_window | `lightgbm` | Log loss | 0.1334 (0.1218 to 0.1446) | LightGBM better |
| readmit_window | `lightgbm` | ECE | 0.0382 (0.0178 to 0.0424) | LightGBM better |

On pubmedqa_yes_no the prior is renormalized over yes and no.

### Table 8. J4: cost and speed (descriptive)

| Question | Jev requests | Billed input tokens | Dollars | Jev latency, median, ms | Jev latency, 95th percentile, ms | v0.1, median, s per record | v0.1, 95th percentile, s per record | v0.1, mean, s per record |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pubmedqa_answer | 950 | 720,970 | 0.0303 | 228.9 | 365.5 | 0.9255 | 1.5620 | 0.9981 |
| readmit_window | 34,987 | 21,630,376 | 0.9085 | 231.8 | 522.1 | 0.6094 | 0.9099 | 0.6559 |
| all | 35,937 | 22,351,346 | 0.9388 |  |  |  |  |  |

Jev's requests cover the whole session (validation and test, every wording), and its latency was timed on the Mac from opening a new connection for the request to reading its answer, network included; its 95th percentile is numpy's interpolated percentile. v0.1 was timed by src/eval/time_fiorillo.py, a substitute for the src/eval/run_laya_model.py that J4 names (step 10 was NOT BUILT as specified; docs/log.md and docs/closeout_session6.md), on the first 100 test records of each question, batch 1, 4 threads, with its own temperatures, on the linked shell's CPU (a Linux virtual machine on the Mac). Its timed loop covers the model's forward pass for one record; loading (16.27 s and 15.52 s), tokenizing and building the items, and one warm-up record were not counted, and its 95th percentile is the 95th of the 100 sorted times. Its probabilities matched v0.1's evaluation predictions for the same records to within 0.0014 and 0.0003. Different machines and conditions; not compared statistically.

### Table 9. Subgroups: Jev's calibration for readmission within 30 days

Session 4's subgroup rule: sex, age band and race, groups of at least 100 test encounters. Race is not in the state sent to Jev. The rates and the calibration intercept and slope are for readmission within 30 days.

| Field | Group | Encounters | Observed rate | Expected rate | Observed/expected | Calibration intercept | Calibration slope | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sex | `Female` | 3,729 | 0.0880 (0.0791 to 0.0971) | 0.2364 (0.2355 to 0.2374) | 0.3721 (0.3346 to 0.4106) | -1.1707 (-1.2874 to -1.0616) | 1.4133 (0.7459 to 2.0230) | 0.0471 (0.0305 to 0.0633) |
| sex | `Male` | 3,269 | 0.0857 (0.0765 to 0.0954) | 0.2355 (0.2345 to 0.2364) | 0.3638 (0.3249 to 0.4046) | -1.1941 (-1.3170 to -1.0767) | 1.6943 (0.8677 to 2.4274) | 0.0421 (0.0271 to 0.0590) |
| age_band | `[20-30)` | 110 | 0.0545 (0.0182 to 0.1000) | 0.2406 (0.2339 to 0.2477) | 0.2267 (0.0755 to 0.4085) | -1.7111 (-2.8463 to -1.0796) | 6.2333 (2.5531 to 15.7829) | 0.1374 (0.0634 to 0.2153) |
| age_band | `[30-40)` | 255 | 0.0824 (0.0510 to 0.1137) | 0.2354 (0.2315 to 0.2397) | 0.3499 (0.2172 to 0.4873) | -1.2385 (-1.7491 to -0.8670) | 1.1753 (-1.4161 to 3.1420) | 0.1591 (0.1070 to 0.2164) |
| age_band | `[40-50)` | 726 | 0.0565 (0.0413 to 0.0730) | 0.2352 (0.2329 to 0.2372) | 0.2402 (0.1738 to 0.3106) | -1.6416 (-1.9856 to -1.3658) | 1.8305 (0.2352 to 3.2646) | 0.0956 (0.0635 to 0.1302) |
| age_band | `[50-60)` | 1,152 | 0.0677 (0.0538 to 0.0825) | 0.2355 (0.2339 to 0.2371) | 0.2875 (0.2278 to 0.3488) | -1.4493 (-1.6985 to -1.2397) | 1.1504 (-0.3901 to 2.4962) | 0.0738 (0.0468 to 0.1003) |
| age_band | `[60-70)` | 1,605 | 0.0903 (0.0766 to 0.1047) | 0.2342 (0.2328 to 0.2356) | 0.3858 (0.3278 to 0.4461) | -1.1284 (-1.3077 to -0.9676) | 2.0475 (0.9314 to 3.0893) | 0.0513 (0.0309 to 0.0732) |
| age_band | `[70-80)` | 1,802 | 0.0932 (0.0805 to 0.1060) | 0.2376 (0.2364 to 0.2389) | 0.3924 (0.3397 to 0.4465) | -1.1130 (-1.2716 to -0.9691) | 1.7698 (0.5989 to 2.6970) | 0.0115 (0.0086 to 0.0365) |
| age_band | `[80-90)` | 1,088 | 0.1204 (0.1020 to 0.1388) | 0.2378 (0.2361 to 0.2395) | 0.5063 (0.4284 to 0.5853) | -0.8268 (-1.0153 to -0.6608) | 0.2368 (-1.2730 to 1.5309) | 0.0334 (0.0150 to 0.0645) |
| age_band | `[90-100)` | 184 | 0.0924 (0.0543 to 0.1413) | 0.2321 (0.2287 to 0.2361) | 0.3981 (0.2338 to 0.5936) | -1.0911 (-1.6654 to -0.6419) | 0.7579 (-6.5820 to 4.2967) | 0.0591 (0.0225 to 0.1334) |
| race | `AfricanAmerican` | 1,214 | 0.0832 (0.0684 to 0.0997) | 0.2364 (0.2347 to 0.2381) | 0.3520 (0.2891 to 0.4205) | -1.2312 (-1.4448 to -1.0347) | 1.4953 (-0.0087 to 2.7652) | 0.0450 (0.0217 to 0.0719) |
| race | `Caucasian` | 5,293 | 0.0886 (0.0805 to 0.0964) | 0.2358 (0.2350 to 0.2366) | 0.3757 (0.3415 to 0.4079) | -1.1591 (-1.2637 to -1.0684) | 1.6155 (1.0354 to 2.1421) | 0.0387 (0.0264 to 0.0522) |
| race | `Hispanic` | 137 | 0.0803 (0.0438 to 0.1314) | 0.2379 (0.2333 to 0.2428) | 0.3374 (0.1818 to 0.5491) | -1.2789 (-1.9418 to -0.7353) | 0.4739 (-2.7764 to 3.1826) | 0.0808 (0.0385 to 0.1671) |
| race | `Other` | 110 | 0.0455 (0.0091 to 0.0818) | 0.2370 (0.2317 to 0.2425) | 0.1918 (0.0384 to 0.3493) | -1.8803 (-3.5112 to -1.2365) | 0.3482 (-11.9796 to 4.8510) | 0.1136 (0.0570 to 0.2047) |
| race | `unknown` | 194 | 0.0773 (0.0412 to 0.1186) | 0.2361 (0.2319 to 0.2401) | 0.3275 (0.1739 to 0.4965) | -1.3095 (-1.9831 to -0.8497) | 1.8446 (-1.6963 to 4.8516) | 0.1751 (0.1310 to 0.2427) |

### Table 10. Reported zeros (correction 3)

| Question | System | Wording | Test items | Right answer reported as 0 | Log loss without temperature, values as reported | Log loss without temperature, as read |
| --- | --- | --- | --- | --- | --- | --- |
| pubmedqa_answer | `jev` | base | 500 | 28 | 1.9845 | 0.7757 |
| readmit_window | `jev` | w1 | 6,998 | 223 | 2.4859 | 1.7966 |
| readmit_window | `jev_base` | base | 6,998 | 1 | 1.5551 | 1.5520 |

As reported, a 0 on the right answer is clipped as metrics.py clips it, so each such item adds about 27.6 nats (derived); as read, correction 3 reads a reported 0 as 0.0025 and renormalizes the row. The as-read values are the jev-raw and jev_base-raw log losses of Tables 1 and 3.

### What these results do not show

- I asked Jev zero-shot, one question per request, in three wordings fixed before any call, and the wording rule took Jev's best of the three on validation. I did not try other wordings, other state formats, several questions per request or Jev's other question types.
- I gave Jev one temperature per question, the recalibration session 4 gave every system it did not train. A recalibration with more parameters might change Jev's readmission calibration; it was not in the plan.
- v0.1 and the v0.2 candidate were fine-tuned on the training splits of these two questions; Jev was not. J1 and J2 compare the systems as a user gets them, not their general ability.
- TypeSafe's documentation lists numbers and counts as a known weakness of Jev 1.13 (point 7 of the terms table above), and the readmission state is mostly counts. The readmission results are consistent with that note; this session did not test why.
- The known contamination stated at the top of this section applies to every result here: Jev's training data are not published, and PubMedQA and the UCI data are public and may be in them, which would favor Jev; Laya's and ModernBERT's pretraining text may include PubMed pages; the notes of sessions 4 and 5 stand.
- J4 is descriptive: Jev's latency includes the network and TypeSafe's servers, while v0.1's covers only the model's forward pass on the CPU threads of a virtual machine. Neither timing measures a model alone on equal terms.
