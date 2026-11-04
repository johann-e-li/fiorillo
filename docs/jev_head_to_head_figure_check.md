# Jev head-to-head: figure check
Study: ed-decision-model (open medical typed-decision encoder built on Laya)   Prepared: 29 September 2026
Sources: docs/jev_head_to_head.md (the Results section); results/jev_head_to_head/ (comparison.json, reported_zeros.json, timing_fiorillo.json, jev_choice.json, testpreds_log.json, cost.json, report_prose_keys.json, calls/ and predictions/); results/public_v0/predictions/; results/fiorillo_v0_2/predictions/; src/eval/metrics.py; docs/log.md; git log
Status: complete

Abbreviations: ECE is expected calibration error; AUROC is the area under the receiver operating characteristic curve; UTC is Coordinated Universal Time; HTTP is Hypertext Transfer Protocol; SHA-256 is Secure Hash Algorithm 256; J1 to J4 are the plan's comparisons (docs/prompt_session6.md).

## How the check was made

src/eval/check_jev_figures.py (added by correction 4; run with python3 src/eval/check_jev_figures.py after src/eval/report_jev.py) read the Results section of docs/jev_head_to_head.md as written (SHA-256 of the file checked: f7360787d786d3e9087b0f73972fd443c6fe9e613f0f79260e86f826afbc63cc), found every number in it and compared each with its source at the printed precision: a number printed with four decimals passes when it is the source value rounded to four decimals, a count when it equals the source. Table cells were matched to their sources by the table's heading and its row and column labels. Numbers in the prose were matched, in order, to the source keys that src/eval/report_jev.py writes to results/jev_head_to_head/report_prose_keys.json after checking that the section equals the one it rebuilds from the files, and each key was resolved again by this script's own code. Derived figures (the top answers, the F1 of the maybe answer, the mean probability of readmission within 30 days, the observed rate, and the count and times of the test requests) were computed again from the prediction and calls files. Every reading in Tables 4 to 7 was checked against its interval and the direction of its metric. Before the document was checked, 10 errors were planted in copies of it, one at a time (in table cells, prose, a count, a time, a latency, a figure quoted from the method section and a reading), and each was reported. The script checks numbers and readings, not the wording of claims: an independent review by a separate agent checked the claims against the files, and its findings (among them one readmission encounter whose top answer is an exact tie, which an earlier draft counted with the others) were fixed before the first check was run on 29 September 2026.

Not counted as numbers: the names J1 to J4, v0.1, v0.2, jev-1.13.0, Jev 1.13, w1 and w2; table, correction, criterion, session, run, step and point numbers; dates; HTTP 200; commit and file names; "95 percent" and "95th"; "30 days" and "30-day" where they define the readmission levels; "best at 0 and the slope at 1"; "below 1"; "reported 0" and "a 0 on"; system names and group labels in code type; and the years inside the known contamination statement, which was checked as a whole against comparison.json. Line numbers count the heading "## Results (test split)" as line 1.

## Result

1,509 numbers: 1,509 PASS, 0 MISMATCH. 126 readings: 126 PASS, 0 MISMATCH.

## Every number

| # | Where | As written | Source | Source value | Check |
|---|---|---|---|---|---|
| 1 | line 3 ("Written on 29 September 2026 from results/jev_he…") (constant) | 02:18 | docs/log.md, session 6 step 11 entry: the end of compare_jev.py's run (HH:MM) | 02:18 | PASS |
| 2 | contamination statement (whole paragraph) | verbatim | comparison.json contamination | equal text | PASS |
| 3 | line 9 ("Jev's test predictions were made once. The test…") (constant) | 7,498 | docs/jev_head_to_head.md, How each stage is run, item 4, as written on 28 September 2026 | 7498 | PASS |
| 4 | line 9 ("Jev's test predictions were made once. The test…") (constant) | 14,996 | docs/jev_head_to_head.md, How each stage is run, item 4, as written on 28 September 2026 | 14996 | PASS |
| 5 | line 9 ("Jev's test predictions were made once. The test…"), number 1 | 01:42:56 | testpreds_log.json test_stage_start_utc (time of day) | 01:42:56 | PASS |
| 6 | line 9 ("Jev's test predictions were made once. The test…"), number 2 | 01:32:01 | git log -1 --format=%cI 1456edc (commit time, UTC) | 01:32:01 | PASS |
| 7 | line 9 ("Jev's test predictions were made once. The test…"), number 3 | 1874eedd… | testpreds_log.json jev_choice_sha256 (first 8 characters) | 1874eedd… | PASS |
| 8 | line 9 ("Jev's test predictions were made once. The test…"), number 4 | 14,496 | derived: calls/test_*.csv: rows with status 200 and model jev-1.13.0 | 14496 | PASS |
| 9 | line 9 ("Jev's test predictions were made once. The test…"), number 5 | 500 | derived: predictions/jev_pubmedqa_answer_test.csv: rows | 500 | PASS |
| 10 | line 9 ("Jev's test predictions were made once. The test…"), number 6 | 6,998 | derived: predictions/jev_readmit_window_test.csv: rows | 6998 | PASS |
| 11 | line 9 ("Jev's test predictions were made once. The test…"), number 7 | 01:42:56 | derived: calls/test_*.csv: earliest time_utc | 01:42:56 | PASS |
| 12 | line 9 ("Jev's test predictions were made once. The test…"), number 8 | 02:07:06 | derived: calls/test_*.csv: latest time_utc | 02:07:06 | PASS |
| 13 | line 9 ("Jev's test predictions were made once. The test…"), number 9 | 14,496 | derived: calls/test_*.csv: rows with status 200 and model jev-1.13.0 | 14496 | PASS |
| 14 | line 10 ("Other figures written in the method section befo…"), number 1 | 30 | cost.json stages.pilot.requests | 30 | PASS |
| 15 | line 10 ("Other figures written in the method section befo…"), number 2 | 40 | docs/jev_head_to_head.md before the Results, as written on 28 September 2026: "(40 requests)" | 40 | PASS |
| 16 | line 10 ("Other figures written in the method section befo…"), number 3 | 10 | derived: 40 (the method section's pilot) minus cost.json stages.pilot.requests | 10 | PASS |
| 17 | line 10 ("Other figures written in the method section befo…"), number 4 | 0.25 | docs/jev_head_to_head.md before the Results, as written on 28 September 2026: "at 0.25 tokens a character" | 0.25 | PASS |
| 18 | line 10 ("Other figures written in the method section befo…"), number 5 | $0.22 | docs/jev_head_to_head.md before the Results, as written on 28 September 2026: "about $0.22" | 0.22 | PASS |
| 19 | line 10 ("Other figures written in the method section befo…"), number 6 | $0.17 | docs/jev_head_to_head.md before the Results, as written on 28 September 2026: "at most $0.17" | 0.17 | PASS |
| 20 | line 10 ("Other figures written in the method section befo…"), number 7 | $0.5571 | derived: cost.json stages.pilot.dollars plus stages.validation.dollars | 0.557110 | PASS |
| 21 | line 10 ("Other figures written in the method section befo…"), number 8 | $0.3816 | cost.json stages.test.dollars | 0.381647 | PASS |
| 22 | line 10 ("Other figures written in the method section befo…"), number 9 | 0.4566 | cost.json tokens_per_char | 0.456551 | PASS |
| 23 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 1 | 2.1055 | jev_choice.json questions.pubmedqa_answer.temperature | 2.105491 | PASS |
| 24 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 2 | 4.2698 | jev_choice.json questions.readmit_window.temperature | 4.269844 | PASS |
| 25 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 3 | 1.0000 | comparison.json decision_weights_readmit_window.jev.weights[0] | 1.000000 | PASS |
| 26 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 4 | 2.8284 | comparison.json decision_weights_readmit_window.jev.weights[1] | 2.828427 | PASS |
| 27 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 5 | 2.0000 | comparison.json decision_weights_readmit_window.jev.weights[2] | 2.000000 | PASS |
| 28 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 6 | 3.6831 | jev_choice.json questions.readmit_window.wordings.base.temperature | 3.683114 | PASS |
| 29 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 7 | 1.0000 | comparison.json decision_weights_readmit_window.jev_base.weights[0] | 1.000000 | PASS |
| 30 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 8 | 2.8284 | comparison.json decision_weights_readmit_window.jev_base.weights[1] | 2.828427 | PASS |
| 31 | line 11 ("Chosen on validation (jev_choice.json): for PubM…"), number 9 | 1.8340 | comparison.json decision_weights_readmit_window.jev_base.weights[2] | 1.834008 | PASS |
| 32 | line 12 ("Every Jev prediction file has a row for every te…"), number 1 | 500 | derived: predictions/jev_pubmedqa_answer_test.csv: rows | 500 | PASS |
| 33 | line 12 ("Every Jev prediction file has a row for every te…"), number 2 | 6,998 | derived: predictions/jev_readmit_window_test.csv: rows | 6998 | PASS |
| 34 | line 18 ("A cell gives the estimate and its 95 percent int…"), number 1 | 1,000 | comparison.json settings.resamples | 1000 | PASS |
| 35 | line 18 ("A cell gives the estimate and its 95 percent int…"), number 2 | 20260927 | comparison.json settings.seed | 20260927 | PASS |
| 36 | line 21 ("Resampling inflates ECE, so an ECE interval can…"), number 1 | 0.0276 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.estimate | 0.027569 | PASS |
| 37 | line 21 ("Resampling inflates ECE, so an ECE interval can…"), number 2 | 0.0301 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.low | 0.030068 | PASS |
| 38 | line 21 ("Resampling inflates ECE, so an ECE interval can…"), number 3 | 0.0818 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.high | 0.081787 | PASS |
| 39 | line 22 ("Decision weights (readmission, macro-F1 with dec…"), number 1 | 16.0000 | comparison.json decision_weights_readmit_window.jev-raw.weights[2] | 16.000000 | PASS |
| 40 | line 23 ("pubmedqa_answer: the 500 official PubMedQA test…"), number 1 | 500 | comparison.json metrics.pubmedqa_answer.jev.n | 500 | PASS |
| 41 | line 23 ("pubmedqa_answer: the 500 official PubMedQA test…"), number 2 | 445 | comparison.json metrics.pubmedqa_yes_no.jev.n | 445 | PASS |
| 42 | line 23 ("pubmedqa_answer: the 500 official PubMedQA test…"), number 3 | 6,998 | comparison.json metrics.readmit_window.jev.n | 6998 | PASS |
| 43 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 1 | 0.5807 | comparison.json metrics.pubmedqa_answer.jev.log_loss.estimate | 0.580739 | PASS |
| 44 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 2 | 0.7428 | comparison.json metrics.pubmedqa_answer.arm_laya.log_loss.estimate | 0.742808 | PASS |
| 45 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 3 | 0.1621 | comparison.json comparisons[0] (J1, pubmedqa_answer, arm_laya minus jev, log_loss).difference.estimate | 0.162069 | PASS |
| 46 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 4 | 0.1030 | comparison.json comparisons[0] (J1, pubmedqa_answer, arm_laya minus jev, log_loss).difference.low | 0.102994 | PASS |
| 47 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 5 | 0.2230 | comparison.json comparisons[0] (J1, pubmedqa_answer, arm_laya minus jev, log_loss).difference.high | 0.222960 | PASS |
| 48 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 6 | 0.7760 | comparison.json metrics.pubmedqa_answer.jev.accuracy.estimate | 0.776000 | PASS |
| 49 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 7 | 0.7140 | comparison.json metrics.pubmedqa_answer.arm_laya.accuracy.estimate | 0.714000 | PASS |
| 50 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 8 | 0.6032 | comparison.json metrics.pubmedqa_answer.jev.macro_f1.estimate | 0.603236 | PASS |
| 51 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 9 | 0.5005 | comparison.json metrics.pubmedqa_answer.arm_laya.macro_f1.estimate | 0.500519 | PASS |
| 52 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 10 | -0.0191 | comparison.json comparisons[2] (J1, pubmedqa_answer, arm_laya minus jev, ece).difference.estimate | -0.019105 | PASS |
| 53 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 11 | -0.0392 | comparison.json comparisons[2] (J1, pubmedqa_answer, arm_laya minus jev, ece).difference.low | -0.039185 | PASS |
| 54 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 12 | 0.0283 | comparison.json comparisons[2] (J1, pubmedqa_answer, arm_laya minus jev, ece).difference.high | 0.028270 | PASS |
| 55 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 13 | 0.0283 | comparison.json comparisons[2] (J1, pubmedqa_answer, arm_laya minus jev, ece).difference.high | 0.028270 | PASS |
| 56 | line 39 ("PubMedQA, three answers (J1). Jev with its tempe…"), number 14 | 0.0392 | comparison.json comparisons[2] (J1, pubmedqa_answer, arm_laya minus jev, ece).difference.low, absolute value | 0.039185 | PASS |
| 57 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 1 | 36 | derived: predictions/jev_pubmedqa_answer_test.csv: rows whose largest probability is maybe | 36 | PASS |
| 58 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 2 | 500 | derived: predictions/jev_pubmedqa_answer_test.csv: rows | 500 | PASS |
| 59 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 3 | 6 | derived: predictions/jev_pubmedqa_answer_test.csv: maybe items with maybe on top | 6 | PASS |
| 60 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 4 | 55 | derived: predictions/jev_pubmedqa_answer_test.csv: rows labeled maybe | 55 | PASS |
| 61 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 5 | 0 | derived: results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv: rows with maybe on top | 0 | PASS |
| 62 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 6 | 0 | derived: results/fiorillo_v0_2/predictions/s5_final_fresh_head_pubmedqa_answer_test.csv: rows with maybe on top | 0 | PASS |
| 63 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 7 | 500 | derived: predictions/jev_pubmedqa_answer_test.csv: rows | 500 | PASS |
| 64 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 8 | 0.1319 | derived: predictions/jev_pubmedqa_answer_test.csv: F1 of the maybe answer (metrics.macro_f1's formula) | 0.131868 | PASS |
| 65 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 9 | 0.0000 | derived: results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv: F1 of the maybe answer | 0.000000 | PASS |
| 66 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 10 | 0.0440 | derived: the two maybe F1 values: difference divided by the three answers macro-F1 averages over | 0.043956 | PASS |
| 67 | line 40 ("Jev gave maybe as its top answer for 36 of the 5…"), number 11 | 0.1027 | comparison.json comparisons[4] (J1, pubmedqa_answer, arm_laya minus jev, macro_f1).difference.estimate, absolute value | 0.102718 | PASS |
| 68 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 1 | 0.9101 | comparison.json metrics.pubmedqa_yes_no.jev.accuracy.estimate | 0.910112 | PASS |
| 69 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 2 | 0.8022 | comparison.json metrics.pubmedqa_yes_no.arm_laya.accuracy.estimate | 0.802247 | PASS |
| 70 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 3 | 0.2534 | comparison.json metrics.pubmedqa_yes_no.jev.log_loss.estimate | 0.253398 | PASS |
| 71 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 4 | 0.4412 | comparison.json metrics.pubmedqa_yes_no.arm_laya.log_loss.estimate | 0.441179 | PASS |
| 72 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 5 | 0.1878 | comparison.json comparisons[20] (J1, pubmedqa_yes_no, arm_laya minus jev, log_loss).difference.estimate | 0.187782 | PASS |
| 73 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 6 | 0.1305 | comparison.json comparisons[20] (J1, pubmedqa_yes_no, arm_laya minus jev, log_loss).difference.low | 0.130486 | PASS |
| 74 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 7 | 0.2371 | comparison.json comparisons[20] (J1, pubmedqa_yes_no, arm_laya minus jev, log_loss).difference.high | 0.237135 | PASS |
| 75 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 8 | -0.0022 | comparison.json comparisons[22] (J1, pubmedqa_yes_no, arm_laya minus jev, ece).difference.estimate | -0.002238 | PASS |
| 76 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 9 | -0.0261 | comparison.json comparisons[22] (J1, pubmedqa_yes_no, arm_laya minus jev, ece).difference.low | -0.026108 | PASS |
| 77 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 10 | 0.0410 | comparison.json comparisons[22] (J1, pubmedqa_yes_no, arm_laya minus jev, ece).difference.high | 0.040991 | PASS |
| 78 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 11 | 0.0410 | comparison.json comparisons[22] (J1, pubmedqa_yes_no, arm_laya minus jev, ece).difference.high | 0.040991 | PASS |
| 79 | line 41 ("PubMedQA, yes-or-no items (J1). Jev's accuracy w…"), number 12 | 0.0261 | comparison.json comparisons[22] (J1, pubmedqa_yes_no, arm_laya minus jev, ece).difference.low, absolute value | 0.026108 | PASS |
| 80 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 1 | 0.7757 | comparison.json metrics.pubmedqa_answer.jev-raw.log_loss.estimate | 0.775674 | PASS |
| 81 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 2 | -0.0329 | comparison.json comparisons[10] (J1, pubmedqa_answer, arm_laya minus jev-raw, log_loss).difference.estimate | -0.032866 | PASS |
| 82 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 3 | -0.1445 | comparison.json comparisons[10] (J1, pubmedqa_answer, arm_laya minus jev-raw, log_loss).difference.low | -0.144473 | PASS |
| 83 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 4 | 0.0787 | comparison.json comparisons[10] (J1, pubmedqa_answer, arm_laya minus jev-raw, log_loss).difference.high | 0.078740 | PASS |
| 84 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 5 | 0.1445 | comparison.json comparisons[10] (J1, pubmedqa_answer, arm_laya minus jev-raw, log_loss).difference.low, absolute value | 0.144473 | PASS |
| 85 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 6 | 0.0787 | comparison.json comparisons[10] (J1, pubmedqa_answer, arm_laya minus jev-raw, log_loss).difference.high | 0.078740 | PASS |
| 86 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 7 | 0.0675 | comparison.json comparisons[11] (J1, pubmedqa_answer, arm_laya minus jev-raw, brier).difference.estimate | 0.067542 | PASS |
| 87 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 8 | 0.0212 | comparison.json comparisons[11] (J1, pubmedqa_answer, arm_laya minus jev-raw, brier).difference.low | 0.021184 | PASS |
| 88 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 9 | 0.1116 | comparison.json comparisons[11] (J1, pubmedqa_answer, arm_laya minus jev-raw, brier).difference.high | 0.111619 | PASS |
| 89 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 10 | 0.0276 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.estimate | 0.027569 | PASS |
| 90 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 11 | 0.1444 | comparison.json metrics.pubmedqa_answer.jev-raw.ece.estimate | 0.144359 | PASS |
| 91 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 12 | 0.3225 | comparison.json metrics.pubmedqa_yes_no.jev-raw.log_loss.estimate | 0.322464 | PASS |
| 92 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 13 | 0.4412 | comparison.json metrics.pubmedqa_yes_no.arm_laya.log_loss.estimate | 0.441179 | PASS |
| 93 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 14 | 0.1187 | comparison.json comparisons[30] (J1, pubmedqa_yes_no, arm_laya minus jev-raw, log_loss).difference.estimate | 0.118715 | PASS |
| 94 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 15 | 0.0151 | comparison.json comparisons[30] (J1, pubmedqa_yes_no, arm_laya minus jev-raw, log_loss).difference.low | 0.015098 | PASS |
| 95 | line 42 ("Without its temperature (jev-raw: Jev's probabil…"), number 16 | 0.2118 | comparison.json comparisons[30] (J1, pubmedqa_yes_no, arm_laya minus jev-raw, log_loss).difference.high | 0.211764 | PASS |
| 96 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 1 | 0.9734 | comparison.json metrics.readmit_window.jev.log_loss.estimate | 0.973386 | PASS |
| 97 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 2 | 0.8524 | comparison.json metrics.readmit_window.arm_laya.log_loss.estimate | 0.852353 | PASS |
| 98 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 3 | -0.1210 | comparison.json comparisons[40] (J1, readmit_window, arm_laya minus jev, log_loss).difference.estimate | -0.121033 | PASS |
| 99 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 4 | -0.1305 | comparison.json comparisons[40] (J1, readmit_window, arm_laya minus jev, log_loss).difference.low | -0.130493 | PASS |
| 100 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 5 | -0.1109 | comparison.json comparisons[40] (J1, readmit_window, arm_laya minus jev, log_loss).difference.high | -0.110915 | PASS |
| 101 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 6 | 0.5556 | comparison.json metrics.readmit_window.jev.auroc_30d.estimate | 0.555613 | PASS |
| 102 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 7 | 0.6423 | comparison.json metrics.readmit_window.arm_laya.auroc_30d.estimate | 0.642349 | PASS |
| 103 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 8 | 0.0867 | comparison.json comparisons[47] (J1, readmit_window, arm_laya minus jev, auroc_30d).difference.estimate | 0.086736 | PASS |
| 104 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 9 | 0.0619 | comparison.json comparisons[47] (J1, readmit_window, arm_laya minus jev, auroc_30d).difference.low | 0.061867 | PASS |
| 105 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 10 | 0.1134 | comparison.json comparisons[47] (J1, readmit_window, arm_laya minus jev, auroc_30d).difference.high | 0.113411 | PASS |
| 106 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 11 | 0.8861 | comparison.json metrics.readmit_window.prior.log_loss.estimate | 0.886096 | PASS |
| 107 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 12 | 0.0873 | comparison.json comparisons[112] (J3, readmit_window, jev minus prior, log_loss).difference.estimate | 0.087290 | PASS |
| 108 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 13 | 0.0774 | comparison.json comparisons[112] (J3, readmit_window, jev minus prior, log_loss).difference.low | 0.077359 | PASS |
| 109 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 14 | 0.0961 | comparison.json comparisons[112] (J3, readmit_window, jev minus prior, log_loss).difference.high | 0.096123 | PASS |
| 110 | line 43 ("Readmission (J1). Jev was worse than v0.1 on all…"), number 15 | 0.8400 | comparison.json metrics.readmit_window.lightgbm.log_loss.estimate | 0.839976 | PASS |
| 111 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 1 | 6,997 | derived: predictions/jev_ and jev-raw_readmit_window_test.csv: rows where level 0 is strictly largest in both | 6997 | PASS |
| 112 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 2 | 6,998 | derived: predictions/jev_readmit_window_test.csv: rows | 6998 | PASS |
| 113 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 3 | 0.48 | derived: predictions/jev-raw_readmit_window_test.csv: p0 of the one row whose largest value is shared | 0.480000 | PASS |
| 114 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 4 | 0.5556 | comparison.json metrics.readmit_window.jev.auroc_30d.estimate | 0.555613 | PASS |
| 115 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 5 | 0.5304 | comparison.json metrics.readmit_window.jev.auroc_30d.low | 0.530435 | PASS |
| 116 | line 44 ("Jev's top answer was "not readmitted" for 6,997…"), number 6 | 0.5802 | comparison.json metrics.readmit_window.jev.auroc_30d.high | 0.580230 | PASS |
| 117 | line 45 ("Calibration for readmission within 30 days. With…"), number 1 | 0.0314 | derived: predictions/jev-raw_readmit_window_test.csv: mean of p2 | 0.031433 | PASS |
| 118 | line 45 ("Calibration for readmission within 30 days. With…"), number 2 | 0.2360 | derived: predictions/jev_readmit_window_test.csv: mean of p2 | 0.235972 | PASS |
| 119 | line 45 ("Calibration for readmission within 30 days. With…"), number 3 | 0.0869 | derived: predictions/jev_readmit_window_test.csv: share of rows labeled 2 | 0.086882 | PASS |
| 120 | line 45 ("Calibration for readmission within 30 days. With…"), number 4 | 608 | derived: predictions/jev_readmit_window_test.csv: rows labeled 2 | 608 | PASS |
| 121 | line 45 ("Calibration for readmission within 30 days. With…"), number 5 | 6,998 | derived: predictions/jev_readmit_window_test.csv: rows | 6998 | PASS |
| 122 | line 45 ("Calibration for readmission within 30 days. With…"), number 6 | 0.3632 | comparison.json metrics.readmit_window.jev-raw.ece.estimate | 0.363225 | PASS |
| 123 | line 45 ("Calibration for readmission within 30 days. With…"), number 7 | 0.0448 | comparison.json metrics.readmit_window.jev.ece.estimate | 0.044776 | PASS |
| 124 | line 45 ("Calibration for readmission within 30 days. With…"), number 8 | -1.1815 | comparison.json metrics.readmit_window.jev.calibration_intercept_30d.estimate | -1.181542 | PASS |
| 125 | line 45 ("Calibration for readmission within 30 days. With…"), number 9 | -0.0957 | comparison.json metrics.readmit_window.arm_laya.calibration_intercept_30d.estimate | -0.095655 | PASS |
| 126 | line 45 ("Calibration for readmission within 30 days. With…"), number 10 | 0.2321 | comparison.json subgroups, min of expected_30d.estimate over the 15 groups | 0.232069 | PASS |
| 127 | line 45 ("Calibration for readmission within 30 days. With…"), number 11 | 0.2406 | comparison.json subgroups, max of expected_30d.estimate over the 15 groups | 0.240615 | PASS |
| 128 | line 45 ("Calibration for readmission within 30 days. With…"), number 12 | 0.0455 | comparison.json subgroups, min of observed_30d.estimate over the 15 groups | 0.045455 | PASS |
| 129 | line 45 ("Calibration for readmission within 30 days. With…"), number 13 | 0.1204 | comparison.json subgroups, max of observed_30d.estimate over the 15 groups | 0.120404 | PASS |
| 130 | line 45 ("Calibration for readmission within 30 days. With…"), number 14 | 0.5936 | comparison.json subgroups, maxhigh of observed_expected_30d.high over the 15 groups | 0.593641 | PASS |
| 131 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 1 | 0.1440 | comparison.json comparisons[5] (J2, pubmedqa_answer, s5_final_fresh_head minus jev, log_loss).difference.estimate | 0.144030 | PASS |
| 132 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 2 | 0.0860 | comparison.json comparisons[5] (J2, pubmedqa_answer, s5_final_fresh_head minus jev, log_loss).difference.low | 0.085996 | PASS |
| 133 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 3 | 0.2071 | comparison.json comparisons[5] (J2, pubmedqa_answer, s5_final_fresh_head minus jev, log_loss).difference.high | 0.207081 | PASS |
| 134 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 4 | -0.1192 | comparison.json comparisons[50] (J2, readmit_window, s5_final_fresh_head minus jev, log_loss).difference.estimate | -0.119184 | PASS |
| 135 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 5 | -0.1283 | comparison.json comparisons[50] (J2, readmit_window, s5_final_fresh_head minus jev, log_loss).difference.low | -0.128335 | PASS |
| 136 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 6 | -0.1096 | comparison.json comparisons[50] (J2, readmit_window, s5_final_fresh_head minus jev, log_loss).difference.high | -0.109603 | PASS |
| 137 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 7 | -0.0107 | comparison.json comparisons[52] (J2, readmit_window, s5_final_fresh_head minus jev, ece).difference.estimate | -0.010749 | PASS |
| 138 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 8 | -0.0277 | comparison.json comparisons[52] (J2, readmit_window, s5_final_fresh_head minus jev, ece).difference.low | -0.027696 | PASS |
| 139 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 9 | 0.0083 | comparison.json comparisons[52] (J2, readmit_window, s5_final_fresh_head minus jev, ece).difference.high | 0.008309 | PASS |
| 140 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 10 | 0.0277 | comparison.json comparisons[52] (J2, readmit_window, s5_final_fresh_head minus jev, ece).difference.low, absolute value | 0.027696 | PASS |
| 141 | line 46 ("The v0.2 candidate (J2) gets the same reading as…"), number 11 | 0.0083 | comparison.json comparisons[52] (J2, readmit_window, s5_final_fresh_head minus jev, ece).difference.high | 0.008309 | PASS |
| 142 | line 47 ("Sensitivity analyses. On readmission, v0.1 was b…"), number 1 | -0.0152 | comparison.json comparisons[92] (J2, readmit_window, s5_final_fresh_head minus jev_base, ece).difference.estimate | -0.015238 | PASS |
| 143 | line 47 ("Sensitivity analyses. On readmission, v0.1 was b…"), number 2 | -0.0321 | comparison.json comparisons[92] (J2, readmit_window, s5_final_fresh_head minus jev_base, ece).difference.low | -0.032115 | PASS |
| 144 | line 47 ("Sensitivity analyses. On readmission, v0.1 was b…"), number 3 | 0.0027 | comparison.json comparisons[92] (J2, readmit_window, s5_final_fresh_head minus jev_base, ece).difference.high | 0.002694 | PASS |
| 145 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 1 | -0.4624 | comparison.json comparisons[101] (J3, pubmedqa_answer, jev minus laya_zeroshot, log_loss).difference.estimate | -0.462351 | PASS |
| 146 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 2 | -0.3933 | comparison.json comparisons[107] (J3, pubmedqa_yes_no, jev minus laya_zeroshot, log_loss).difference.estimate | -0.393333 | PASS |
| 147 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 3 | -0.1555 | comparison.json comparisons[113] (J3, readmit_window, jev minus laya_zeroshot, log_loss).difference.estimate | -0.155512 | PASS |
| 148 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 4 | -0.5785 | comparison.json comparisons[100] (J3, pubmedqa_answer, jev minus prior, log_loss).difference.estimate | -0.578540 | PASS |
| 149 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 5 | -0.4106 | comparison.json comparisons[106] (J3, pubmedqa_yes_no, jev minus prior, log_loss).difference.estimate | -0.410557 | PASS |
| 150 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 6 | -0.0912 | comparison.json comparisons[123] (J3, readmit_window, jev minus lightgbm, auroc_30d).difference.estimate | -0.091241 | PASS |
| 151 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 7 | 0.1334 | comparison.json comparisons[124] (J3, readmit_window, jev minus lightgbm, log_loss).difference.estimate | 0.133410 | PASS |
| 152 | line 48 ("J3 (Table 7). Jev's log loss was lower than that…"), number 8 | 0.0382 | comparison.json comparisons[125] (J3, readmit_window, jev minus lightgbm, ece).difference.estimate | 0.038218 | PASS |
| 153 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 1 | 28 | reported_zeros.json questions.pubmedqa_answer.jev.reported_zero_on_the_label | 28 | PASS |
| 154 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 2 | 500 | reported_zeros.json questions.pubmedqa_answer.jev.n | 500 | PASS |
| 155 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 3 | 223 | reported_zeros.json questions.readmit_window.jev.reported_zero_on_the_label | 223 | PASS |
| 156 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 4 | 6,998 | reported_zeros.json questions.readmit_window.jev.n | 6998 | PASS |
| 157 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 5 | 1 | reported_zeros.json questions.readmit_window.jev_base.reported_zero_on_the_label | 1 | PASS |
| 158 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 6 | 1.9845 | reported_zeros.json questions.pubmedqa_answer.jev.raw_log_loss_as_reported | 1.984529 | PASS |
| 159 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 7 | 2.4859 | reported_zeros.json questions.readmit_window.jev.raw_log_loss_as_reported | 2.485856 | PASS |
| 160 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 8 | 0.7757 | reported_zeros.json questions.pubmedqa_answer.jev.raw_log_loss_as_read | 0.775682 | PASS |
| 161 | line 49 ("Reported zeros (correction 3). Jev reported 0 fo…"), number 9 | 1.7966 | reported_zeros.json questions.readmit_window.jev.raw_log_loss_as_read | 1.796638 | PASS |
| 162 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 1 | 35,937 | comparison.json j4.jev_total.requests | 35937 | PASS |
| 163 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 2 | 22,351,346 | comparison.json j4.jev_total.input_tokens | 22351346 | PASS |
| 164 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 3 | $0.9388 | comparison.json j4.jev_total.dollars | 0.938757 | PASS |
| 165 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 4 | 228.9 | comparison.json j4.jev.pubmedqa_answer.latency_ms_median | 228.850000 | PASS |
| 166 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 5 | 231.8 | comparison.json j4.jev.readmit_window.latency_ms_median | 231.800000 | PASS |
| 167 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 6 | 0.9255 | timing_fiorillo.json questions.pubmedqa_answer.seconds_per_record_median | 0.925500 | PASS |
| 168 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 7 | 0.6094 | timing_fiorillo.json questions.readmit_window.seconds_per_record_median | 0.609400 | PASS |
| 169 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 8 | 4 | timing_fiorillo.json questions.pubmedqa_answer.threads | 4 | PASS |
| 170 | line 50 ("J4 (descriptive). The session's 35,937 Jev reque…"), number 9 | 1 | timing_fiorillo.json questions.pubmedqa_answer.batch | 1 | PASS |
| 171 | heading of Table 1. | 500 | comparison.json metrics.pubmedqa_answer.jev.n | 500 | PASS |
| 172 | Table 1, jev, Log loss, estimate | 0.5807 | comparison.json metrics.pubmedqa_answer.jev.log_loss.estimate | 0.580739 | PASS |
| 173 | Table 1, jev, Log loss, low | 0.5085 | comparison.json metrics.pubmedqa_answer.jev.log_loss.low | 0.508480 | PASS |
| 174 | Table 1, jev, Log loss, high | 0.6538 | comparison.json metrics.pubmedqa_answer.jev.log_loss.high | 0.653840 | PASS |
| 175 | Table 1, jev, Brier score, estimate | 0.3111 | comparison.json metrics.pubmedqa_answer.jev.brier.estimate | 0.311067 | PASS |
| 176 | Table 1, jev, Brier score, low | 0.2659 | comparison.json metrics.pubmedqa_answer.jev.brier.low | 0.265921 | PASS |
| 177 | Table 1, jev, Brier score, high | 0.3545 | comparison.json metrics.pubmedqa_answer.jev.brier.high | 0.354542 | PASS |
| 178 | Table 1, jev, ECE, estimate | 0.0467 | comparison.json metrics.pubmedqa_answer.jev.ece.estimate | 0.046674 | PASS |
| 179 | Table 1, jev, ECE, low | 0.0342 | comparison.json metrics.pubmedqa_answer.jev.ece.low | 0.034198 | PASS |
| 180 | Table 1, jev, ECE, high | 0.0834 | comparison.json metrics.pubmedqa_answer.jev.ece.high | 0.083402 | PASS |
| 181 | Table 1, jev, Accuracy, estimate | 0.7760 | comparison.json metrics.pubmedqa_answer.jev.accuracy.estimate | 0.776000 | PASS |
| 182 | Table 1, jev, Accuracy, low | 0.7400 | comparison.json metrics.pubmedqa_answer.jev.accuracy.low | 0.740000 | PASS |
| 183 | Table 1, jev, Accuracy, high | 0.8140 | comparison.json metrics.pubmedqa_answer.jev.accuracy.high | 0.814000 | PASS |
| 184 | Table 1, jev, Macro-F1, estimate | 0.6032 | comparison.json metrics.pubmedqa_answer.jev.macro_f1.estimate | 0.603236 | PASS |
| 185 | Table 1, jev, Macro-F1, low | 0.5664 | comparison.json metrics.pubmedqa_answer.jev.macro_f1.low | 0.566388 | PASS |
| 186 | Table 1, jev, Macro-F1, high | 0.6436 | comparison.json metrics.pubmedqa_answer.jev.macro_f1.high | 0.643580 | PASS |
| 187 | Table 1, jev-raw, Log loss, estimate | 0.7757 | comparison.json metrics.pubmedqa_answer.jev-raw.log_loss.estimate | 0.775674 | PASS |
| 188 | Table 1, jev-raw, Log loss, low | 0.6297 | comparison.json metrics.pubmedqa_answer.jev-raw.log_loss.low | 0.629729 | PASS |
| 189 | Table 1, jev-raw, Log loss, high | 0.9235 | comparison.json metrics.pubmedqa_answer.jev-raw.log_loss.high | 0.923469 | PASS |
| 190 | Table 1, jev-raw, Brier score, estimate | 0.3463 | comparison.json metrics.pubmedqa_answer.jev-raw.brier.estimate | 0.346268 | PASS |
| 191 | Table 1, jev-raw, Brier score, low | 0.2878 | comparison.json metrics.pubmedqa_answer.jev-raw.brier.low | 0.287798 | PASS |
| 192 | Table 1, jev-raw, Brier score, high | 0.4031 | comparison.json metrics.pubmedqa_answer.jev-raw.brier.high | 0.403074 | PASS |
| 193 | Table 1, jev-raw, ECE, estimate | 0.1444 | comparison.json metrics.pubmedqa_answer.jev-raw.ece.estimate | 0.144359 | PASS |
| 194 | Table 1, jev-raw, ECE, low | 0.1140 | comparison.json metrics.pubmedqa_answer.jev-raw.ece.low | 0.114018 | PASS |
| 195 | Table 1, jev-raw, ECE, high | 0.1780 | comparison.json metrics.pubmedqa_answer.jev-raw.ece.high | 0.177980 | PASS |
| 196 | Table 1, jev-raw, Accuracy, estimate | 0.7760 | comparison.json metrics.pubmedqa_answer.jev-raw.accuracy.estimate | 0.776000 | PASS |
| 197 | Table 1, jev-raw, Accuracy, low | 0.7400 | comparison.json metrics.pubmedqa_answer.jev-raw.accuracy.low | 0.740000 | PASS |
| 198 | Table 1, jev-raw, Accuracy, high | 0.8140 | comparison.json metrics.pubmedqa_answer.jev-raw.accuracy.high | 0.814000 | PASS |
| 199 | Table 1, jev-raw, Macro-F1, estimate | 0.6032 | comparison.json metrics.pubmedqa_answer.jev-raw.macro_f1.estimate | 0.603236 | PASS |
| 200 | Table 1, jev-raw, Macro-F1, low | 0.5664 | comparison.json metrics.pubmedqa_answer.jev-raw.macro_f1.low | 0.566388 | PASS |
| 201 | Table 1, jev-raw, Macro-F1, high | 0.6436 | comparison.json metrics.pubmedqa_answer.jev-raw.macro_f1.high | 0.643580 | PASS |
| 202 | Table 1, arm_laya, Log loss, estimate | 0.7428 | comparison.json metrics.pubmedqa_answer.arm_laya.log_loss.estimate | 0.742808 | PASS |
| 203 | Table 1, arm_laya, Log loss, low | 0.6698 | comparison.json metrics.pubmedqa_answer.arm_laya.log_loss.low | 0.669808 | PASS |
| 204 | Table 1, arm_laya, Log loss, high | 0.8164 | comparison.json metrics.pubmedqa_answer.arm_laya.log_loss.high | 0.816414 | PASS |
| 205 | Table 1, arm_laya, Brier score, estimate | 0.4138 | comparison.json metrics.pubmedqa_answer.arm_laya.brier.estimate | 0.413810 | PASS |
| 206 | Table 1, arm_laya, Brier score, low | 0.3686 | comparison.json metrics.pubmedqa_answer.arm_laya.brier.low | 0.368633 | PASS |
| 207 | Table 1, arm_laya, Brier score, high | 0.4582 | comparison.json metrics.pubmedqa_answer.arm_laya.brier.high | 0.458223 | PASS |
| 208 | Table 1, arm_laya, ECE, estimate | 0.0276 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.estimate | 0.027569 | PASS |
| 209 | Table 1, arm_laya, ECE, low | 0.0301 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.low | 0.030068 | PASS |
| 210 | Table 1, arm_laya, ECE, high | 0.0818 | comparison.json metrics.pubmedqa_answer.arm_laya.ece.high | 0.081787 | PASS |
| 211 | Table 1, arm_laya, Accuracy, estimate | 0.7140 | comparison.json metrics.pubmedqa_answer.arm_laya.accuracy.estimate | 0.714000 | PASS |
| 212 | Table 1, arm_laya, Accuracy, low | 0.6720 | comparison.json metrics.pubmedqa_answer.arm_laya.accuracy.low | 0.672000 | PASS |
| 213 | Table 1, arm_laya, Accuracy, high | 0.7560 | comparison.json metrics.pubmedqa_answer.arm_laya.accuracy.high | 0.756000 | PASS |
| 214 | Table 1, arm_laya, Macro-F1, estimate | 0.5005 | comparison.json metrics.pubmedqa_answer.arm_laya.macro_f1.estimate | 0.500519 | PASS |
| 215 | Table 1, arm_laya, Macro-F1, low | 0.4744 | comparison.json metrics.pubmedqa_answer.arm_laya.macro_f1.low | 0.474432 | PASS |
| 216 | Table 1, arm_laya, Macro-F1, high | 0.5258 | comparison.json metrics.pubmedqa_answer.arm_laya.macro_f1.high | 0.525804 | PASS |
| 217 | Table 1, arm_laya-raw, Log loss, estimate | 0.8749 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.log_loss.estimate | 0.874871 | PASS |
| 218 | Table 1, arm_laya-raw, Log loss, low | 0.7514 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.log_loss.low | 0.751419 | PASS |
| 219 | Table 1, arm_laya-raw, Log loss, high | 0.9975 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.log_loss.high | 0.997549 | PASS |
| 220 | Table 1, arm_laya-raw, Brier score, estimate | 0.4432 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.brier.estimate | 0.443163 | PASS |
| 221 | Table 1, arm_laya-raw, Brier score, low | 0.3824 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.brier.low | 0.382447 | PASS |
| 222 | Table 1, arm_laya-raw, Brier score, high | 0.5004 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.brier.high | 0.500358 | PASS |
| 223 | Table 1, arm_laya-raw, ECE, estimate | 0.1371 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.ece.estimate | 0.137079 | PASS |
| 224 | Table 1, arm_laya-raw, ECE, low | 0.1084 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.ece.low | 0.108353 | PASS |
| 225 | Table 1, arm_laya-raw, ECE, high | 0.1805 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.ece.high | 0.180494 | PASS |
| 226 | Table 1, arm_laya-raw, Accuracy, estimate | 0.7140 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.accuracy.estimate | 0.714000 | PASS |
| 227 | Table 1, arm_laya-raw, Accuracy, low | 0.6720 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.accuracy.low | 0.672000 | PASS |
| 228 | Table 1, arm_laya-raw, Accuracy, high | 0.7560 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.accuracy.high | 0.756000 | PASS |
| 229 | Table 1, arm_laya-raw, Macro-F1, estimate | 0.5005 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.macro_f1.estimate | 0.500519 | PASS |
| 230 | Table 1, arm_laya-raw, Macro-F1, low | 0.4744 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.macro_f1.low | 0.474432 | PASS |
| 231 | Table 1, arm_laya-raw, Macro-F1, high | 0.5258 | comparison.json metrics.pubmedqa_answer.arm_laya-raw.macro_f1.high | 0.525804 | PASS |
| 232 | Table 1, s5_final_fresh_head, Log loss, estimate | 0.7248 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.log_loss.estimate | 0.724769 | PASS |
| 233 | Table 1, s5_final_fresh_head, Log loss, low | 0.6496 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.log_loss.low | 0.649557 | PASS |
| 234 | Table 1, s5_final_fresh_head, Log loss, high | 0.8011 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.log_loss.high | 0.801055 | PASS |
| 235 | Table 1, s5_final_fresh_head, Brier score, estimate | 0.4075 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.brier.estimate | 0.407495 | PASS |
| 236 | Table 1, s5_final_fresh_head, Brier score, low | 0.3607 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.brier.low | 0.360747 | PASS |
| 237 | Table 1, s5_final_fresh_head, Brier score, high | 0.4545 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.brier.high | 0.454491 | PASS |
| 238 | Table 1, s5_final_fresh_head, ECE, estimate | 0.0548 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.ece.estimate | 0.054821 | PASS |
| 239 | Table 1, s5_final_fresh_head, ECE, low | 0.0400 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.ece.low | 0.040026 | PASS |
| 240 | Table 1, s5_final_fresh_head, ECE, high | 0.1008 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.ece.high | 0.100769 | PASS |
| 241 | Table 1, s5_final_fresh_head, Accuracy, estimate | 0.7120 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.accuracy.estimate | 0.712000 | PASS |
| 242 | Table 1, s5_final_fresh_head, Accuracy, low | 0.6720 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.accuracy.low | 0.672000 | PASS |
| 243 | Table 1, s5_final_fresh_head, Accuracy, high | 0.7520 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.accuracy.high | 0.752000 | PASS |
| 244 | Table 1, s5_final_fresh_head, Macro-F1, estimate | 0.4998 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.macro_f1.estimate | 0.499774 | PASS |
| 245 | Table 1, s5_final_fresh_head, Macro-F1, low | 0.4747 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.macro_f1.low | 0.474723 | PASS |
| 246 | Table 1, s5_final_fresh_head, Macro-F1, high | 0.5242 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head.macro_f1.high | 0.524230 | PASS |
| 247 | Table 1, s5_final_fresh_head-raw, Log loss, estimate | 0.7949 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.log_loss.estimate | 0.794896 | PASS |
| 248 | Table 1, s5_final_fresh_head-raw, Log loss, low | 0.6854 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.log_loss.low | 0.685423 | PASS |
| 249 | Table 1, s5_final_fresh_head-raw, Log loss, high | 0.9013 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.log_loss.high | 0.901291 | PASS |
| 250 | Table 1, s5_final_fresh_head-raw, Brier score, estimate | 0.4294 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.brier.estimate | 0.429352 | PASS |
| 251 | Table 1, s5_final_fresh_head-raw, Brier score, low | 0.3728 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.brier.low | 0.372793 | PASS |
| 252 | Table 1, s5_final_fresh_head-raw, Brier score, high | 0.4872 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.brier.high | 0.487246 | PASS |
| 253 | Table 1, s5_final_fresh_head-raw, ECE, estimate | 0.1210 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.ece.estimate | 0.121047 | PASS |
| 254 | Table 1, s5_final_fresh_head-raw, ECE, low | 0.0961 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.ece.low | 0.096073 | PASS |
| 255 | Table 1, s5_final_fresh_head-raw, ECE, high | 0.1657 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.ece.high | 0.165669 | PASS |
| 256 | Table 1, s5_final_fresh_head-raw, Accuracy, estimate | 0.7120 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.accuracy.estimate | 0.712000 | PASS |
| 257 | Table 1, s5_final_fresh_head-raw, Accuracy, low | 0.6720 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.accuracy.low | 0.672000 | PASS |
| 258 | Table 1, s5_final_fresh_head-raw, Accuracy, high | 0.7520 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.accuracy.high | 0.752000 | PASS |
| 259 | Table 1, s5_final_fresh_head-raw, Macro-F1, estimate | 0.4998 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.macro_f1.estimate | 0.499774 | PASS |
| 260 | Table 1, s5_final_fresh_head-raw, Macro-F1, low | 0.4747 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.macro_f1.low | 0.474723 | PASS |
| 261 | Table 1, s5_final_fresh_head-raw, Macro-F1, high | 0.5242 | comparison.json metrics.pubmedqa_answer.s5_final_fresh_head-raw.macro_f1.high | 0.524230 | PASS |
| 262 | Table 1, laya_zeroshot, Log loss, estimate | 1.0431 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.log_loss.estimate | 1.043090 | PASS |
| 263 | Table 1, laya_zeroshot, Log loss, low | 1.0207 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.log_loss.low | 1.020660 | PASS |
| 264 | Table 1, laya_zeroshot, Log loss, high | 1.0674 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.log_loss.high | 1.067394 | PASS |
| 265 | Table 1, laya_zeroshot, Brier score, estimate | 0.6250 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.brier.estimate | 0.624971 | PASS |
| 266 | Table 1, laya_zeroshot, Brier score, low | 0.6098 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.brier.low | 0.609806 | PASS |
| 267 | Table 1, laya_zeroshot, Brier score, high | 0.6418 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.brier.high | 0.641753 | PASS |
| 268 | Table 1, laya_zeroshot, ECE, estimate | 0.0797 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.ece.estimate | 0.079733 | PASS |
| 269 | Table 1, laya_zeroshot, ECE, low | 0.0440 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.ece.low | 0.044014 | PASS |
| 270 | Table 1, laya_zeroshot, ECE, high | 0.1208 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.ece.high | 0.120805 | PASS |
| 271 | Table 1, laya_zeroshot, Accuracy, estimate | 0.5140 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.accuracy.estimate | 0.514000 | PASS |
| 272 | Table 1, laya_zeroshot, Accuracy, low | 0.4700 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.accuracy.low | 0.470000 | PASS |
| 273 | Table 1, laya_zeroshot, Accuracy, high | 0.5520 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.accuracy.high | 0.552000 | PASS |
| 274 | Table 1, laya_zeroshot, Macro-F1, estimate | 0.2889 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.macro_f1.estimate | 0.288858 | PASS |
| 275 | Table 1, laya_zeroshot, Macro-F1, low | 0.2518 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.macro_f1.low | 0.251825 | PASS |
| 276 | Table 1, laya_zeroshot, Macro-F1, high | 0.3267 | comparison.json metrics.pubmedqa_answer.laya_zeroshot.macro_f1.high | 0.326688 | PASS |
| 277 | Table 1, laya_zeroshot-raw, Log loss, estimate | 1.3564 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.log_loss.estimate | 1.356408 | PASS |
| 278 | Table 1, laya_zeroshot-raw, Log loss, low | 1.2452 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.log_loss.low | 1.245174 | PASS |
| 279 | Table 1, laya_zeroshot-raw, Log loss, high | 1.4722 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.log_loss.high | 1.472220 | PASS |
| 280 | Table 1, laya_zeroshot-raw, Brier score, estimate | 0.7193 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.brier.estimate | 0.719333 | PASS |
| 281 | Table 1, laya_zeroshot-raw, Brier score, low | 0.6627 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.brier.low | 0.662682 | PASS |
| 282 | Table 1, laya_zeroshot-raw, Brier score, high | 0.7802 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.brier.high | 0.780247 | PASS |
| 283 | Table 1, laya_zeroshot-raw, ECE, estimate | 0.2458 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.ece.estimate | 0.245836 | PASS |
| 284 | Table 1, laya_zeroshot-raw, ECE, low | 0.2078 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.ece.low | 0.207840 | PASS |
| 285 | Table 1, laya_zeroshot-raw, ECE, high | 0.2932 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.ece.high | 0.293221 | PASS |
| 286 | Table 1, laya_zeroshot-raw, Accuracy, estimate | 0.5140 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.accuracy.estimate | 0.514000 | PASS |
| 287 | Table 1, laya_zeroshot-raw, Accuracy, low | 0.4700 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.accuracy.low | 0.470000 | PASS |
| 288 | Table 1, laya_zeroshot-raw, Accuracy, high | 0.5520 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.accuracy.high | 0.552000 | PASS |
| 289 | Table 1, laya_zeroshot-raw, Macro-F1, estimate | 0.2889 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.macro_f1.estimate | 0.288858 | PASS |
| 290 | Table 1, laya_zeroshot-raw, Macro-F1, low | 0.2518 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.macro_f1.low | 0.251825 | PASS |
| 291 | Table 1, laya_zeroshot-raw, Macro-F1, high | 0.3267 | comparison.json metrics.pubmedqa_answer.laya_zeroshot-raw.macro_f1.high | 0.326688 | PASS |
| 292 | Table 1, prior, Log loss, estimate | 1.1593 | comparison.json metrics.pubmedqa_answer.prior.log_loss.estimate | 1.159279 | PASS |
| 293 | Table 1, prior, Log loss, low | 1.0401 | comparison.json metrics.pubmedqa_answer.prior.log_loss.low | 1.040141 | PASS |
| 294 | Table 1, prior, Log loss, high | 1.2920 | comparison.json metrics.pubmedqa_answer.prior.log_loss.high | 1.292050 | PASS |
| 295 | Table 1, prior, Brier score, estimate | 0.5855 | comparison.json metrics.pubmedqa_answer.prior.brier.estimate | 0.585499 | PASS |
| 296 | Table 1, prior, Brier score, low | 0.5503 | comparison.json metrics.pubmedqa_answer.prior.brier.low | 0.550341 | PASS |
| 297 | Table 1, prior, Brier score, high | 0.6208 | comparison.json metrics.pubmedqa_answer.prior.brier.high | 0.620792 | PASS |
| 298 | Table 1, prior, ECE, estimate | 0.0646 | comparison.json metrics.pubmedqa_answer.prior.ece.estimate | 0.064627 | PASS |
| 299 | Table 1, prior, ECE, low | 0.0226 | comparison.json metrics.pubmedqa_answer.prior.ece.low | 0.022627 | PASS |
| 300 | Table 1, prior, ECE, high | 0.1086 | comparison.json metrics.pubmedqa_answer.prior.ece.high | 0.108627 | PASS |
| 301 | Table 1, prior, Accuracy, estimate | 0.5520 | comparison.json metrics.pubmedqa_answer.prior.accuracy.estimate | 0.552000 | PASS |
| 302 | Table 1, prior, Accuracy, low | 0.5080 | comparison.json metrics.pubmedqa_answer.prior.accuracy.low | 0.508000 | PASS |
| 303 | Table 1, prior, Accuracy, high | 0.5940 | comparison.json metrics.pubmedqa_answer.prior.accuracy.high | 0.594000 | PASS |
| 304 | Table 1, prior, Macro-F1, estimate | 0.2371 | comparison.json metrics.pubmedqa_answer.prior.macro_f1.estimate | 0.237113 | PASS |
| 305 | Table 1, prior, Macro-F1, low | 0.2246 | comparison.json metrics.pubmedqa_answer.prior.macro_f1.low | 0.224580 | PASS |
| 306 | Table 1, prior, Macro-F1, high | 0.2484 | comparison.json metrics.pubmedqa_answer.prior.macro_f1.high | 0.248432 | PASS |
| 307 | heading of Table 2. | 445 | comparison.json metrics.pubmedqa_yes_no.jev.n | 445 | PASS |
| 308 | Table 2, jev, Log loss, estimate | 0.2534 | comparison.json metrics.pubmedqa_yes_no.jev.log_loss.estimate | 0.253398 | PASS |
| 309 | Table 2, jev, Log loss, low | 0.2060 | comparison.json metrics.pubmedqa_yes_no.jev.log_loss.low | 0.205989 | PASS |
| 310 | Table 2, jev, Log loss, high | 0.3065 | comparison.json metrics.pubmedqa_yes_no.jev.log_loss.high | 0.306524 | PASS |
| 311 | Table 2, jev, Brier score, estimate | 0.1402 | comparison.json metrics.pubmedqa_yes_no.jev.brier.estimate | 0.140160 | PASS |
| 312 | Table 2, jev, Brier score, low | 0.1069 | comparison.json metrics.pubmedqa_yes_no.jev.brier.low | 0.106883 | PASS |
| 313 | Table 2, jev, Brier score, high | 0.1783 | comparison.json metrics.pubmedqa_yes_no.jev.brier.high | 0.178337 | PASS |
| 314 | Table 2, jev, ECE, estimate | 0.0461 | comparison.json metrics.pubmedqa_yes_no.jev.ece.estimate | 0.046098 | PASS |
| 315 | Table 2, jev, ECE, low | 0.0318 | comparison.json metrics.pubmedqa_yes_no.jev.ece.low | 0.031803 | PASS |
| 316 | Table 2, jev, ECE, high | 0.0721 | comparison.json metrics.pubmedqa_yes_no.jev.ece.high | 0.072084 | PASS |
| 317 | Table 2, jev, Accuracy, estimate | 0.9101 | comparison.json metrics.pubmedqa_yes_no.jev.accuracy.estimate | 0.910112 | PASS |
| 318 | Table 2, jev, Accuracy, low | 0.8831 | comparison.json metrics.pubmedqa_yes_no.jev.accuracy.low | 0.883146 | PASS |
| 319 | Table 2, jev, Accuracy, high | 0.9348 | comparison.json metrics.pubmedqa_yes_no.jev.accuracy.high | 0.934831 | PASS |
| 320 | Table 2, jev, Macro-F1, estimate | 0.9048 | comparison.json metrics.pubmedqa_yes_no.jev.macro_f1.estimate | 0.904813 | PASS |
| 321 | Table 2, jev, Macro-F1, low | 0.8757 | comparison.json metrics.pubmedqa_yes_no.jev.macro_f1.low | 0.875729 | PASS |
| 322 | Table 2, jev, Macro-F1, high | 0.9315 | comparison.json metrics.pubmedqa_yes_no.jev.macro_f1.high | 0.931517 | PASS |
| 323 | Table 2, jev-raw, Log loss, estimate | 0.3225 | comparison.json metrics.pubmedqa_yes_no.jev-raw.log_loss.estimate | 0.322464 | PASS |
| 324 | Table 2, jev-raw, Log loss, low | 0.2266 | comparison.json metrics.pubmedqa_yes_no.jev-raw.log_loss.low | 0.226620 | PASS |
| 325 | Table 2, jev-raw, Log loss, high | 0.4288 | comparison.json metrics.pubmedqa_yes_no.jev-raw.log_loss.high | 0.428796 | PASS |
| 326 | Table 2, jev-raw, Brier score, estimate | 0.1487 | comparison.json metrics.pubmedqa_yes_no.jev-raw.brier.estimate | 0.148749 | PASS |
| 327 | Table 2, jev-raw, Brier score, low | 0.1070 | comparison.json metrics.pubmedqa_yes_no.jev-raw.brier.low | 0.106959 | PASS |
| 328 | Table 2, jev-raw, Brier score, high | 0.1949 | comparison.json metrics.pubmedqa_yes_no.jev-raw.brier.high | 0.194912 | PASS |
| 329 | Table 2, jev-raw, ECE, estimate | 0.0626 | comparison.json metrics.pubmedqa_yes_no.jev-raw.ece.estimate | 0.062588 | PASS |
| 330 | Table 2, jev-raw, ECE, low | 0.0420 | comparison.json metrics.pubmedqa_yes_no.jev-raw.ece.low | 0.042026 | PASS |
| 331 | Table 2, jev-raw, ECE, high | 0.0898 | comparison.json metrics.pubmedqa_yes_no.jev-raw.ece.high | 0.089757 | PASS |
| 332 | Table 2, jev-raw, Accuracy, estimate | 0.9101 | comparison.json metrics.pubmedqa_yes_no.jev-raw.accuracy.estimate | 0.910112 | PASS |
| 333 | Table 2, jev-raw, Accuracy, low | 0.8831 | comparison.json metrics.pubmedqa_yes_no.jev-raw.accuracy.low | 0.883146 | PASS |
| 334 | Table 2, jev-raw, Accuracy, high | 0.9348 | comparison.json metrics.pubmedqa_yes_no.jev-raw.accuracy.high | 0.934831 | PASS |
| 335 | Table 2, jev-raw, Macro-F1, estimate | 0.9048 | comparison.json metrics.pubmedqa_yes_no.jev-raw.macro_f1.estimate | 0.904813 | PASS |
| 336 | Table 2, jev-raw, Macro-F1, low | 0.8757 | comparison.json metrics.pubmedqa_yes_no.jev-raw.macro_f1.low | 0.875729 | PASS |
| 337 | Table 2, jev-raw, Macro-F1, high | 0.9315 | comparison.json metrics.pubmedqa_yes_no.jev-raw.macro_f1.high | 0.931517 | PASS |
| 338 | Table 2, arm_laya, Log loss, estimate | 0.4412 | comparison.json metrics.pubmedqa_yes_no.arm_laya.log_loss.estimate | 0.441179 | PASS |
| 339 | Table 2, arm_laya, Log loss, low | 0.3966 | comparison.json metrics.pubmedqa_yes_no.arm_laya.log_loss.low | 0.396630 | PASS |
| 340 | Table 2, arm_laya, Log loss, high | 0.4839 | comparison.json metrics.pubmedqa_yes_no.arm_laya.log_loss.high | 0.483858 | PASS |
| 341 | Table 2, arm_laya, Brier score, estimate | 0.2833 | comparison.json metrics.pubmedqa_yes_no.arm_laya.brier.estimate | 0.283342 | PASS |
| 342 | Table 2, arm_laya, Brier score, low | 0.2475 | comparison.json metrics.pubmedqa_yes_no.arm_laya.brier.low | 0.247459 | PASS |
| 343 | Table 2, arm_laya, Brier score, high | 0.3176 | comparison.json metrics.pubmedqa_yes_no.arm_laya.brier.high | 0.317643 | PASS |
| 344 | Table 2, arm_laya, ECE, estimate | 0.0439 | comparison.json metrics.pubmedqa_yes_no.arm_laya.ece.estimate | 0.043860 | PASS |
| 345 | Table 2, arm_laya, ECE, low | 0.0329 | comparison.json metrics.pubmedqa_yes_no.arm_laya.ece.low | 0.032935 | PASS |
| 346 | Table 2, arm_laya, ECE, high | 0.0850 | comparison.json metrics.pubmedqa_yes_no.arm_laya.ece.high | 0.085006 | PASS |
| 347 | Table 2, arm_laya, Accuracy, estimate | 0.8022 | comparison.json metrics.pubmedqa_yes_no.arm_laya.accuracy.estimate | 0.802247 | PASS |
| 348 | Table 2, arm_laya, Accuracy, low | 0.7640 | comparison.json metrics.pubmedqa_yes_no.arm_laya.accuracy.low | 0.764045 | PASS |
| 349 | Table 2, arm_laya, Accuracy, high | 0.8382 | comparison.json metrics.pubmedqa_yes_no.arm_laya.accuracy.high | 0.838202 | PASS |
| 350 | Table 2, arm_laya, Macro-F1, estimate | 0.7977 | comparison.json metrics.pubmedqa_yes_no.arm_laya.macro_f1.estimate | 0.797660 | PASS |
| 351 | Table 2, arm_laya, Macro-F1, low | 0.7597 | comparison.json metrics.pubmedqa_yes_no.arm_laya.macro_f1.low | 0.759661 | PASS |
| 352 | Table 2, arm_laya, Macro-F1, high | 0.8329 | comparison.json metrics.pubmedqa_yes_no.arm_laya.macro_f1.high | 0.832918 | PASS |
| 353 | Table 2, arm_laya-raw, Log loss, estimate | 0.4616 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.log_loss.estimate | 0.461604 | PASS |
| 354 | Table 2, arm_laya-raw, Log loss, low | 0.3906 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.log_loss.low | 0.390638 | PASS |
| 355 | Table 2, arm_laya-raw, Log loss, high | 0.5327 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.log_loss.high | 0.532666 | PASS |
| 356 | Table 2, arm_laya-raw, Brier score, estimate | 0.2934 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.brier.estimate | 0.293360 | PASS |
| 357 | Table 2, arm_laya-raw, Brier score, low | 0.2460 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.brier.low | 0.245980 | PASS |
| 358 | Table 2, arm_laya-raw, Brier score, high | 0.3412 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.brier.high | 0.341177 | PASS |
| 359 | Table 2, arm_laya-raw, ECE, estimate | 0.0769 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.ece.estimate | 0.076881 | PASS |
| 360 | Table 2, arm_laya-raw, ECE, low | 0.0552 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.ece.low | 0.055209 | PASS |
| 361 | Table 2, arm_laya-raw, ECE, high | 0.1130 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.ece.high | 0.112978 | PASS |
| 362 | Table 2, arm_laya-raw, Accuracy, estimate | 0.8022 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.accuracy.estimate | 0.802247 | PASS |
| 363 | Table 2, arm_laya-raw, Accuracy, low | 0.7640 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.accuracy.low | 0.764045 | PASS |
| 364 | Table 2, arm_laya-raw, Accuracy, high | 0.8382 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.accuracy.high | 0.838202 | PASS |
| 365 | Table 2, arm_laya-raw, Macro-F1, estimate | 0.7977 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.macro_f1.estimate | 0.797660 | PASS |
| 366 | Table 2, arm_laya-raw, Macro-F1, low | 0.7597 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.macro_f1.low | 0.759661 | PASS |
| 367 | Table 2, arm_laya-raw, Macro-F1, high | 0.8329 | comparison.json metrics.pubmedqa_yes_no.arm_laya-raw.macro_f1.high | 0.832918 | PASS |
| 368 | Table 2, s5_final_fresh_head, Log loss, estimate | 0.4280 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.log_loss.estimate | 0.428010 | PASS |
| 369 | Table 2, s5_final_fresh_head, Log loss, low | 0.3758 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.log_loss.low | 0.375766 | PASS |
| 370 | Table 2, s5_final_fresh_head, Log loss, high | 0.4847 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.log_loss.high | 0.484711 | PASS |
| 371 | Table 2, s5_final_fresh_head, Brier score, estimate | 0.2765 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.brier.estimate | 0.276471 | PASS |
| 372 | Table 2, s5_final_fresh_head, Brier score, low | 0.2365 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.brier.low | 0.236527 | PASS |
| 373 | Table 2, s5_final_fresh_head, Brier score, high | 0.3182 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.brier.high | 0.318194 | PASS |
| 374 | Table 2, s5_final_fresh_head, ECE, estimate | 0.0495 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.ece.estimate | 0.049524 | PASS |
| 375 | Table 2, s5_final_fresh_head, ECE, low | 0.0325 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.ece.low | 0.032506 | PASS |
| 376 | Table 2, s5_final_fresh_head, ECE, high | 0.0867 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.ece.high | 0.086689 | PASS |
| 377 | Table 2, s5_final_fresh_head, Accuracy, estimate | 0.8000 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.accuracy.estimate | 0.800000 | PASS |
| 378 | Table 2, s5_final_fresh_head, Accuracy, low | 0.7640 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.accuracy.low | 0.764045 | PASS |
| 379 | Table 2, s5_final_fresh_head, Accuracy, high | 0.8360 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.accuracy.high | 0.835955 | PASS |
| 380 | Table 2, s5_final_fresh_head, Macro-F1, estimate | 0.7972 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.macro_f1.estimate | 0.797231 | PASS |
| 381 | Table 2, s5_final_fresh_head, Macro-F1, low | 0.7602 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.macro_f1.low | 0.760245 | PASS |
| 382 | Table 2, s5_final_fresh_head, Macro-F1, high | 0.8343 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head.macro_f1.high | 0.834340 | PASS |
| 383 | Table 2, s5_final_fresh_head-raw, Log loss, estimate | 0.4667 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.log_loss.estimate | 0.466695 | PASS |
| 384 | Table 2, s5_final_fresh_head-raw, Log loss, low | 0.3940 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.log_loss.low | 0.393977 | PASS |
| 385 | Table 2, s5_final_fresh_head-raw, Log loss, high | 0.5484 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.log_loss.high | 0.548395 | PASS |
| 386 | Table 2, s5_final_fresh_head-raw, Brier score, estimate | 0.2912 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.brier.estimate | 0.291206 | PASS |
| 387 | Table 2, s5_final_fresh_head-raw, Brier score, low | 0.2433 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.brier.low | 0.243292 | PASS |
| 388 | Table 2, s5_final_fresh_head-raw, Brier score, high | 0.3416 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.brier.high | 0.341570 | PASS |
| 389 | Table 2, s5_final_fresh_head-raw, ECE, estimate | 0.0821 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.ece.estimate | 0.082108 | PASS |
| 390 | Table 2, s5_final_fresh_head-raw, ECE, low | 0.0579 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.ece.low | 0.057899 | PASS |
| 391 | Table 2, s5_final_fresh_head-raw, ECE, high | 0.1210 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.ece.high | 0.121047 | PASS |
| 392 | Table 2, s5_final_fresh_head-raw, Accuracy, estimate | 0.8000 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.accuracy.estimate | 0.800000 | PASS |
| 393 | Table 2, s5_final_fresh_head-raw, Accuracy, low | 0.7640 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.accuracy.low | 0.764045 | PASS |
| 394 | Table 2, s5_final_fresh_head-raw, Accuracy, high | 0.8360 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.accuracy.high | 0.835955 | PASS |
| 395 | Table 2, s5_final_fresh_head-raw, Macro-F1, estimate | 0.7972 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.macro_f1.estimate | 0.797231 | PASS |
| 396 | Table 2, s5_final_fresh_head-raw, Macro-F1, low | 0.7602 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.macro_f1.low | 0.760245 | PASS |
| 397 | Table 2, s5_final_fresh_head-raw, Macro-F1, high | 0.8343 | comparison.json metrics.pubmedqa_yes_no.s5_final_fresh_head-raw.macro_f1.high | 0.834340 | PASS |
| 398 | Table 2, laya_zeroshot, Log loss, estimate | 0.6467 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.log_loss.estimate | 0.646730 | PASS |
| 399 | Table 2, laya_zeroshot, Log loss, low | 0.6220 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.log_loss.low | 0.622034 | PASS |
| 400 | Table 2, laya_zeroshot, Log loss, high | 0.6734 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.log_loss.high | 0.673382 | PASS |
| 401 | Table 2, laya_zeroshot, Brier score, estimate | 0.4551 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.brier.estimate | 0.455114 | PASS |
| 402 | Table 2, laya_zeroshot, Brier score, low | 0.4314 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.brier.low | 0.431359 | PASS |
| 403 | Table 2, laya_zeroshot, Brier score, high | 0.4808 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.brier.high | 0.480776 | PASS |
| 404 | Table 2, laya_zeroshot, ECE, estimate | 0.0391 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.ece.estimate | 0.039072 | PASS |
| 405 | Table 2, laya_zeroshot, ECE, low | 0.0206 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.ece.low | 0.020605 | PASS |
| 406 | Table 2, laya_zeroshot, ECE, high | 0.0861 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.ece.high | 0.086112 | PASS |
| 407 | Table 2, laya_zeroshot, Accuracy, estimate | 0.6382 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.accuracy.estimate | 0.638202 | PASS |
| 408 | Table 2, laya_zeroshot, Accuracy, low | 0.5933 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.accuracy.low | 0.593258 | PASS |
| 409 | Table 2, laya_zeroshot, Accuracy, high | 0.6831 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.accuracy.high | 0.683146 | PASS |
| 410 | Table 2, laya_zeroshot, Macro-F1, estimate | 0.4550 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.macro_f1.estimate | 0.455009 | PASS |
| 411 | Table 2, laya_zeroshot, Macro-F1, low | 0.4145 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.macro_f1.low | 0.414476 | PASS |
| 412 | Table 2, laya_zeroshot, Macro-F1, high | 0.4958 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot.macro_f1.high | 0.495765 | PASS |
| 413 | Table 2, laya_zeroshot-raw, Log loss, estimate | 1.0421 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.log_loss.estimate | 1.042131 | PASS |
| 414 | Table 2, laya_zeroshot-raw, Log loss, low | 0.9081 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.log_loss.low | 0.908059 | PASS |
| 415 | Table 2, laya_zeroshot-raw, Log loss, high | 1.1714 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.log_loss.high | 1.171424 | PASS |
| 416 | Table 2, laya_zeroshot-raw, Brier score, estimate | 0.6138 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.brier.estimate | 0.613832 | PASS |
| 417 | Table 2, laya_zeroshot-raw, Brier score, low | 0.5403 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.brier.low | 0.540255 | PASS |
| 418 | Table 2, laya_zeroshot-raw, Brier score, high | 0.6912 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.brier.high | 0.691242 | PASS |
| 419 | Table 2, laya_zeroshot-raw, ECE, estimate | 0.2829 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.ece.estimate | 0.282886 | PASS |
| 420 | Table 2, laya_zeroshot-raw, ECE, low | 0.2399 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.ece.low | 0.239901 | PASS |
| 421 | Table 2, laya_zeroshot-raw, ECE, high | 0.3319 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.ece.high | 0.331948 | PASS |
| 422 | Table 2, laya_zeroshot-raw, Accuracy, estimate | 0.6382 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.accuracy.estimate | 0.638202 | PASS |
| 423 | Table 2, laya_zeroshot-raw, Accuracy, low | 0.5933 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.accuracy.low | 0.593258 | PASS |
| 424 | Table 2, laya_zeroshot-raw, Accuracy, high | 0.6831 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.accuracy.high | 0.683146 | PASS |
| 425 | Table 2, laya_zeroshot-raw, Macro-F1, estimate | 0.4550 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.macro_f1.estimate | 0.455009 | PASS |
| 426 | Table 2, laya_zeroshot-raw, Macro-F1, low | 0.4145 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.macro_f1.low | 0.414476 | PASS |
| 427 | Table 2, laya_zeroshot-raw, Macro-F1, high | 0.4958 | comparison.json metrics.pubmedqa_yes_no.laya_zeroshot-raw.macro_f1.high | 0.495765 | PASS |
| 428 | Table 2, prior, Log loss, estimate | 0.6640 | comparison.json metrics.pubmedqa_yes_no.prior.log_loss.estimate | 0.663954 | PASS |
| 429 | Table 2, prior, Log loss, low | 0.6419 | comparison.json metrics.pubmedqa_yes_no.prior.log_loss.low | 0.641887 | PASS |
| 430 | Table 2, prior, Log loss, high | 0.6860 | comparison.json metrics.pubmedqa_yes_no.prior.log_loss.high | 0.686021 | PASS |
| 431 | Table 2, prior, Brier score, estimate | 0.4711 | comparison.json metrics.pubmedqa_yes_no.prior.brier.estimate | 0.471092 | PASS |
| 432 | Table 2, prior, Brier score, low | 0.4495 | comparison.json metrics.pubmedqa_yes_no.prior.brier.low | 0.449458 | PASS |
| 433 | Table 2, prior, Brier score, high | 0.4927 | comparison.json metrics.pubmedqa_yes_no.prior.brier.high | 0.492726 | PASS |
| 434 | Table 2, prior, ECE, estimate | 0.0001 | comparison.json metrics.pubmedqa_yes_no.prior.ece.estimate | 0.000116 | PASS |
| 435 | Table 2, prior, ECE, low | 0.0001 | comparison.json metrics.pubmedqa_yes_no.prior.ece.low | 0.000116 | PASS |
| 436 | Table 2, prior, ECE, high | 0.0516 | comparison.json metrics.pubmedqa_yes_no.prior.ece.high | 0.051570 | PASS |
| 437 | Table 2, prior, Accuracy, estimate | 0.6202 | comparison.json metrics.pubmedqa_yes_no.prior.accuracy.estimate | 0.620225 | PASS |
| 438 | Table 2, prior, Accuracy, low | 0.5753 | comparison.json metrics.pubmedqa_yes_no.prior.accuracy.low | 0.575281 | PASS |
| 439 | Table 2, prior, Accuracy, high | 0.6652 | comparison.json metrics.pubmedqa_yes_no.prior.accuracy.high | 0.665169 | PASS |
| 440 | Table 2, prior, Macro-F1, estimate | 0.3828 | comparison.json metrics.pubmedqa_yes_no.prior.macro_f1.estimate | 0.382802 | PASS |
| 441 | Table 2, prior, Macro-F1, low | 0.3652 | comparison.json metrics.pubmedqa_yes_no.prior.macro_f1.low | 0.365193 | PASS |
| 442 | Table 2, prior, Macro-F1, high | 0.3995 | comparison.json metrics.pubmedqa_yes_no.prior.macro_f1.high | 0.399460 | PASS |
| 443 | heading of Table 3. | 6,998 | comparison.json metrics.readmit_window.jev.n | 6998 | PASS |
| 444 | Table 3, jev, Log loss, estimate | 0.9734 | comparison.json metrics.readmit_window.jev.log_loss.estimate | 0.973386 | PASS |
| 445 | Table 3, jev, Log loss, low | 0.9618 | comparison.json metrics.readmit_window.jev.log_loss.low | 0.961762 | PASS |
| 446 | Table 3, jev, Log loss, high | 0.9856 | comparison.json metrics.readmit_window.jev.log_loss.high | 0.985620 | PASS |
| 447 | Table 3, jev, Brier score, estimate | 0.5690 | comparison.json metrics.readmit_window.jev.brier.estimate | 0.569027 | PASS |
| 448 | Table 3, jev, Brier score, low | 0.5608 | comparison.json metrics.readmit_window.jev.brier.low | 0.560843 | PASS |
| 449 | Table 3, jev, Brier score, high | 0.5775 | comparison.json metrics.readmit_window.jev.brier.high | 0.577458 | PASS |
| 450 | Table 3, jev, ECE, estimate | 0.0448 | comparison.json metrics.readmit_window.jev.ece.estimate | 0.044776 | PASS |
| 451 | Table 3, jev, ECE, low | 0.0333 | comparison.json metrics.readmit_window.jev.ece.low | 0.033281 | PASS |
| 452 | Table 3, jev, ECE, high | 0.0559 | comparison.json metrics.readmit_window.jev.ece.high | 0.055863 | PASS |
| 453 | Table 3, jev, Accuracy, estimate | 0.5942 | comparison.json metrics.readmit_window.jev.accuracy.estimate | 0.594170 | PASS |
| 454 | Table 3, jev, Accuracy, low | 0.5829 | comparison.json metrics.readmit_window.jev.accuracy.low | 0.582877 | PASS |
| 455 | Table 3, jev, Accuracy, high | 0.6047 | comparison.json metrics.readmit_window.jev.accuracy.high | 0.604744 | PASS |
| 456 | Table 3, jev, Macro-F1, estimate | 0.2485 | comparison.json metrics.readmit_window.jev.macro_f1.estimate | 0.248476 | PASS |
| 457 | Table 3, jev, Macro-F1, low | 0.2455 | comparison.json metrics.readmit_window.jev.macro_f1.low | 0.245493 | PASS |
| 458 | Table 3, jev, Macro-F1, high | 0.2512 | comparison.json metrics.readmit_window.jev.macro_f1.high | 0.251232 | PASS |
| 459 | Table 3, jev, Macro-F1, decision weights, estimate | 0.3518 | comparison.json metrics.readmit_window.jev.macro_f1_tuned.estimate | 0.351789 | PASS |
| 460 | Table 3, jev, Macro-F1, decision weights, low | 0.3394 | comparison.json metrics.readmit_window.jev.macro_f1_tuned.low | 0.339393 | PASS |
| 461 | Table 3, jev, Macro-F1, decision weights, high | 0.3646 | comparison.json metrics.readmit_window.jev.macro_f1_tuned.high | 0.364585 | PASS |
| 462 | Table 3, jev, Quadratic weighted kappa, estimate | 0.0000 | comparison.json metrics.readmit_window.jev.quadratic_weighted_kappa.estimate | 0.000000 | PASS |
| 463 | Table 3, jev, Quadratic weighted kappa, low | 0.0000 | comparison.json metrics.readmit_window.jev.quadratic_weighted_kappa.low | 0.000000 | PASS |
| 464 | Table 3, jev, Quadratic weighted kappa, high | 0.0000 | comparison.json metrics.readmit_window.jev.quadratic_weighted_kappa.high | 0.000000 | PASS |
| 465 | Table 3, jev, AUROC, 30 days, estimate | 0.5556 | comparison.json metrics.readmit_window.jev.auroc_30d.estimate | 0.555613 | PASS |
| 466 | Table 3, jev, AUROC, 30 days, low | 0.5304 | comparison.json metrics.readmit_window.jev.auroc_30d.low | 0.530435 | PASS |
| 467 | Table 3, jev, AUROC, 30 days, high | 0.5802 | comparison.json metrics.readmit_window.jev.auroc_30d.high | 0.580230 | PASS |
| 468 | Table 3, jev, Calibration intercept, 30 days, estimate | -1.1815 | comparison.json metrics.readmit_window.jev.calibration_intercept_30d.estimate | -1.181542 | PASS |
| 469 | Table 3, jev, Calibration intercept, 30 days, low | -1.2647 | comparison.json metrics.readmit_window.jev.calibration_intercept_30d.low | -1.264743 | PASS |
| 470 | Table 3, jev, Calibration intercept, 30 days, high | -1.0971 | comparison.json metrics.readmit_window.jev.calibration_intercept_30d.high | -1.097102 | PASS |
| 471 | Table 3, jev, Calibration slope, 30 days, estimate | 1.5356 | comparison.json metrics.readmit_window.jev.calibration_slope_30d.estimate | 1.535587 | PASS |
| 472 | Table 3, jev, Calibration slope, 30 days, low | 1.0286 | comparison.json metrics.readmit_window.jev.calibration_slope_30d.low | 1.028617 | PASS |
| 473 | Table 3, jev, Calibration slope, 30 days, high | 2.0266 | comparison.json metrics.readmit_window.jev.calibration_slope_30d.high | 2.026603 | PASS |
| 474 | Table 3, jev-raw, Log loss, estimate | 1.7966 | comparison.json metrics.readmit_window.jev-raw.log_loss.estimate | 1.796635 | PASS |
| 475 | Table 3, jev-raw, Log loss, low | 1.7466 | comparison.json metrics.readmit_window.jev-raw.log_loss.low | 1.746627 | PASS |
| 476 | Table 3, jev-raw, Log loss, high | 1.8488 | comparison.json metrics.readmit_window.jev-raw.log_loss.high | 1.848839 | PASS |
| 477 | Table 3, jev-raw, Brier score, estimate | 0.7613 | comparison.json metrics.readmit_window.jev-raw.brier.estimate | 0.761257 | PASS |
| 478 | Table 3, jev-raw, Brier score, low | 0.7411 | comparison.json metrics.readmit_window.jev-raw.brier.low | 0.741103 | PASS |
| 479 | Table 3, jev-raw, Brier score, high | 0.7826 | comparison.json metrics.readmit_window.jev-raw.brier.high | 0.782641 | PASS |
| 480 | Table 3, jev-raw, ECE, estimate | 0.3632 | comparison.json metrics.readmit_window.jev-raw.ece.estimate | 0.363225 | PASS |
| 481 | Table 3, jev-raw, ECE, low | 0.3528 | comparison.json metrics.readmit_window.jev-raw.ece.low | 0.352755 | PASS |
| 482 | Table 3, jev-raw, ECE, high | 0.3747 | comparison.json metrics.readmit_window.jev-raw.ece.high | 0.374744 | PASS |
| 483 | Table 3, jev-raw, Accuracy, estimate | 0.5942 | comparison.json metrics.readmit_window.jev-raw.accuracy.estimate | 0.594170 | PASS |
| 484 | Table 3, jev-raw, Accuracy, low | 0.5829 | comparison.json metrics.readmit_window.jev-raw.accuracy.low | 0.582877 | PASS |
| 485 | Table 3, jev-raw, Accuracy, high | 0.6047 | comparison.json metrics.readmit_window.jev-raw.accuracy.high | 0.604744 | PASS |
| 486 | Table 3, jev-raw, Macro-F1, estimate | 0.2485 | comparison.json metrics.readmit_window.jev-raw.macro_f1.estimate | 0.248476 | PASS |
| 487 | Table 3, jev-raw, Macro-F1, low | 0.2455 | comparison.json metrics.readmit_window.jev-raw.macro_f1.low | 0.245493 | PASS |
| 488 | Table 3, jev-raw, Macro-F1, high | 0.2512 | comparison.json metrics.readmit_window.jev-raw.macro_f1.high | 0.251232 | PASS |
| 489 | Table 3, jev-raw, Macro-F1, decision weights, estimate | 0.3028 | comparison.json metrics.readmit_window.jev-raw.macro_f1_tuned.estimate | 0.302781 | PASS |
| 490 | Table 3, jev-raw, Macro-F1, decision weights, low | 0.2922 | comparison.json metrics.readmit_window.jev-raw.macro_f1_tuned.low | 0.292175 | PASS |
| 491 | Table 3, jev-raw, Macro-F1, decision weights, high | 0.3128 | comparison.json metrics.readmit_window.jev-raw.macro_f1_tuned.high | 0.312811 | PASS |
| 492 | Table 3, jev-raw, Quadratic weighted kappa, estimate | 0.0000 | comparison.json metrics.readmit_window.jev-raw.quadratic_weighted_kappa.estimate | 0.000000 | PASS |
| 493 | Table 3, jev-raw, Quadratic weighted kappa, low | 0.0000 | comparison.json metrics.readmit_window.jev-raw.quadratic_weighted_kappa.low | 0.000000 | PASS |
| 494 | Table 3, jev-raw, Quadratic weighted kappa, high | 0.0000 | comparison.json metrics.readmit_window.jev-raw.quadratic_weighted_kappa.high | 0.000000 | PASS |
| 495 | Table 3, jev-raw, AUROC, 30 days, estimate | 0.5684 | comparison.json metrics.readmit_window.jev-raw.auroc_30d.estimate | 0.568370 | PASS |
| 496 | Table 3, jev-raw, AUROC, 30 days, low | 0.5441 | comparison.json metrics.readmit_window.jev-raw.auroc_30d.low | 0.544060 | PASS |
| 497 | Table 3, jev-raw, AUROC, 30 days, high | 0.5920 | comparison.json metrics.readmit_window.jev-raw.auroc_30d.high | 0.591978 | PASS |
| 498 | Table 3, jev-raw, Calibration intercept, 30 days, estimate | 1.1779 | comparison.json metrics.readmit_window.jev-raw.calibration_intercept_30d.estimate | 1.177922 | PASS |
| 499 | Table 3, jev-raw, Calibration intercept, 30 days, low | 1.0796 | comparison.json metrics.readmit_window.jev-raw.calibration_intercept_30d.low | 1.079554 | PASS |
| 500 | Table 3, jev-raw, Calibration intercept, 30 days, high | 1.2709 | comparison.json metrics.readmit_window.jev-raw.calibration_intercept_30d.high | 1.270940 | PASS |
| 501 | Table 3, jev-raw, Calibration slope, 30 days, estimate | 0.3259 | comparison.json metrics.readmit_window.jev-raw.calibration_slope_30d.estimate | 0.325908 | PASS |
| 502 | Table 3, jev-raw, Calibration slope, 30 days, low | 0.2281 | comparison.json metrics.readmit_window.jev-raw.calibration_slope_30d.low | 0.228110 | PASS |
| 503 | Table 3, jev-raw, Calibration slope, 30 days, high | 0.4198 | comparison.json metrics.readmit_window.jev-raw.calibration_slope_30d.high | 0.419756 | PASS |
| 504 | Table 3, jev_base, Log loss, estimate | 0.9849 | comparison.json metrics.readmit_window.jev_base.log_loss.estimate | 0.984931 | PASS |
| 505 | Table 3, jev_base, Log loss, low | 0.9740 | comparison.json metrics.readmit_window.jev_base.log_loss.low | 0.974022 | PASS |
| 506 | Table 3, jev_base, Log loss, high | 0.9968 | comparison.json metrics.readmit_window.jev_base.log_loss.high | 0.996831 | PASS |
| 507 | Table 3, jev_base, Brier score, estimate | 0.5756 | comparison.json metrics.readmit_window.jev_base.brier.estimate | 0.575559 | PASS |
| 508 | Table 3, jev_base, Brier score, low | 0.5680 | comparison.json metrics.readmit_window.jev_base.brier.low | 0.568000 | PASS |
| 509 | Table 3, jev_base, Brier score, high | 0.5835 | comparison.json metrics.readmit_window.jev_base.brier.high | 0.583519 | PASS |
| 510 | Table 3, jev_base, ECE, estimate | 0.0493 | comparison.json metrics.readmit_window.jev_base.ece.estimate | 0.049264 | PASS |
| 511 | Table 3, jev_base, ECE, low | 0.0383 | comparison.json metrics.readmit_window.jev_base.ece.low | 0.038270 | PASS |
| 512 | Table 3, jev_base, ECE, high | 0.0609 | comparison.json metrics.readmit_window.jev_base.ece.high | 0.060888 | PASS |
| 513 | Table 3, jev_base, Accuracy, estimate | 0.5943 | comparison.json metrics.readmit_window.jev_base.accuracy.estimate | 0.594313 | PASS |
| 514 | Table 3, jev_base, Accuracy, low | 0.5830 | comparison.json metrics.readmit_window.jev_base.accuracy.low | 0.583020 | PASS |
| 515 | Table 3, jev_base, Accuracy, high | 0.6050 | comparison.json metrics.readmit_window.jev_base.accuracy.high | 0.605030 | PASS |
| 516 | Table 3, jev_base, Macro-F1, estimate | 0.2496 | comparison.json metrics.readmit_window.jev_base.macro_f1.estimate | 0.249614 | PASS |
| 517 | Table 3, jev_base, Macro-F1, low | 0.2459 | comparison.json metrics.readmit_window.jev_base.macro_f1.low | 0.245947 | PASS |
| 518 | Table 3, jev_base, Macro-F1, high | 0.2534 | comparison.json metrics.readmit_window.jev_base.macro_f1.high | 0.253433 | PASS |
| 519 | Table 3, jev_base, Macro-F1, decision weights, estimate | 0.3802 | comparison.json metrics.readmit_window.jev_base.macro_f1_tuned.estimate | 0.380212 | PASS |
| 520 | Table 3, jev_base, Macro-F1, decision weights, low | 0.3675 | comparison.json metrics.readmit_window.jev_base.macro_f1_tuned.low | 0.367493 | PASS |
| 521 | Table 3, jev_base, Macro-F1, decision weights, high | 0.3923 | comparison.json metrics.readmit_window.jev_base.macro_f1_tuned.high | 0.392269 | PASS |
| 522 | Table 3, jev_base, Quadratic weighted kappa, estimate | 0.0017 | comparison.json metrics.readmit_window.jev_base.quadratic_weighted_kappa.estimate | 0.001726 | PASS |
| 523 | Table 3, jev_base, Quadratic weighted kappa, low | 0.0000 | comparison.json metrics.readmit_window.jev_base.quadratic_weighted_kappa.low | 0.000000 | PASS |
| 524 | Table 3, jev_base, Quadratic weighted kappa, high | 0.0048 | comparison.json metrics.readmit_window.jev_base.quadratic_weighted_kappa.high | 0.004834 | PASS |
| 525 | Table 3, jev_base, AUROC, 30 days, estimate | 0.5726 | comparison.json metrics.readmit_window.jev_base.auroc_30d.estimate | 0.572567 | PASS |
| 526 | Table 3, jev_base, AUROC, 30 days, low | 0.5478 | comparison.json metrics.readmit_window.jev_base.auroc_30d.low | 0.547803 | PASS |
| 527 | Table 3, jev_base, AUROC, 30 days, high | 0.5958 | comparison.json metrics.readmit_window.jev_base.auroc_30d.high | 0.595802 | PASS |
| 528 | Table 3, jev_base, Calibration intercept, 30 days, estimate | -1.2541 | comparison.json metrics.readmit_window.jev_base.calibration_intercept_30d.estimate | -1.254113 | PASS |
| 529 | Table 3, jev_base, Calibration intercept, 30 days, low | -1.3372 | comparison.json metrics.readmit_window.jev_base.calibration_intercept_30d.low | -1.337188 | PASS |
| 530 | Table 3, jev_base, Calibration intercept, 30 days, high | -1.1692 | comparison.json metrics.readmit_window.jev_base.calibration_intercept_30d.high | -1.169236 | PASS |
| 531 | Table 3, jev_base, Calibration slope, 30 days, estimate | 1.6663 | comparison.json metrics.readmit_window.jev_base.calibration_slope_30d.estimate | 1.666321 | PASS |
| 532 | Table 3, jev_base, Calibration slope, 30 days, low | 1.1981 | comparison.json metrics.readmit_window.jev_base.calibration_slope_30d.low | 1.198056 | PASS |
| 533 | Table 3, jev_base, Calibration slope, 30 days, high | 2.1124 | comparison.json metrics.readmit_window.jev_base.calibration_slope_30d.high | 2.112360 | PASS |
| 534 | Table 3, jev_base-raw, Log loss, estimate | 1.5520 | comparison.json metrics.readmit_window.jev_base-raw.log_loss.estimate | 1.552002 | PASS |
| 535 | Table 3, jev_base-raw, Log loss, low | 1.5120 | comparison.json metrics.readmit_window.jev_base-raw.log_loss.low | 1.511975 | PASS |
| 536 | Table 3, jev_base-raw, Log loss, high | 1.5948 | comparison.json metrics.readmit_window.jev_base-raw.log_loss.high | 1.594782 | PASS |
| 537 | Table 3, jev_base-raw, Brier score, estimate | 0.7283 | comparison.json metrics.readmit_window.jev_base-raw.brier.estimate | 0.728272 | PASS |
| 538 | Table 3, jev_base-raw, Brier score, low | 0.7091 | comparison.json metrics.readmit_window.jev_base-raw.brier.low | 0.709108 | PASS |
| 539 | Table 3, jev_base-raw, Brier score, high | 0.7484 | comparison.json metrics.readmit_window.jev_base-raw.brier.high | 0.748421 | PASS |
| 540 | Table 3, jev_base-raw, ECE, estimate | 0.3268 | comparison.json metrics.readmit_window.jev_base-raw.ece.estimate | 0.326772 | PASS |
| 541 | Table 3, jev_base-raw, ECE, low | 0.3164 | comparison.json metrics.readmit_window.jev_base-raw.ece.low | 0.316358 | PASS |
| 542 | Table 3, jev_base-raw, ECE, high | 0.3380 | comparison.json metrics.readmit_window.jev_base-raw.ece.high | 0.337961 | PASS |
| 543 | Table 3, jev_base-raw, Accuracy, estimate | 0.5943 | comparison.json metrics.readmit_window.jev_base-raw.accuracy.estimate | 0.594313 | PASS |
| 544 | Table 3, jev_base-raw, Accuracy, low | 0.5830 | comparison.json metrics.readmit_window.jev_base-raw.accuracy.low | 0.583020 | PASS |
| 545 | Table 3, jev_base-raw, Accuracy, high | 0.6050 | comparison.json metrics.readmit_window.jev_base-raw.accuracy.high | 0.605030 | PASS |
| 546 | Table 3, jev_base-raw, Macro-F1, estimate | 0.2496 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1.estimate | 0.249614 | PASS |
| 547 | Table 3, jev_base-raw, Macro-F1, low | 0.2459 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1.low | 0.245947 | PASS |
| 548 | Table 3, jev_base-raw, Macro-F1, high | 0.2534 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1.high | 0.253433 | PASS |
| 549 | Table 3, jev_base-raw, Macro-F1, decision weights, estimate | 0.2968 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1_tuned.estimate | 0.296769 | PASS |
| 550 | Table 3, jev_base-raw, Macro-F1, decision weights, low | 0.2884 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1_tuned.low | 0.288407 | PASS |
| 551 | Table 3, jev_base-raw, Macro-F1, decision weights, high | 0.3052 | comparison.json metrics.readmit_window.jev_base-raw.macro_f1_tuned.high | 0.305162 | PASS |
| 552 | Table 3, jev_base-raw, Quadratic weighted kappa, estimate | 0.0017 | comparison.json metrics.readmit_window.jev_base-raw.quadratic_weighted_kappa.estimate | 0.001726 | PASS |
| 553 | Table 3, jev_base-raw, Quadratic weighted kappa, low | 0.0000 | comparison.json metrics.readmit_window.jev_base-raw.quadratic_weighted_kappa.low | 0.000000 | PASS |
| 554 | Table 3, jev_base-raw, Quadratic weighted kappa, high | 0.0048 | comparison.json metrics.readmit_window.jev_base-raw.quadratic_weighted_kappa.high | 0.004834 | PASS |
| 555 | Table 3, jev_base-raw, AUROC, 30 days, estimate | 0.5754 | comparison.json metrics.readmit_window.jev_base-raw.auroc_30d.estimate | 0.575441 | PASS |
| 556 | Table 3, jev_base-raw, AUROC, 30 days, low | 0.5510 | comparison.json metrics.readmit_window.jev_base-raw.auroc_30d.low | 0.550984 | PASS |
| 557 | Table 3, jev_base-raw, AUROC, 30 days, high | 0.5994 | comparison.json metrics.readmit_window.jev_base-raw.auroc_30d.high | 0.599394 | PASS |
| 558 | Table 3, jev_base-raw, Calibration intercept, 30 days, estimate | 0.4496 | comparison.json metrics.readmit_window.jev_base-raw.calibration_intercept_30d.estimate | 0.449625 | PASS |
| 559 | Table 3, jev_base-raw, Calibration intercept, 30 days, low | 0.3569 | comparison.json metrics.readmit_window.jev_base-raw.calibration_intercept_30d.low | 0.356880 | PASS |
| 560 | Table 3, jev_base-raw, Calibration intercept, 30 days, high | 0.5381 | comparison.json metrics.readmit_window.jev_base-raw.calibration_intercept_30d.high | 0.538097 | PASS |
| 561 | Table 3, jev_base-raw, Calibration slope, 30 days, estimate | 0.4099 | comparison.json metrics.readmit_window.jev_base-raw.calibration_slope_30d.estimate | 0.409931 | PASS |
| 562 | Table 3, jev_base-raw, Calibration slope, 30 days, low | 0.2954 | comparison.json metrics.readmit_window.jev_base-raw.calibration_slope_30d.low | 0.295395 | PASS |
| 563 | Table 3, jev_base-raw, Calibration slope, 30 days, high | 0.5205 | comparison.json metrics.readmit_window.jev_base-raw.calibration_slope_30d.high | 0.520461 | PASS |
| 564 | Table 3, arm_laya, Log loss, estimate | 0.8524 | comparison.json metrics.readmit_window.arm_laya.log_loss.estimate | 0.852353 | PASS |
| 565 | Table 3, arm_laya, Log loss, low | 0.8384 | comparison.json metrics.readmit_window.arm_laya.log_loss.low | 0.838387 | PASS |
| 566 | Table 3, arm_laya, Log loss, high | 0.8662 | comparison.json metrics.readmit_window.arm_laya.log_loss.high | 0.866234 | PASS |
| 567 | Table 3, arm_laya, Brier score, estimate | 0.5149 | comparison.json metrics.readmit_window.arm_laya.brier.estimate | 0.514852 | PASS |
| 568 | Table 3, arm_laya, Brier score, low | 0.5063 | comparison.json metrics.readmit_window.arm_laya.brier.low | 0.506270 | PASS |
| 569 | Table 3, arm_laya, Brier score, high | 0.5237 | comparison.json metrics.readmit_window.arm_laya.brier.high | 0.523738 | PASS |
| 570 | Table 3, arm_laya, ECE, estimate | 0.0169 | comparison.json metrics.readmit_window.arm_laya.ece.estimate | 0.016885 | PASS |
| 571 | Table 3, arm_laya, ECE, low | 0.0101 | comparison.json metrics.readmit_window.arm_laya.ece.low | 0.010068 | PASS |
| 572 | Table 3, arm_laya, ECE, high | 0.0295 | comparison.json metrics.readmit_window.arm_laya.ece.high | 0.029545 | PASS |
| 573 | Table 3, arm_laya, Accuracy, estimate | 0.6045 | comparison.json metrics.readmit_window.arm_laya.accuracy.estimate | 0.604458 | PASS |
| 574 | Table 3, arm_laya, Accuracy, low | 0.5935 | comparison.json metrics.readmit_window.arm_laya.accuracy.low | 0.593452 | PASS |
| 575 | Table 3, arm_laya, Accuracy, high | 0.6160 | comparison.json metrics.readmit_window.arm_laya.accuracy.high | 0.616033 | PASS |
| 576 | Table 3, arm_laya, Macro-F1, estimate | 0.2934 | comparison.json metrics.readmit_window.arm_laya.macro_f1.estimate | 0.293383 | PASS |
| 577 | Table 3, arm_laya, Macro-F1, low | 0.2863 | comparison.json metrics.readmit_window.arm_laya.macro_f1.low | 0.286323 | PASS |
| 578 | Table 3, arm_laya, Macro-F1, high | 0.3002 | comparison.json metrics.readmit_window.arm_laya.macro_f1.high | 0.300236 | PASS |
| 579 | Table 3, arm_laya, Macro-F1, decision weights, estimate | 0.4261 | comparison.json metrics.readmit_window.arm_laya.macro_f1_tuned.estimate | 0.426052 | PASS |
| 580 | Table 3, arm_laya, Macro-F1, decision weights, low | 0.4125 | comparison.json metrics.readmit_window.arm_laya.macro_f1_tuned.low | 0.412501 | PASS |
| 581 | Table 3, arm_laya, Macro-F1, decision weights, high | 0.4409 | comparison.json metrics.readmit_window.arm_laya.macro_f1_tuned.high | 0.440872 | PASS |
| 582 | Table 3, arm_laya, Quadratic weighted kappa, estimate | 0.0537 | comparison.json metrics.readmit_window.arm_laya.quadratic_weighted_kappa.estimate | 0.053685 | PASS |
| 583 | Table 3, arm_laya, Quadratic weighted kappa, low | 0.0422 | comparison.json metrics.readmit_window.arm_laya.quadratic_weighted_kappa.low | 0.042249 | PASS |
| 584 | Table 3, arm_laya, Quadratic weighted kappa, high | 0.0657 | comparison.json metrics.readmit_window.arm_laya.quadratic_weighted_kappa.high | 0.065671 | PASS |
| 585 | Table 3, arm_laya, AUROC, 30 days, estimate | 0.6423 | comparison.json metrics.readmit_window.arm_laya.auroc_30d.estimate | 0.642349 | PASS |
| 586 | Table 3, arm_laya, AUROC, 30 days, low | 0.6185 | comparison.json metrics.readmit_window.arm_laya.auroc_30d.low | 0.618451 | PASS |
| 587 | Table 3, arm_laya, AUROC, 30 days, high | 0.6661 | comparison.json metrics.readmit_window.arm_laya.auroc_30d.high | 0.666095 | PASS |
| 588 | Table 3, arm_laya, Calibration intercept, 30 days, estimate | -0.0957 | comparison.json metrics.readmit_window.arm_laya.calibration_intercept_30d.estimate | -0.095655 | PASS |
| 589 | Table 3, arm_laya, Calibration intercept, 30 days, low | -0.1781 | comparison.json metrics.readmit_window.arm_laya.calibration_intercept_30d.low | -0.178132 | PASS |
| 590 | Table 3, arm_laya, Calibration intercept, 30 days, high | -0.0103 | comparison.json metrics.readmit_window.arm_laya.calibration_intercept_30d.high | -0.010297 | PASS |
| 591 | Table 3, arm_laya, Calibration slope, 30 days, estimate | 1.1883 | comparison.json metrics.readmit_window.arm_laya.calibration_slope_30d.estimate | 1.188288 | PASS |
| 592 | Table 3, arm_laya, Calibration slope, 30 days, low | 1.0064 | comparison.json metrics.readmit_window.arm_laya.calibration_slope_30d.low | 1.006405 | PASS |
| 593 | Table 3, arm_laya, Calibration slope, 30 days, high | 1.3756 | comparison.json metrics.readmit_window.arm_laya.calibration_slope_30d.high | 1.375559 | PASS |
| 594 | Table 3, arm_laya-raw, Log loss, estimate | 0.8531 | comparison.json metrics.readmit_window.arm_laya-raw.log_loss.estimate | 0.853081 | PASS |
| 595 | Table 3, arm_laya-raw, Log loss, low | 0.8375 | comparison.json metrics.readmit_window.arm_laya-raw.log_loss.low | 0.837457 | PASS |
| 596 | Table 3, arm_laya-raw, Log loss, high | 0.8684 | comparison.json metrics.readmit_window.arm_laya-raw.log_loss.high | 0.868439 | PASS |
| 597 | Table 3, arm_laya-raw, Brier score, estimate | 0.5159 | comparison.json metrics.readmit_window.arm_laya-raw.brier.estimate | 0.515877 | PASS |
| 598 | Table 3, arm_laya-raw, Brier score, low | 0.5065 | comparison.json metrics.readmit_window.arm_laya-raw.brier.low | 0.506540 | PASS |
| 599 | Table 3, arm_laya-raw, Brier score, high | 0.5255 | comparison.json metrics.readmit_window.arm_laya-raw.brier.high | 0.525526 | PASS |
| 600 | Table 3, arm_laya-raw, ECE, estimate | 0.0303 | comparison.json metrics.readmit_window.arm_laya-raw.ece.estimate | 0.030344 | PASS |
| 601 | Table 3, arm_laya-raw, ECE, low | 0.0219 | comparison.json metrics.readmit_window.arm_laya-raw.ece.low | 0.021949 | PASS |
| 602 | Table 3, arm_laya-raw, ECE, high | 0.0425 | comparison.json metrics.readmit_window.arm_laya-raw.ece.high | 0.042550 | PASS |
| 603 | Table 3, arm_laya-raw, Accuracy, estimate | 0.6045 | comparison.json metrics.readmit_window.arm_laya-raw.accuracy.estimate | 0.604458 | PASS |
| 604 | Table 3, arm_laya-raw, Accuracy, low | 0.5935 | comparison.json metrics.readmit_window.arm_laya-raw.accuracy.low | 0.593452 | PASS |
| 605 | Table 3, arm_laya-raw, Accuracy, high | 0.6160 | comparison.json metrics.readmit_window.arm_laya-raw.accuracy.high | 0.616033 | PASS |
| 606 | Table 3, arm_laya-raw, Macro-F1, estimate | 0.2934 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1.estimate | 0.293383 | PASS |
| 607 | Table 3, arm_laya-raw, Macro-F1, low | 0.2863 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1.low | 0.286323 | PASS |
| 608 | Table 3, arm_laya-raw, Macro-F1, high | 0.3002 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1.high | 0.300236 | PASS |
| 609 | Table 3, arm_laya-raw, Macro-F1, decision weights, estimate | 0.4272 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1_tuned.estimate | 0.427218 | PASS |
| 610 | Table 3, arm_laya-raw, Macro-F1, decision weights, low | 0.4139 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1_tuned.low | 0.413872 | PASS |
| 611 | Table 3, arm_laya-raw, Macro-F1, decision weights, high | 0.4412 | comparison.json metrics.readmit_window.arm_laya-raw.macro_f1_tuned.high | 0.441199 | PASS |
| 612 | Table 3, arm_laya-raw, Quadratic weighted kappa, estimate | 0.0537 | comparison.json metrics.readmit_window.arm_laya-raw.quadratic_weighted_kappa.estimate | 0.053685 | PASS |
| 613 | Table 3, arm_laya-raw, Quadratic weighted kappa, low | 0.0422 | comparison.json metrics.readmit_window.arm_laya-raw.quadratic_weighted_kappa.low | 0.042249 | PASS |
| 614 | Table 3, arm_laya-raw, Quadratic weighted kappa, high | 0.0657 | comparison.json metrics.readmit_window.arm_laya-raw.quadratic_weighted_kappa.high | 0.065671 | PASS |
| 615 | Table 3, arm_laya-raw, AUROC, 30 days, estimate | 0.6422 | comparison.json metrics.readmit_window.arm_laya-raw.auroc_30d.estimate | 0.642200 | PASS |
| 616 | Table 3, arm_laya-raw, AUROC, 30 days, low | 0.6184 | comparison.json metrics.readmit_window.arm_laya-raw.auroc_30d.low | 0.618401 | PASS |
| 617 | Table 3, arm_laya-raw, AUROC, 30 days, high | 0.6661 | comparison.json metrics.readmit_window.arm_laya-raw.auroc_30d.high | 0.666113 | PASS |
| 618 | Table 3, arm_laya-raw, Calibration intercept, 30 days, estimate | 0.0751 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_intercept_30d.estimate | 0.075115 | PASS |
| 619 | Table 3, arm_laya-raw, Calibration intercept, 30 days, low | -0.0076 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_intercept_30d.low | -0.007609 | PASS |
| 620 | Table 3, arm_laya-raw, Calibration intercept, 30 days, high | 0.1605 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_intercept_30d.high | 0.160528 | PASS |
| 621 | Table 3, arm_laya-raw, Calibration slope, 30 days, estimate | 1.0608 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_slope_30d.estimate | 1.060846 | PASS |
| 622 | Table 3, arm_laya-raw, Calibration slope, 30 days, low | 0.8980 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_slope_30d.low | 0.898048 | PASS |
| 623 | Table 3, arm_laya-raw, Calibration slope, 30 days, high | 1.2290 | comparison.json metrics.readmit_window.arm_laya-raw.calibration_slope_30d.high | 1.229019 | PASS |
| 624 | Table 3, s5_final_fresh_head, Log loss, estimate | 0.8542 | comparison.json metrics.readmit_window.s5_final_fresh_head.log_loss.estimate | 0.854202 | PASS |
| 625 | Table 3, s5_final_fresh_head, Log loss, low | 0.8404 | comparison.json metrics.readmit_window.s5_final_fresh_head.log_loss.low | 0.840370 | PASS |
| 626 | Table 3, s5_final_fresh_head, Log loss, high | 0.8674 | comparison.json metrics.readmit_window.s5_final_fresh_head.log_loss.high | 0.867395 | PASS |
| 627 | Table 3, s5_final_fresh_head, Brier score, estimate | 0.5165 | comparison.json metrics.readmit_window.s5_final_fresh_head.brier.estimate | 0.516522 | PASS |
| 628 | Table 3, s5_final_fresh_head, Brier score, low | 0.5080 | comparison.json metrics.readmit_window.s5_final_fresh_head.brier.low | 0.507992 | PASS |
| 629 | Table 3, s5_final_fresh_head, Brier score, high | 0.5252 | comparison.json metrics.readmit_window.s5_final_fresh_head.brier.high | 0.525187 | PASS |
| 630 | Table 3, s5_final_fresh_head, ECE, estimate | 0.0340 | comparison.json metrics.readmit_window.s5_final_fresh_head.ece.estimate | 0.034027 | PASS |
| 631 | Table 3, s5_final_fresh_head, ECE, low | 0.0240 | comparison.json metrics.readmit_window.s5_final_fresh_head.ece.low | 0.023953 | PASS |
| 632 | Table 3, s5_final_fresh_head, ECE, high | 0.0465 | comparison.json metrics.readmit_window.s5_final_fresh_head.ece.high | 0.046485 | PASS |
| 633 | Table 3, s5_final_fresh_head, Accuracy, estimate | 0.6019 | comparison.json metrics.readmit_window.s5_final_fresh_head.accuracy.estimate | 0.601886 | PASS |
| 634 | Table 3, s5_final_fresh_head, Accuracy, low | 0.5905 | comparison.json metrics.readmit_window.s5_final_fresh_head.accuracy.low | 0.590454 | PASS |
| 635 | Table 3, s5_final_fresh_head, Accuracy, high | 0.6132 | comparison.json metrics.readmit_window.s5_final_fresh_head.accuracy.high | 0.613182 | PASS |
| 636 | Table 3, s5_final_fresh_head, Macro-F1, estimate | 0.2894 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1.estimate | 0.289360 | PASS |
| 637 | Table 3, s5_final_fresh_head, Macro-F1, low | 0.2826 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1.low | 0.282556 | PASS |
| 638 | Table 3, s5_final_fresh_head, Macro-F1, high | 0.2969 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1.high | 0.296881 | PASS |
| 639 | Table 3, s5_final_fresh_head, Macro-F1, decision weights, estimate | 0.4260 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1_tuned.estimate | 0.425969 | PASS |
| 640 | Table 3, s5_final_fresh_head, Macro-F1, decision weights, low | 0.4126 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1_tuned.low | 0.412588 | PASS |
| 641 | Table 3, s5_final_fresh_head, Macro-F1, decision weights, high | 0.4404 | comparison.json metrics.readmit_window.s5_final_fresh_head.macro_f1_tuned.high | 0.440430 | PASS |
| 642 | Table 3, s5_final_fresh_head, Quadratic weighted kappa, estimate | 0.0459 | comparison.json metrics.readmit_window.s5_final_fresh_head.quadratic_weighted_kappa.estimate | 0.045926 | PASS |
| 643 | Table 3, s5_final_fresh_head, Quadratic weighted kappa, low | 0.0357 | comparison.json metrics.readmit_window.s5_final_fresh_head.quadratic_weighted_kappa.low | 0.035663 | PASS |
| 644 | Table 3, s5_final_fresh_head, Quadratic weighted kappa, high | 0.0573 | comparison.json metrics.readmit_window.s5_final_fresh_head.quadratic_weighted_kappa.high | 0.057321 | PASS |
| 645 | Table 3, s5_final_fresh_head, AUROC, 30 days, estimate | 0.6408 | comparison.json metrics.readmit_window.s5_final_fresh_head.auroc_30d.estimate | 0.640818 | PASS |
| 646 | Table 3, s5_final_fresh_head, AUROC, 30 days, low | 0.6163 | comparison.json metrics.readmit_window.s5_final_fresh_head.auroc_30d.low | 0.616341 | PASS |
| 647 | Table 3, s5_final_fresh_head, AUROC, 30 days, high | 0.6649 | comparison.json metrics.readmit_window.s5_final_fresh_head.auroc_30d.high | 0.664900 | PASS |
| 648 | Table 3, s5_final_fresh_head, Calibration intercept, 30 days, estimate | -0.0744 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_intercept_30d.estimate | -0.074390 | PASS |
| 649 | Table 3, s5_final_fresh_head, Calibration intercept, 30 days, low | -0.1568 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_intercept_30d.low | -0.156810 | PASS |
| 650 | Table 3, s5_final_fresh_head, Calibration intercept, 30 days, high | 0.0122 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_intercept_30d.high | 0.012162 | PASS |
| 651 | Table 3, s5_final_fresh_head, Calibration slope, 30 days, estimate | 1.1450 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_slope_30d.estimate | 1.145024 | PASS |
| 652 | Table 3, s5_final_fresh_head, Calibration slope, 30 days, low | 0.9683 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_slope_30d.low | 0.968341 | PASS |
| 653 | Table 3, s5_final_fresh_head, Calibration slope, 30 days, high | 1.3095 | comparison.json metrics.readmit_window.s5_final_fresh_head.calibration_slope_30d.high | 1.309539 | PASS |
| 654 | Table 3, s5_final_fresh_head-raw, Log loss, estimate | 0.8551 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.log_loss.estimate | 0.855106 | PASS |
| 655 | Table 3, s5_final_fresh_head-raw, Log loss, low | 0.8398 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.log_loss.low | 0.839778 | PASS |
| 656 | Table 3, s5_final_fresh_head-raw, Log loss, high | 0.8699 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.log_loss.high | 0.869858 | PASS |
| 657 | Table 3, s5_final_fresh_head-raw, Brier score, estimate | 0.5176 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.brier.estimate | 0.517579 | PASS |
| 658 | Table 3, s5_final_fresh_head-raw, Brier score, low | 0.5083 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.brier.low | 0.508251 | PASS |
| 659 | Table 3, s5_final_fresh_head-raw, Brier score, high | 0.5270 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.brier.high | 0.526993 | PASS |
| 660 | Table 3, s5_final_fresh_head-raw, ECE, estimate | 0.0409 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.ece.estimate | 0.040922 | PASS |
| 661 | Table 3, s5_final_fresh_head-raw, ECE, low | 0.0323 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.ece.low | 0.032290 | PASS |
| 662 | Table 3, s5_final_fresh_head-raw, ECE, high | 0.0524 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.ece.high | 0.052430 | PASS |
| 663 | Table 3, s5_final_fresh_head-raw, Accuracy, estimate | 0.6019 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.accuracy.estimate | 0.601886 | PASS |
| 664 | Table 3, s5_final_fresh_head-raw, Accuracy, low | 0.5905 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.accuracy.low | 0.590454 | PASS |
| 665 | Table 3, s5_final_fresh_head-raw, Accuracy, high | 0.6132 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.accuracy.high | 0.613182 | PASS |
| 666 | Table 3, s5_final_fresh_head-raw, Macro-F1, estimate | 0.2894 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1.estimate | 0.289360 | PASS |
| 667 | Table 3, s5_final_fresh_head-raw, Macro-F1, low | 0.2826 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1.low | 0.282556 | PASS |
| 668 | Table 3, s5_final_fresh_head-raw, Macro-F1, high | 0.2969 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1.high | 0.296881 | PASS |
| 669 | Table 3, s5_final_fresh_head-raw, Macro-F1, decision weights, estimate | 0.4276 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1_tuned.estimate | 0.427590 | PASS |
| 670 | Table 3, s5_final_fresh_head-raw, Macro-F1, decision weights, low | 0.4139 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1_tuned.low | 0.413896 | PASS |
| 671 | Table 3, s5_final_fresh_head-raw, Macro-F1, decision weights, high | 0.4421 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.macro_f1_tuned.high | 0.442144 | PASS |
| 672 | Table 3, s5_final_fresh_head-raw, Quadratic weighted kappa, estimate | 0.0459 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.quadratic_weighted_kappa.estimate | 0.045926 | PASS |
| 673 | Table 3, s5_final_fresh_head-raw, Quadratic weighted kappa, low | 0.0357 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.quadratic_weighted_kappa.low | 0.035663 | PASS |
| 674 | Table 3, s5_final_fresh_head-raw, Quadratic weighted kappa, high | 0.0573 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.quadratic_weighted_kappa.high | 0.057321 | PASS |
| 675 | Table 3, s5_final_fresh_head-raw, AUROC, 30 days, estimate | 0.6408 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.auroc_30d.estimate | 0.640784 | PASS |
| 676 | Table 3, s5_final_fresh_head-raw, AUROC, 30 days, low | 0.6162 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.auroc_30d.low | 0.616172 | PASS |
| 677 | Table 3, s5_final_fresh_head-raw, AUROC, 30 days, high | 0.6650 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.auroc_30d.high | 0.664961 | PASS |
| 678 | Table 3, s5_final_fresh_head-raw, Calibration intercept, 30 days, estimate | 0.1060 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_intercept_30d.estimate | 0.105998 | PASS |
| 679 | Table 3, s5_final_fresh_head-raw, Calibration intercept, 30 days, low | 0.0233 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_intercept_30d.low | 0.023264 | PASS |
| 680 | Table 3, s5_final_fresh_head-raw, Calibration intercept, 30 days, high | 0.1929 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_intercept_30d.high | 0.192878 | PASS |
| 681 | Table 3, s5_final_fresh_head-raw, Calibration slope, 30 days, estimate | 1.0218 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_slope_30d.estimate | 1.021786 | PASS |
| 682 | Table 3, s5_final_fresh_head-raw, Calibration slope, 30 days, low | 0.8640 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_slope_30d.low | 0.863992 | PASS |
| 683 | Table 3, s5_final_fresh_head-raw, Calibration slope, 30 days, high | 1.1685 | comparison.json metrics.readmit_window.s5_final_fresh_head-raw.calibration_slope_30d.high | 1.168519 | PASS |
| 684 | Table 3, laya_zeroshot, Log loss, estimate | 1.1289 | comparison.json metrics.readmit_window.laya_zeroshot.log_loss.estimate | 1.128898 | PASS |
| 685 | Table 3, laya_zeroshot, Log loss, low | 1.1277 | comparison.json metrics.readmit_window.laya_zeroshot.log_loss.low | 1.127670 | PASS |
| 686 | Table 3, laya_zeroshot, Log loss, high | 1.1300 | comparison.json metrics.readmit_window.laya_zeroshot.log_loss.high | 1.130036 | PASS |
| 687 | Table 3, laya_zeroshot, Brier score, estimate | 0.6866 | comparison.json metrics.readmit_window.laya_zeroshot.brier.estimate | 0.686603 | PASS |
| 688 | Table 3, laya_zeroshot, Brier score, low | 0.6858 | comparison.json metrics.readmit_window.laya_zeroshot.brier.low | 0.685799 | PASS |
| 689 | Table 3, laya_zeroshot, Brier score, high | 0.6873 | comparison.json metrics.readmit_window.laya_zeroshot.brier.high | 0.687346 | PASS |
| 690 | Table 3, laya_zeroshot, ECE, estimate | 0.2207 | comparison.json metrics.readmit_window.laya_zeroshot.ece.estimate | 0.220694 | PASS |
| 691 | Table 3, laya_zeroshot, ECE, low | 0.2125 | comparison.json metrics.readmit_window.laya_zeroshot.ece.low | 0.212471 | PASS |
| 692 | Table 3, laya_zeroshot, ECE, high | 0.2285 | comparison.json metrics.readmit_window.laya_zeroshot.ece.high | 0.228500 | PASS |
| 693 | Table 3, laya_zeroshot, Accuracy, estimate | 0.1296 | comparison.json metrics.readmit_window.laya_zeroshot.accuracy.estimate | 0.129608 | PASS |
| 694 | Table 3, laya_zeroshot, Accuracy, low | 0.1219 | comparison.json metrics.readmit_window.laya_zeroshot.accuracy.low | 0.121888 | PASS |
| 695 | Table 3, laya_zeroshot, Accuracy, high | 0.1379 | comparison.json metrics.readmit_window.laya_zeroshot.accuracy.high | 0.137897 | PASS |
| 696 | Table 3, laya_zeroshot, Macro-F1, estimate | 0.1312 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1.estimate | 0.131228 | PASS |
| 697 | Table 3, laya_zeroshot, Macro-F1, low | 0.1228 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1.low | 0.122776 | PASS |
| 698 | Table 3, laya_zeroshot, Macro-F1, high | 0.1395 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1.high | 0.139543 | PASS |
| 699 | Table 3, laya_zeroshot, Macro-F1, decision weights, estimate | 0.3138 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1_tuned.estimate | 0.313783 | PASS |
| 700 | Table 3, laya_zeroshot, Macro-F1, decision weights, low | 0.3054 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1_tuned.low | 0.305372 | PASS |
| 701 | Table 3, laya_zeroshot, Macro-F1, decision weights, high | 0.3230 | comparison.json metrics.readmit_window.laya_zeroshot.macro_f1_tuned.high | 0.322969 | PASS |
| 702 | Table 3, laya_zeroshot, Quadratic weighted kappa, estimate | -0.0033 | comparison.json metrics.readmit_window.laya_zeroshot.quadratic_weighted_kappa.estimate | -0.003310 | PASS |
| 703 | Table 3, laya_zeroshot, Quadratic weighted kappa, low | -0.0086 | comparison.json metrics.readmit_window.laya_zeroshot.quadratic_weighted_kappa.low | -0.008562 | PASS |
| 704 | Table 3, laya_zeroshot, Quadratic weighted kappa, high | 0.0018 | comparison.json metrics.readmit_window.laya_zeroshot.quadratic_weighted_kappa.high | 0.001821 | PASS |
| 705 | Table 3, laya_zeroshot, AUROC, 30 days, estimate | 0.5099 | comparison.json metrics.readmit_window.laya_zeroshot.auroc_30d.estimate | 0.509916 | PASS |
| 706 | Table 3, laya_zeroshot, AUROC, 30 days, low | 0.4868 | comparison.json metrics.readmit_window.laya_zeroshot.auroc_30d.low | 0.486803 | PASS |
| 707 | Table 3, laya_zeroshot, AUROC, 30 days, high | 0.5330 | comparison.json metrics.readmit_window.laya_zeroshot.auroc_30d.high | 0.533014 | PASS |
| 708 | Table 3, laya_zeroshot, Calibration intercept, 30 days, estimate | -1.7309 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_intercept_30d.estimate | -1.730888 | PASS |
| 709 | Table 3, laya_zeroshot, Calibration intercept, 30 days, low | -1.8136 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_intercept_30d.low | -1.813643 | PASS |
| 710 | Table 3, laya_zeroshot, Calibration intercept, 30 days, high | -1.6468 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_intercept_30d.high | -1.646793 | PASS |
| 711 | Table 3, laya_zeroshot, Calibration slope, 30 days, estimate | 1.0256 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_slope_30d.estimate | 1.025576 | PASS |
| 712 | Table 3, laya_zeroshot, Calibration slope, 30 days, low | -1.6275 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_slope_30d.low | -1.627511 | PASS |
| 713 | Table 3, laya_zeroshot, Calibration slope, 30 days, high | 3.6682 | comparison.json metrics.readmit_window.laya_zeroshot.calibration_slope_30d.high | 3.668233 | PASS |
| 714 | Table 3, laya_zeroshot-raw, Log loss, estimate | 1.5135 | comparison.json metrics.readmit_window.laya_zeroshot-raw.log_loss.estimate | 1.513546 | PASS |
| 715 | Table 3, laya_zeroshot-raw, Log loss, low | 1.5005 | comparison.json metrics.readmit_window.laya_zeroshot-raw.log_loss.low | 1.500450 | PASS |
| 716 | Table 3, laya_zeroshot-raw, Log loss, high | 1.5250 | comparison.json metrics.readmit_window.laya_zeroshot-raw.log_loss.high | 1.525033 | PASS |
| 717 | Table 3, laya_zeroshot-raw, Brier score, estimate | 0.8912 | comparison.json metrics.readmit_window.laya_zeroshot-raw.brier.estimate | 0.891244 | PASS |
| 718 | Table 3, laya_zeroshot-raw, Brier score, low | 0.8845 | comparison.json metrics.readmit_window.laya_zeroshot-raw.brier.low | 0.884544 | PASS |
| 719 | Table 3, laya_zeroshot-raw, Brier score, high | 0.8972 | comparison.json metrics.readmit_window.laya_zeroshot-raw.brier.high | 0.897212 | PASS |
| 720 | Table 3, laya_zeroshot-raw, ECE, estimate | 0.3630 | comparison.json metrics.readmit_window.laya_zeroshot-raw.ece.estimate | 0.362989 | PASS |
| 721 | Table 3, laya_zeroshot-raw, ECE, low | 0.3546 | comparison.json metrics.readmit_window.laya_zeroshot-raw.ece.low | 0.354602 | PASS |
| 722 | Table 3, laya_zeroshot-raw, ECE, high | 0.3711 | comparison.json metrics.readmit_window.laya_zeroshot-raw.ece.high | 0.371106 | PASS |
| 723 | Table 3, laya_zeroshot-raw, Accuracy, estimate | 0.1296 | comparison.json metrics.readmit_window.laya_zeroshot-raw.accuracy.estimate | 0.129608 | PASS |
| 724 | Table 3, laya_zeroshot-raw, Accuracy, low | 0.1219 | comparison.json metrics.readmit_window.laya_zeroshot-raw.accuracy.low | 0.121888 | PASS |
| 725 | Table 3, laya_zeroshot-raw, Accuracy, high | 0.1379 | comparison.json metrics.readmit_window.laya_zeroshot-raw.accuracy.high | 0.137897 | PASS |
| 726 | Table 3, laya_zeroshot-raw, Macro-F1, estimate | 0.1312 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1.estimate | 0.131228 | PASS |
| 727 | Table 3, laya_zeroshot-raw, Macro-F1, low | 0.1228 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1.low | 0.122776 | PASS |
| 728 | Table 3, laya_zeroshot-raw, Macro-F1, high | 0.1395 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1.high | 0.139543 | PASS |
| 729 | Table 3, laya_zeroshot-raw, Macro-F1, decision weights, estimate | 0.3323 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1_tuned.estimate | 0.332288 | PASS |
| 730 | Table 3, laya_zeroshot-raw, Macro-F1, decision weights, low | 0.3218 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1_tuned.low | 0.321801 | PASS |
| 731 | Table 3, laya_zeroshot-raw, Macro-F1, decision weights, high | 0.3429 | comparison.json metrics.readmit_window.laya_zeroshot-raw.macro_f1_tuned.high | 0.342858 | PASS |
| 732 | Table 3, laya_zeroshot-raw, Quadratic weighted kappa, estimate | -0.0033 | comparison.json metrics.readmit_window.laya_zeroshot-raw.quadratic_weighted_kappa.estimate | -0.003310 | PASS |
| 733 | Table 3, laya_zeroshot-raw, Quadratic weighted kappa, low | -0.0086 | comparison.json metrics.readmit_window.laya_zeroshot-raw.quadratic_weighted_kappa.low | -0.008562 | PASS |
| 734 | Table 3, laya_zeroshot-raw, Quadratic weighted kappa, high | 0.0018 | comparison.json metrics.readmit_window.laya_zeroshot-raw.quadratic_weighted_kappa.high | 0.001821 | PASS |
| 735 | Table 3, laya_zeroshot-raw, AUROC, 30 days, estimate | 0.5084 | comparison.json metrics.readmit_window.laya_zeroshot-raw.auroc_30d.estimate | 0.508421 | PASS |
| 736 | Table 3, laya_zeroshot-raw, AUROC, 30 days, low | 0.4849 | comparison.json metrics.readmit_window.laya_zeroshot-raw.auroc_30d.low | 0.484871 | PASS |
| 737 | Table 3, laya_zeroshot-raw, AUROC, 30 days, high | 0.5312 | comparison.json metrics.readmit_window.laya_zeroshot-raw.auroc_30d.high | 0.531224 | PASS |
| 738 | Table 3, laya_zeroshot-raw, Calibration intercept, 30 days, estimate | -2.3138 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_intercept_30d.estimate | -2.313827 | PASS |
| 739 | Table 3, laya_zeroshot-raw, Calibration intercept, 30 days, low | -2.4005 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_intercept_30d.low | -2.400510 | PASS |
| 740 | Table 3, laya_zeroshot-raw, Calibration intercept, 30 days, high | -2.2300 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_intercept_30d.high | -2.229974 | PASS |
| 741 | Table 3, laya_zeroshot-raw, Calibration slope, 30 days, estimate | 0.0882 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_slope_30d.estimate | 0.088220 | PASS |
| 742 | Table 3, laya_zeroshot-raw, Calibration slope, 30 days, low | -0.1966 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_slope_30d.low | -0.196585 | PASS |
| 743 | Table 3, laya_zeroshot-raw, Calibration slope, 30 days, high | 0.3623 | comparison.json metrics.readmit_window.laya_zeroshot-raw.calibration_slope_30d.high | 0.362324 | PASS |
| 744 | Table 3, lightgbm, Log loss, estimate | 0.8400 | comparison.json metrics.readmit_window.lightgbm.log_loss.estimate | 0.839976 | PASS |
| 745 | Table 3, lightgbm, Log loss, low | 0.8254 | comparison.json metrics.readmit_window.lightgbm.log_loss.low | 0.825446 | PASS |
| 746 | Table 3, lightgbm, Log loss, high | 0.8538 | comparison.json metrics.readmit_window.lightgbm.log_loss.high | 0.853777 | PASS |
| 747 | Table 3, lightgbm, Brier score, estimate | 0.5059 | comparison.json metrics.readmit_window.lightgbm.brier.estimate | 0.505876 | PASS |
| 748 | Table 3, lightgbm, Brier score, low | 0.4969 | comparison.json metrics.readmit_window.lightgbm.brier.low | 0.496938 | PASS |
| 749 | Table 3, lightgbm, Brier score, high | 0.5148 | comparison.json metrics.readmit_window.lightgbm.brier.high | 0.514770 | PASS |
| 750 | Table 3, lightgbm, ECE, estimate | 0.0066 | comparison.json metrics.readmit_window.lightgbm.ece.estimate | 0.006558 | PASS |
| 751 | Table 3, lightgbm, ECE, low | 0.0071 | comparison.json metrics.readmit_window.lightgbm.ece.low | 0.007077 | PASS |
| 752 | Table 3, lightgbm, ECE, high | 0.0214 | comparison.json metrics.readmit_window.lightgbm.ece.high | 0.021409 | PASS |
| 753 | Table 3, lightgbm, Accuracy, estimate | 0.6096 | comparison.json metrics.readmit_window.lightgbm.accuracy.estimate | 0.609603 | PASS |
| 754 | Table 3, lightgbm, Accuracy, low | 0.5975 | comparison.json metrics.readmit_window.lightgbm.accuracy.low | 0.597456 | PASS |
| 755 | Table 3, lightgbm, Accuracy, high | 0.6216 | comparison.json metrics.readmit_window.lightgbm.accuracy.high | 0.621606 | PASS |
| 756 | Table 3, lightgbm, Macro-F1, estimate | 0.3494 | comparison.json metrics.readmit_window.lightgbm.macro_f1.estimate | 0.349382 | PASS |
| 757 | Table 3, lightgbm, Macro-F1, low | 0.3396 | comparison.json metrics.readmit_window.lightgbm.macro_f1.low | 0.339578 | PASS |
| 758 | Table 3, lightgbm, Macro-F1, high | 0.3593 | comparison.json metrics.readmit_window.lightgbm.macro_f1.high | 0.359309 | PASS |
| 759 | Table 3, lightgbm, Macro-F1, decision weights, estimate | 0.4417 | comparison.json metrics.readmit_window.lightgbm.macro_f1_tuned.estimate | 0.441682 | PASS |
| 760 | Table 3, lightgbm, Macro-F1, decision weights, low | 0.4285 | comparison.json metrics.readmit_window.lightgbm.macro_f1_tuned.low | 0.428486 | PASS |
| 761 | Table 3, lightgbm, Macro-F1, decision weights, high | 0.4564 | comparison.json metrics.readmit_window.lightgbm.macro_f1_tuned.high | 0.456410 | PASS |
| 762 | Table 3, lightgbm, Quadratic weighted kappa, estimate | 0.1081 | comparison.json metrics.readmit_window.lightgbm.quadratic_weighted_kappa.estimate | 0.108113 | PASS |
| 763 | Table 3, lightgbm, Quadratic weighted kappa, low | 0.0912 | comparison.json metrics.readmit_window.lightgbm.quadratic_weighted_kappa.low | 0.091197 | PASS |
| 764 | Table 3, lightgbm, Quadratic weighted kappa, high | 0.1262 | comparison.json metrics.readmit_window.lightgbm.quadratic_weighted_kappa.high | 0.126239 | PASS |
| 765 | Table 3, lightgbm, AUROC, 30 days, estimate | 0.6469 | comparison.json metrics.readmit_window.lightgbm.auroc_30d.estimate | 0.646855 | PASS |
| 766 | Table 3, lightgbm, AUROC, 30 days, low | 0.6226 | comparison.json metrics.readmit_window.lightgbm.auroc_30d.low | 0.622621 | PASS |
| 767 | Table 3, lightgbm, AUROC, 30 days, high | 0.6715 | comparison.json metrics.readmit_window.lightgbm.auroc_30d.high | 0.671493 | PASS |
| 768 | Table 3, lightgbm, Calibration intercept, 30 days, estimate | -0.0306 | comparison.json metrics.readmit_window.lightgbm.calibration_intercept_30d.estimate | -0.030582 | PASS |
| 769 | Table 3, lightgbm, Calibration intercept, 30 days, low | -0.1171 | comparison.json metrics.readmit_window.lightgbm.calibration_intercept_30d.low | -0.117061 | PASS |
| 770 | Table 3, lightgbm, Calibration intercept, 30 days, high | 0.0549 | comparison.json metrics.readmit_window.lightgbm.calibration_intercept_30d.high | 0.054874 | PASS |
| 771 | Table 3, lightgbm, Calibration slope, 30 days, estimate | 0.9781 | comparison.json metrics.readmit_window.lightgbm.calibration_slope_30d.estimate | 0.978150 | PASS |
| 772 | Table 3, lightgbm, Calibration slope, 30 days, low | 0.8240 | comparison.json metrics.readmit_window.lightgbm.calibration_slope_30d.low | 0.824001 | PASS |
| 773 | Table 3, lightgbm, Calibration slope, 30 days, high | 1.1292 | comparison.json metrics.readmit_window.lightgbm.calibration_slope_30d.high | 1.129168 | PASS |
| 774 | Table 3, prior, Log loss, estimate | 0.8861 | comparison.json metrics.readmit_window.prior.log_loss.estimate | 0.886096 | PASS |
| 775 | Table 3, prior, Log loss, low | 0.8734 | comparison.json metrics.readmit_window.prior.log_loss.low | 0.873382 | PASS |
| 776 | Table 3, prior, Log loss, high | 0.8984 | comparison.json metrics.readmit_window.prior.log_loss.high | 0.898439 | PASS |
| 777 | Table 3, prior, Brier score, estimate | 0.5377 | comparison.json metrics.readmit_window.prior.brier.estimate | 0.537695 | PASS |
| 778 | Table 3, prior, Brier score, low | 0.5298 | comparison.json metrics.readmit_window.prior.brier.low | 0.529761 | PASS |
| 779 | Table 3, prior, Brier score, high | 0.5453 | comparison.json metrics.readmit_window.prior.brier.high | 0.545345 | PASS |
| 780 | Table 3, prior, ECE, estimate | 0.0017 | comparison.json metrics.readmit_window.prior.ece.estimate | 0.001669 | PASS |
| 781 | Table 3, prior, ECE, low | 0.0002 | comparison.json metrics.readmit_window.prior.ece.low | 0.000189 | PASS |
| 782 | Table 3, prior, ECE, high | 0.0127 | comparison.json metrics.readmit_window.prior.ece.high | 0.012675 | PASS |
| 783 | Table 3, prior, Accuracy, estimate | 0.5942 | comparison.json metrics.readmit_window.prior.accuracy.estimate | 0.594170 | PASS |
| 784 | Table 3, prior, Accuracy, low | 0.5829 | comparison.json metrics.readmit_window.prior.accuracy.low | 0.582877 | PASS |
| 785 | Table 3, prior, Accuracy, high | 0.6047 | comparison.json metrics.readmit_window.prior.accuracy.high | 0.604744 | PASS |
| 786 | Table 3, prior, Macro-F1, estimate | 0.2485 | comparison.json metrics.readmit_window.prior.macro_f1.estimate | 0.248476 | PASS |
| 787 | Table 3, prior, Macro-F1, low | 0.2455 | comparison.json metrics.readmit_window.prior.macro_f1.low | 0.245493 | PASS |
| 788 | Table 3, prior, Macro-F1, high | 0.2512 | comparison.json metrics.readmit_window.prior.macro_f1.high | 0.251232 | PASS |
| 789 | Table 3, prior, Macro-F1, decision weights, estimate | 0.2485 | comparison.json metrics.readmit_window.prior.macro_f1_tuned.estimate | 0.248476 | PASS |
| 790 | Table 3, prior, Macro-F1, decision weights, low | 0.2455 | comparison.json metrics.readmit_window.prior.macro_f1_tuned.low | 0.245493 | PASS |
| 791 | Table 3, prior, Macro-F1, decision weights, high | 0.2512 | comparison.json metrics.readmit_window.prior.macro_f1_tuned.high | 0.251232 | PASS |
| 792 | Table 3, prior, Quadratic weighted kappa, estimate | 0.0000 | comparison.json metrics.readmit_window.prior.quadratic_weighted_kappa.estimate | 0.000000 | PASS |
| 793 | Table 3, prior, Quadratic weighted kappa, low | 0.0000 | comparison.json metrics.readmit_window.prior.quadratic_weighted_kappa.low | 0.000000 | PASS |
| 794 | Table 3, prior, Quadratic weighted kappa, high | 0.0000 | comparison.json metrics.readmit_window.prior.quadratic_weighted_kappa.high | 0.000000 | PASS |
| 795 | Table 3, prior, AUROC, 30 days, estimate | 0.5000 | comparison.json metrics.readmit_window.prior.auroc_30d.estimate | 0.500000 | PASS |
| 796 | Table 3, prior, AUROC, 30 days, low | 0.5000 | comparison.json metrics.readmit_window.prior.auroc_30d.low | 0.500000 | PASS |
| 797 | Table 3, prior, AUROC, 30 days, high | 0.5000 | comparison.json metrics.readmit_window.prior.auroc_30d.high | 0.500000 | PASS |
| 798 | Table 3, prior, Calibration intercept, 30 days, estimate | -0.0299 | comparison.json metrics.readmit_window.prior.calibration_intercept_30d.estimate | -0.029918 | PASS |
| 799 | Table 3, prior, Calibration intercept, 30 days, low | -0.1120 | comparison.json metrics.readmit_window.prior.calibration_intercept_30d.low | -0.111998 | PASS |
| 800 | Table 3, prior, Calibration intercept, 30 days, high | 0.0537 | comparison.json metrics.readmit_window.prior.calibration_intercept_30d.high | 0.053650 | PASS |
| 801 | Table 3, prior, Calibration slope, 30 days | not computed (constant prediction) | comparison.json metrics.readmit_window.prior.calibration_slope_30d | null | PASS |
| 802 | Table 4, pubmedqa_answer, Log loss, J1 (arm_laya minus jev), estimate | 0.1621 | comparison.json comparisons[0].difference.estimate | 0.162069 | PASS |
| 803 | Table 4, pubmedqa_answer, Log loss, J1 (arm_laya minus jev), low | 0.1030 | comparison.json comparisons[0].difference.low | 0.102994 | PASS |
| 804 | Table 4, pubmedqa_answer, Log loss, J1 (arm_laya minus jev), high | 0.2230 | comparison.json comparisons[0].difference.high | 0.222960 | PASS |
| 805 | Table 4, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev), estimate | 0.1440 | comparison.json comparisons[5].difference.estimate | 0.144030 | PASS |
| 806 | Table 4, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev), low | 0.0860 | comparison.json comparisons[5].difference.low | 0.085996 | PASS |
| 807 | Table 4, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev), high | 0.2071 | comparison.json comparisons[5].difference.high | 0.207081 | PASS |
| 808 | Table 4, pubmedqa_answer, Brier score, J1 (arm_laya minus jev), estimate | 0.1027 | comparison.json comparisons[1].difference.estimate | 0.102743 | PASS |
| 809 | Table 4, pubmedqa_answer, Brier score, J1 (arm_laya minus jev), low | 0.0650 | comparison.json comparisons[1].difference.low | 0.064978 | PASS |
| 810 | Table 4, pubmedqa_answer, Brier score, J1 (arm_laya minus jev), high | 0.1406 | comparison.json comparisons[1].difference.high | 0.140570 | PASS |
| 811 | Table 4, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev), estimate | 0.0964 | comparison.json comparisons[6].difference.estimate | 0.096427 | PASS |
| 812 | Table 4, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev), low | 0.0604 | comparison.json comparisons[6].difference.low | 0.060423 | PASS |
| 813 | Table 4, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev), high | 0.1350 | comparison.json comparisons[6].difference.high | 0.134951 | PASS |
| 814 | Table 4, pubmedqa_answer, ECE, J1 (arm_laya minus jev), estimate | -0.0191 | comparison.json comparisons[2].difference.estimate | -0.019105 | PASS |
| 815 | Table 4, pubmedqa_answer, ECE, J1 (arm_laya minus jev), low | -0.0392 | comparison.json comparisons[2].difference.low | -0.039185 | PASS |
| 816 | Table 4, pubmedqa_answer, ECE, J1 (arm_laya minus jev), high | 0.0283 | comparison.json comparisons[2].difference.high | 0.028270 | PASS |
| 817 | Table 4, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev), estimate | 0.0081 | comparison.json comparisons[7].difference.estimate | 0.008148 | PASS |
| 818 | Table 4, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev), low | -0.0283 | comparison.json comparisons[7].difference.low | -0.028278 | PASS |
| 819 | Table 4, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev), high | 0.0499 | comparison.json comparisons[7].difference.high | 0.049881 | PASS |
| 820 | Table 4, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev), estimate | -0.0620 | comparison.json comparisons[3].difference.estimate | -0.062000 | PASS |
| 821 | Table 4, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev), low | -0.1000 | comparison.json comparisons[3].difference.low | -0.100000 | PASS |
| 822 | Table 4, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev), high | -0.0240 | comparison.json comparisons[3].difference.high | -0.024000 | PASS |
| 823 | Table 4, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev), estimate | -0.0640 | comparison.json comparisons[8].difference.estimate | -0.064000 | PASS |
| 824 | Table 4, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev), low | -0.1020 | comparison.json comparisons[8].difference.low | -0.102000 | PASS |
| 825 | Table 4, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev), high | -0.0280 | comparison.json comparisons[8].difference.high | -0.028000 | PASS |
| 826 | Table 4, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev), estimate | -0.1027 | comparison.json comparisons[4].difference.estimate | -0.102718 | PASS |
| 827 | Table 4, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev), low | -0.1471 | comparison.json comparisons[4].difference.low | -0.147126 | PASS |
| 828 | Table 4, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev), high | -0.0594 | comparison.json comparisons[4].difference.high | -0.059406 | PASS |
| 829 | Table 4, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev), estimate | -0.1035 | comparison.json comparisons[9].difference.estimate | -0.103462 | PASS |
| 830 | Table 4, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev), low | -0.1462 | comparison.json comparisons[9].difference.low | -0.146157 | PASS |
| 831 | Table 4, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev), high | -0.0633 | comparison.json comparisons[9].difference.high | -0.063273 | PASS |
| 832 | Table 4, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev), estimate | 0.1878 | comparison.json comparisons[20].difference.estimate | 0.187782 | PASS |
| 833 | Table 4, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev), low | 0.1305 | comparison.json comparisons[20].difference.low | 0.130486 | PASS |
| 834 | Table 4, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev), high | 0.2371 | comparison.json comparisons[20].difference.high | 0.237135 | PASS |
| 835 | Table 4, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev), estimate | 0.1746 | comparison.json comparisons[25].difference.estimate | 0.174613 | PASS |
| 836 | Table 4, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev), low | 0.1170 | comparison.json comparisons[25].difference.low | 0.116988 | PASS |
| 837 | Table 4, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev), high | 0.2293 | comparison.json comparisons[25].difference.high | 0.229272 | PASS |
| 838 | Table 4, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev), estimate | 0.1432 | comparison.json comparisons[21].difference.estimate | 0.143182 | PASS |
| 839 | Table 4, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev), low | 0.1009 | comparison.json comparisons[21].difference.low | 0.100938 | PASS |
| 840 | Table 4, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev), high | 0.1797 | comparison.json comparisons[21].difference.high | 0.179673 | PASS |
| 841 | Table 4, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev), estimate | 0.1363 | comparison.json comparisons[26].difference.estimate | 0.136311 | PASS |
| 842 | Table 4, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev), low | 0.0941 | comparison.json comparisons[26].difference.low | 0.094131 | PASS |
| 843 | Table 4, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev), high | 0.1775 | comparison.json comparisons[26].difference.high | 0.177499 | PASS |
| 844 | Table 4, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev), estimate | -0.0022 | comparison.json comparisons[22].difference.estimate | -0.002238 | PASS |
| 845 | Table 4, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev), low | -0.0261 | comparison.json comparisons[22].difference.low | -0.026108 | PASS |
| 846 | Table 4, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev), high | 0.0410 | comparison.json comparisons[22].difference.high | 0.040991 | PASS |
| 847 | Table 4, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev), estimate | 0.0034 | comparison.json comparisons[27].difference.estimate | 0.003426 | PASS |
| 848 | Table 4, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev), low | -0.0264 | comparison.json comparisons[27].difference.low | -0.026371 | PASS |
| 849 | Table 4, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev), high | 0.0432 | comparison.json comparisons[27].difference.high | 0.043178 | PASS |
| 850 | Table 4, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev), estimate | -0.1079 | comparison.json comparisons[23].difference.estimate | -0.107865 | PASS |
| 851 | Table 4, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev), low | -0.1438 | comparison.json comparisons[23].difference.low | -0.143820 | PASS |
| 852 | Table 4, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev), high | -0.0697 | comparison.json comparisons[23].difference.high | -0.069663 | PASS |
| 853 | Table 4, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev), estimate | -0.1101 | comparison.json comparisons[28].difference.estimate | -0.110112 | PASS |
| 854 | Table 4, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev), low | -0.1483 | comparison.json comparisons[28].difference.low | -0.148315 | PASS |
| 855 | Table 4, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev), high | -0.0697 | comparison.json comparisons[28].difference.high | -0.069663 | PASS |
| 856 | Table 4, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev), estimate | -0.1072 | comparison.json comparisons[24].difference.estimate | -0.107152 | PASS |
| 857 | Table 4, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev), low | -0.1434 | comparison.json comparisons[24].difference.low | -0.143394 | PASS |
| 858 | Table 4, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev), high | -0.0680 | comparison.json comparisons[24].difference.high | -0.068035 | PASS |
| 859 | Table 4, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev), estimate | -0.1076 | comparison.json comparisons[29].difference.estimate | -0.107582 | PASS |
| 860 | Table 4, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev), low | -0.1460 | comparison.json comparisons[29].difference.low | -0.146030 | PASS |
| 861 | Table 4, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev), high | -0.0684 | comparison.json comparisons[29].difference.high | -0.068430 | PASS |
| 862 | Table 4, readmit_window, Log loss, J1 (arm_laya minus jev), estimate | -0.1210 | comparison.json comparisons[40].difference.estimate | -0.121033 | PASS |
| 863 | Table 4, readmit_window, Log loss, J1 (arm_laya minus jev), low | -0.1305 | comparison.json comparisons[40].difference.low | -0.130493 | PASS |
| 864 | Table 4, readmit_window, Log loss, J1 (arm_laya minus jev), high | -0.1109 | comparison.json comparisons[40].difference.high | -0.110915 | PASS |
| 865 | Table 4, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev), estimate | -0.1192 | comparison.json comparisons[50].difference.estimate | -0.119184 | PASS |
| 866 | Table 4, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev), low | -0.1283 | comparison.json comparisons[50].difference.low | -0.128335 | PASS |
| 867 | Table 4, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev), high | -0.1096 | comparison.json comparisons[50].difference.high | -0.109603 | PASS |
| 868 | Table 4, readmit_window, Brier score, J1 (arm_laya minus jev), estimate | -0.0542 | comparison.json comparisons[41].difference.estimate | -0.054175 | PASS |
| 869 | Table 4, readmit_window, Brier score, J1 (arm_laya minus jev), low | -0.0587 | comparison.json comparisons[41].difference.low | -0.058699 | PASS |
| 870 | Table 4, readmit_window, Brier score, J1 (arm_laya minus jev), high | -0.0494 | comparison.json comparisons[41].difference.high | -0.049402 | PASS |
| 871 | Table 4, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev), estimate | -0.0525 | comparison.json comparisons[51].difference.estimate | -0.052505 | PASS |
| 872 | Table 4, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev), low | -0.0567 | comparison.json comparisons[51].difference.low | -0.056680 | PASS |
| 873 | Table 4, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev), high | -0.0483 | comparison.json comparisons[51].difference.high | -0.048311 | PASS |
| 874 | Table 4, readmit_window, ECE, J1 (arm_laya minus jev), estimate | -0.0279 | comparison.json comparisons[42].difference.estimate | -0.027891 | PASS |
| 875 | Table 4, readmit_window, ECE, J1 (arm_laya minus jev), low | -0.0418 | comparison.json comparisons[42].difference.low | -0.041772 | PASS |
| 876 | Table 4, readmit_window, ECE, J1 (arm_laya minus jev), high | -0.0072 | comparison.json comparisons[42].difference.high | -0.007169 | PASS |
| 877 | Table 4, readmit_window, ECE, J2 (s5_final_fresh_head minus jev), estimate | -0.0107 | comparison.json comparisons[52].difference.estimate | -0.010749 | PASS |
| 878 | Table 4, readmit_window, ECE, J2 (s5_final_fresh_head minus jev), low | -0.0277 | comparison.json comparisons[52].difference.low | -0.027696 | PASS |
| 879 | Table 4, readmit_window, ECE, J2 (s5_final_fresh_head minus jev), high | 0.0083 | comparison.json comparisons[52].difference.high | 0.008309 | PASS |
| 880 | Table 4, readmit_window, Accuracy, J1 (arm_laya minus jev), estimate | 0.0103 | comparison.json comparisons[43].difference.estimate | 0.010289 | PASS |
| 881 | Table 4, readmit_window, Accuracy, J1 (arm_laya minus jev), low | 0.0057 | comparison.json comparisons[43].difference.low | 0.005712 | PASS |
| 882 | Table 4, readmit_window, Accuracy, J1 (arm_laya minus jev), high | 0.0149 | comparison.json comparisons[43].difference.high | 0.014861 | PASS |
| 883 | Table 4, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev), estimate | 0.0077 | comparison.json comparisons[53].difference.estimate | 0.007716 | PASS |
| 884 | Table 4, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev), low | 0.0034 | comparison.json comparisons[53].difference.low | 0.003430 | PASS |
| 885 | Table 4, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev), high | 0.0121 | comparison.json comparisons[53].difference.high | 0.012150 | PASS |
| 886 | Table 4, readmit_window, Macro-F1, J1 (arm_laya minus jev), estimate | 0.0449 | comparison.json comparisons[44].difference.estimate | 0.044907 | PASS |
| 887 | Table 4, readmit_window, Macro-F1, J1 (arm_laya minus jev), low | 0.0382 | comparison.json comparisons[44].difference.low | 0.038193 | PASS |
| 888 | Table 4, readmit_window, Macro-F1, J1 (arm_laya minus jev), high | 0.0515 | comparison.json comparisons[44].difference.high | 0.051530 | PASS |
| 889 | Table 4, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev), estimate | 0.0409 | comparison.json comparisons[54].difference.estimate | 0.040884 | PASS |
| 890 | Table 4, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev), low | 0.0346 | comparison.json comparisons[54].difference.low | 0.034624 | PASS |
| 891 | Table 4, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev), high | 0.0478 | comparison.json comparisons[54].difference.high | 0.047778 | PASS |
| 892 | Table 4, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev), estimate | 0.0743 | comparison.json comparisons[45].difference.estimate | 0.074264 | PASS |
| 893 | Table 4, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev), low | 0.0577 | comparison.json comparisons[45].difference.low | 0.057660 | PASS |
| 894 | Table 4, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev), high | 0.0907 | comparison.json comparisons[45].difference.high | 0.090698 | PASS |
| 895 | Table 4, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev), estimate | 0.0742 | comparison.json comparisons[55].difference.estimate | 0.074181 | PASS |
| 896 | Table 4, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev), low | 0.0571 | comparison.json comparisons[55].difference.low | 0.057056 | PASS |
| 897 | Table 4, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev), high | 0.0897 | comparison.json comparisons[55].difference.high | 0.089682 | PASS |
| 898 | Table 4, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev), estimate | 0.0537 | comparison.json comparisons[46].difference.estimate | 0.053685 | PASS |
| 899 | Table 4, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev), low | 0.0422 | comparison.json comparisons[46].difference.low | 0.042249 | PASS |
| 900 | Table 4, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev), high | 0.0657 | comparison.json comparisons[46].difference.high | 0.065671 | PASS |
| 901 | Table 4, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev), estimate | 0.0459 | comparison.json comparisons[56].difference.estimate | 0.045926 | PASS |
| 902 | Table 4, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev), low | 0.0357 | comparison.json comparisons[56].difference.low | 0.035663 | PASS |
| 903 | Table 4, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev), high | 0.0573 | comparison.json comparisons[56].difference.high | 0.057321 | PASS |
| 904 | Table 4, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev), estimate | 0.0867 | comparison.json comparisons[47].difference.estimate | 0.086736 | PASS |
| 905 | Table 4, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev), low | 0.0619 | comparison.json comparisons[47].difference.low | 0.061867 | PASS |
| 906 | Table 4, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev), high | 0.1134 | comparison.json comparisons[47].difference.high | 0.113411 | PASS |
| 907 | Table 4, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev), estimate | 0.0852 | comparison.json comparisons[57].difference.estimate | 0.085205 | PASS |
| 908 | Table 4, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev), low | 0.0594 | comparison.json comparisons[57].difference.low | 0.059439 | PASS |
| 909 | Table 4, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev), high | 0.1121 | comparison.json comparisons[57].difference.high | 0.112063 | PASS |
| 910 | Table 4, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev), estimate | 1.0859 | comparison.json comparisons[48].difference.estimate | 1.085887 | PASS |
| 911 | Table 4, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev), low | 1.0748 | comparison.json comparisons[48].difference.low | 1.074794 | PASS |
| 912 | Table 4, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev), high | 1.0962 | comparison.json comparisons[48].difference.high | 1.096182 | PASS |
| 913 | Table 4, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev), estimate | 1.1072 | comparison.json comparisons[58].difference.estimate | 1.107152 | PASS |
| 914 | Table 4, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev), low | 1.0958 | comparison.json comparisons[58].difference.low | 1.095835 | PASS |
| 915 | Table 4, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev), high | 1.1187 | comparison.json comparisons[58].difference.high | 1.118660 | PASS |
| 916 | Table 4, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev), estimate | -0.3473 | comparison.json comparisons[49].difference.estimate | -0.347298 | PASS |
| 917 | Table 4, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev), low | -0.8014 | comparison.json comparisons[49].difference.low | -0.801430 | PASS |
| 918 | Table 4, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev), high | 0.1174 | comparison.json comparisons[49].difference.high | 0.117404 | PASS |
| 919 | Table 4, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev), estimate | -0.3906 | comparison.json comparisons[59].difference.estimate | -0.390562 | PASS |
| 920 | Table 4, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev), low | -0.8542 | comparison.json comparisons[59].difference.low | -0.854167 | PASS |
| 921 | Table 4, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev), high | 0.0935 | comparison.json comparisons[59].difference.high | 0.093534 | PASS |
| 922 | Table 5, pubmedqa_answer, Log loss, J1 (arm_laya minus jev-raw), estimate | -0.0329 | comparison.json comparisons[10].difference.estimate | -0.032866 | PASS |
| 923 | Table 5, pubmedqa_answer, Log loss, J1 (arm_laya minus jev-raw), low | -0.1445 | comparison.json comparisons[10].difference.low | -0.144473 | PASS |
| 924 | Table 5, pubmedqa_answer, Log loss, J1 (arm_laya minus jev-raw), high | 0.0787 | comparison.json comparisons[10].difference.high | 0.078740 | PASS |
| 925 | Table 5, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.0509 | comparison.json comparisons[15].difference.estimate | -0.050905 | PASS |
| 926 | Table 5, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev-raw), low | -0.1567 | comparison.json comparisons[15].difference.low | -0.156730 | PASS |
| 927 | Table 5, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev-raw), high | 0.0630 | comparison.json comparisons[15].difference.high | 0.062958 | PASS |
| 928 | Table 5, pubmedqa_answer, Brier score, J1 (arm_laya minus jev-raw), estimate | 0.0675 | comparison.json comparisons[11].difference.estimate | 0.067542 | PASS |
| 929 | Table 5, pubmedqa_answer, Brier score, J1 (arm_laya minus jev-raw), low | 0.0212 | comparison.json comparisons[11].difference.low | 0.021184 | PASS |
| 930 | Table 5, pubmedqa_answer, Brier score, J1 (arm_laya minus jev-raw), high | 0.1116 | comparison.json comparisons[11].difference.high | 0.111619 | PASS |
| 931 | Table 5, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.0612 | comparison.json comparisons[16].difference.estimate | 0.061227 | PASS |
| 932 | Table 5, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev-raw), low | 0.0163 | comparison.json comparisons[16].difference.low | 0.016271 | PASS |
| 933 | Table 5, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev-raw), high | 0.1089 | comparison.json comparisons[16].difference.high | 0.108947 | PASS |
| 934 | Table 5, pubmedqa_answer, ECE, J1 (arm_laya minus jev-raw), estimate | -0.1168 | comparison.json comparisons[12].difference.estimate | -0.116790 | PASS |
| 935 | Table 5, pubmedqa_answer, ECE, J1 (arm_laya minus jev-raw), low | -0.1306 | comparison.json comparisons[12].difference.low | -0.130643 | PASS |
| 936 | Table 5, pubmedqa_answer, ECE, J1 (arm_laya minus jev-raw), high | -0.0505 | comparison.json comparisons[12].difference.high | -0.050516 | PASS |
| 937 | Table 5, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.0895 | comparison.json comparisons[17].difference.estimate | -0.089537 | PASS |
| 938 | Table 5, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev-raw), low | -0.1130 | comparison.json comparisons[17].difference.low | -0.112976 | PASS |
| 939 | Table 5, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev-raw), high | -0.0402 | comparison.json comparisons[17].difference.high | -0.040220 | PASS |
| 940 | Table 5, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev-raw), estimate | -0.0620 | comparison.json comparisons[13].difference.estimate | -0.062000 | PASS |
| 941 | Table 5, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev-raw), low | -0.1000 | comparison.json comparisons[13].difference.low | -0.100000 | PASS |
| 942 | Table 5, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev-raw), high | -0.0240 | comparison.json comparisons[13].difference.high | -0.024000 | PASS |
| 943 | Table 5, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.0640 | comparison.json comparisons[18].difference.estimate | -0.064000 | PASS |
| 944 | Table 5, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev-raw), low | -0.1020 | comparison.json comparisons[18].difference.low | -0.102000 | PASS |
| 945 | Table 5, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev-raw), high | -0.0280 | comparison.json comparisons[18].difference.high | -0.028000 | PASS |
| 946 | Table 5, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev-raw), estimate | -0.1027 | comparison.json comparisons[14].difference.estimate | -0.102718 | PASS |
| 947 | Table 5, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev-raw), low | -0.1471 | comparison.json comparisons[14].difference.low | -0.147126 | PASS |
| 948 | Table 5, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev-raw), high | -0.0594 | comparison.json comparisons[14].difference.high | -0.059406 | PASS |
| 949 | Table 5, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.1035 | comparison.json comparisons[19].difference.estimate | -0.103462 | PASS |
| 950 | Table 5, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), low | -0.1462 | comparison.json comparisons[19].difference.low | -0.146157 | PASS |
| 951 | Table 5, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), high | -0.0633 | comparison.json comparisons[19].difference.high | -0.063273 | PASS |
| 952 | Table 5, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev-raw), estimate | 0.1187 | comparison.json comparisons[30].difference.estimate | 0.118715 | PASS |
| 953 | Table 5, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev-raw), low | 0.0151 | comparison.json comparisons[30].difference.low | 0.015098 | PASS |
| 954 | Table 5, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev-raw), high | 0.2118 | comparison.json comparisons[30].difference.high | 0.211764 | PASS |
| 955 | Table 5, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.1055 | comparison.json comparisons[35].difference.estimate | 0.105546 | PASS |
| 956 | Table 5, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev-raw), low | 0.0067 | comparison.json comparisons[35].difference.low | 0.006683 | PASS |
| 957 | Table 5, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev-raw), high | 0.1948 | comparison.json comparisons[35].difference.high | 0.194829 | PASS |
| 958 | Table 5, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev-raw), estimate | 0.1346 | comparison.json comparisons[31].difference.estimate | 0.134593 | PASS |
| 959 | Table 5, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev-raw), low | 0.0865 | comparison.json comparisons[31].difference.low | 0.086491 | PASS |
| 960 | Table 5, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev-raw), high | 0.1782 | comparison.json comparisons[31].difference.high | 0.178214 | PASS |
| 961 | Table 5, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.1277 | comparison.json comparisons[36].difference.estimate | 0.127722 | PASS |
| 962 | Table 5, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev-raw), low | 0.0791 | comparison.json comparisons[36].difference.low | 0.079145 | PASS |
| 963 | Table 5, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev-raw), high | 0.1739 | comparison.json comparisons[36].difference.high | 0.173881 | PASS |
| 964 | Table 5, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev-raw), estimate | -0.0187 | comparison.json comparisons[32].difference.estimate | -0.018728 | PASS |
| 965 | Table 5, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev-raw), low | -0.0456 | comparison.json comparisons[32].difference.low | -0.045560 | PASS |
| 966 | Table 5, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev-raw), high | 0.0307 | comparison.json comparisons[32].difference.high | 0.030690 | PASS |
| 967 | Table 5, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.0131 | comparison.json comparisons[37].difference.estimate | -0.013063 | PASS |
| 968 | Table 5, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev-raw), low | -0.0402 | comparison.json comparisons[37].difference.low | -0.040208 | PASS |
| 969 | Table 5, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev-raw), high | 0.0258 | comparison.json comparisons[37].difference.high | 0.025843 | PASS |
| 970 | Table 5, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev-raw), estimate | -0.1079 | comparison.json comparisons[33].difference.estimate | -0.107865 | PASS |
| 971 | Table 5, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev-raw), low | -0.1438 | comparison.json comparisons[33].difference.low | -0.143820 | PASS |
| 972 | Table 5, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev-raw), high | -0.0697 | comparison.json comparisons[33].difference.high | -0.069663 | PASS |
| 973 | Table 5, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.1101 | comparison.json comparisons[38].difference.estimate | -0.110112 | PASS |
| 974 | Table 5, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev-raw), low | -0.1483 | comparison.json comparisons[38].difference.low | -0.148315 | PASS |
| 975 | Table 5, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev-raw), high | -0.0697 | comparison.json comparisons[38].difference.high | -0.069663 | PASS |
| 976 | Table 5, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev-raw), estimate | -0.1072 | comparison.json comparisons[34].difference.estimate | -0.107152 | PASS |
| 977 | Table 5, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev-raw), low | -0.1434 | comparison.json comparisons[34].difference.low | -0.143394 | PASS |
| 978 | Table 5, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev-raw), high | -0.0680 | comparison.json comparisons[34].difference.high | -0.068035 | PASS |
| 979 | Table 5, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.1076 | comparison.json comparisons[39].difference.estimate | -0.107582 | PASS |
| 980 | Table 5, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), low | -0.1460 | comparison.json comparisons[39].difference.low | -0.146030 | PASS |
| 981 | Table 5, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), high | -0.0684 | comparison.json comparisons[39].difference.high | -0.068430 | PASS |
| 982 | Table 5, readmit_window, Log loss, J1 (arm_laya minus jev-raw), estimate | -0.9443 | comparison.json comparisons[60].difference.estimate | -0.944282 | PASS |
| 983 | Table 5, readmit_window, Log loss, J1 (arm_laya minus jev-raw), low | -0.9876 | comparison.json comparisons[60].difference.low | -0.987592 | PASS |
| 984 | Table 5, readmit_window, Log loss, J1 (arm_laya minus jev-raw), high | -0.9034 | comparison.json comparisons[60].difference.high | -0.903400 | PASS |
| 985 | Table 5, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.9424 | comparison.json comparisons[70].difference.estimate | -0.942433 | PASS |
| 986 | Table 5, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev-raw), low | -0.9860 | comparison.json comparisons[70].difference.low | -0.985988 | PASS |
| 987 | Table 5, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev-raw), high | -0.9021 | comparison.json comparisons[70].difference.high | -0.902061 | PASS |
| 988 | Table 5, readmit_window, Brier score, J1 (arm_laya minus jev-raw), estimate | -0.2464 | comparison.json comparisons[61].difference.estimate | -0.246405 | PASS |
| 989 | Table 5, readmit_window, Brier score, J1 (arm_laya minus jev-raw), low | -0.2612 | comparison.json comparisons[61].difference.low | -0.261216 | PASS |
| 990 | Table 5, readmit_window, Brier score, J1 (arm_laya minus jev-raw), high | -0.2329 | comparison.json comparisons[61].difference.high | -0.232870 | PASS |
| 991 | Table 5, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.2447 | comparison.json comparisons[71].difference.estimate | -0.244735 | PASS |
| 992 | Table 5, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev-raw), low | -0.2591 | comparison.json comparisons[71].difference.low | -0.259061 | PASS |
| 993 | Table 5, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev-raw), high | -0.2316 | comparison.json comparisons[71].difference.high | -0.231576 | PASS |
| 994 | Table 5, readmit_window, ECE, J1 (arm_laya minus jev-raw), estimate | -0.3463 | comparison.json comparisons[62].difference.estimate | -0.346340 | PASS |
| 995 | Table 5, readmit_window, ECE, J1 (arm_laya minus jev-raw), low | -0.3544 | comparison.json comparisons[62].difference.low | -0.354372 | PASS |
| 996 | Table 5, readmit_window, ECE, J1 (arm_laya minus jev-raw), high | -0.3311 | comparison.json comparisons[62].difference.high | -0.331091 | PASS |
| 997 | Table 5, readmit_window, ECE, J2 (s5_final_fresh_head minus jev-raw), estimate | -0.3292 | comparison.json comparisons[72].difference.estimate | -0.329199 | PASS |
| 998 | Table 5, readmit_window, ECE, J2 (s5_final_fresh_head minus jev-raw), low | -0.3397 | comparison.json comparisons[72].difference.low | -0.339673 | PASS |
| 999 | Table 5, readmit_window, ECE, J2 (s5_final_fresh_head minus jev-raw), high | -0.3179 | comparison.json comparisons[72].difference.high | -0.317932 | PASS |
| 1000 | Table 5, readmit_window, Accuracy, J1 (arm_laya minus jev-raw), estimate | 0.0103 | comparison.json comparisons[63].difference.estimate | 0.010289 | PASS |
| 1001 | Table 5, readmit_window, Accuracy, J1 (arm_laya minus jev-raw), low | 0.0057 | comparison.json comparisons[63].difference.low | 0.005712 | PASS |
| 1002 | Table 5, readmit_window, Accuracy, J1 (arm_laya minus jev-raw), high | 0.0149 | comparison.json comparisons[63].difference.high | 0.014861 | PASS |
| 1003 | Table 5, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.0077 | comparison.json comparisons[73].difference.estimate | 0.007716 | PASS |
| 1004 | Table 5, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev-raw), low | 0.0034 | comparison.json comparisons[73].difference.low | 0.003430 | PASS |
| 1005 | Table 5, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev-raw), high | 0.0121 | comparison.json comparisons[73].difference.high | 0.012150 | PASS |
| 1006 | Table 5, readmit_window, Macro-F1, J1 (arm_laya minus jev-raw), estimate | 0.0449 | comparison.json comparisons[64].difference.estimate | 0.044907 | PASS |
| 1007 | Table 5, readmit_window, Macro-F1, J1 (arm_laya minus jev-raw), low | 0.0382 | comparison.json comparisons[64].difference.low | 0.038193 | PASS |
| 1008 | Table 5, readmit_window, Macro-F1, J1 (arm_laya minus jev-raw), high | 0.0515 | comparison.json comparisons[64].difference.high | 0.051530 | PASS |
| 1009 | Table 5, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.0409 | comparison.json comparisons[74].difference.estimate | 0.040884 | PASS |
| 1010 | Table 5, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), low | 0.0346 | comparison.json comparisons[74].difference.low | 0.034624 | PASS |
| 1011 | Table 5, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev-raw), high | 0.0478 | comparison.json comparisons[74].difference.high | 0.047778 | PASS |
| 1012 | Table 5, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev-raw), estimate | 0.1233 | comparison.json comparisons[65].difference.estimate | 0.123271 | PASS |
| 1013 | Table 5, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev-raw), low | 0.1076 | comparison.json comparisons[65].difference.low | 0.107649 | PASS |
| 1014 | Table 5, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev-raw), high | 0.1394 | comparison.json comparisons[65].difference.high | 0.139431 | PASS |
| 1015 | Table 5, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.1232 | comparison.json comparisons[75].difference.estimate | 0.123188 | PASS |
| 1016 | Table 5, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev-raw), low | 0.1069 | comparison.json comparisons[75].difference.low | 0.106890 | PASS |
| 1017 | Table 5, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev-raw), high | 0.1394 | comparison.json comparisons[75].difference.high | 0.139445 | PASS |
| 1018 | Table 5, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev-raw), estimate | 0.0537 | comparison.json comparisons[66].difference.estimate | 0.053685 | PASS |
| 1019 | Table 5, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev-raw), low | 0.0422 | comparison.json comparisons[66].difference.low | 0.042249 | PASS |
| 1020 | Table 5, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev-raw), high | 0.0657 | comparison.json comparisons[66].difference.high | 0.065671 | PASS |
| 1021 | Table 5, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.0459 | comparison.json comparisons[76].difference.estimate | 0.045926 | PASS |
| 1022 | Table 5, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev-raw), low | 0.0357 | comparison.json comparisons[76].difference.low | 0.035663 | PASS |
| 1023 | Table 5, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev-raw), high | 0.0573 | comparison.json comparisons[76].difference.high | 0.057321 | PASS |
| 1024 | Table 5, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev-raw), estimate | 0.0740 | comparison.json comparisons[67].difference.estimate | 0.073979 | PASS |
| 1025 | Table 5, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev-raw), low | 0.0490 | comparison.json comparisons[67].difference.low | 0.048977 | PASS |
| 1026 | Table 5, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev-raw), high | 0.0993 | comparison.json comparisons[67].difference.high | 0.099261 | PASS |
| 1027 | Table 5, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.0724 | comparison.json comparisons[77].difference.estimate | 0.072447 | PASS |
| 1028 | Table 5, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev-raw), low | 0.0471 | comparison.json comparisons[77].difference.low | 0.047099 | PASS |
| 1029 | Table 5, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev-raw), high | 0.0987 | comparison.json comparisons[77].difference.high | 0.098679 | PASS |
| 1030 | Table 5, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev-raw), estimate | -1.2736 | comparison.json comparisons[68].difference.estimate | -1.273577 | PASS |
| 1031 | Table 5, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev-raw), low | -1.3010 | comparison.json comparisons[68].difference.low | -1.301025 | PASS |
| 1032 | Table 5, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev-raw), high | -1.2435 | comparison.json comparisons[68].difference.high | -1.243464 | PASS |
| 1033 | Table 5, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev-raw), estimate | -1.2523 | comparison.json comparisons[78].difference.estimate | -1.252312 | PASS |
| 1034 | Table 5, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev-raw), low | -1.2804 | comparison.json comparisons[78].difference.low | -1.280372 | PASS |
| 1035 | Table 5, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev-raw), high | -1.2217 | comparison.json comparisons[78].difference.high | -1.221710 | PASS |
| 1036 | Table 5, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev-raw), estimate | 0.8624 | comparison.json comparisons[69].difference.estimate | 0.862380 | PASS |
| 1037 | Table 5, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev-raw), low | 0.6980 | comparison.json comparisons[69].difference.low | 0.698038 | PASS |
| 1038 | Table 5, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev-raw), high | 1.0304 | comparison.json comparisons[69].difference.high | 1.030404 | PASS |
| 1039 | Table 5, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev-raw), estimate | 0.8191 | comparison.json comparisons[79].difference.estimate | 0.819117 | PASS |
| 1040 | Table 5, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev-raw), low | 0.6667 | comparison.json comparisons[79].difference.low | 0.666711 | PASS |
| 1041 | Table 5, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev-raw), high | 0.9778 | comparison.json comparisons[79].difference.high | 0.977829 | PASS |
| 1042 | Table 6, readmit_window, Log loss, J1 (arm_laya minus jev_base), estimate | -0.1326 | comparison.json comparisons[80].difference.estimate | -0.132578 | PASS |
| 1043 | Table 6, readmit_window, Log loss, J1 (arm_laya minus jev_base), low | -0.1423 | comparison.json comparisons[80].difference.low | -0.142317 | PASS |
| 1044 | Table 6, readmit_window, Log loss, J1 (arm_laya minus jev_base), high | -0.1224 | comparison.json comparisons[80].difference.high | -0.122399 | PASS |
| 1045 | Table 6, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev_base), estimate | -0.1307 | comparison.json comparisons[90].difference.estimate | -0.130729 | PASS |
| 1046 | Table 6, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev_base), low | -0.1399 | comparison.json comparisons[90].difference.low | -0.139950 | PASS |
| 1047 | Table 6, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev_base), high | -0.1210 | comparison.json comparisons[90].difference.high | -0.121022 | PASS |
| 1048 | Table 6, readmit_window, Brier score, J1 (arm_laya minus jev_base), estimate | -0.0607 | comparison.json comparisons[81].difference.estimate | -0.060706 | PASS |
| 1049 | Table 6, readmit_window, Brier score, J1 (arm_laya minus jev_base), low | -0.0654 | comparison.json comparisons[81].difference.low | -0.065449 | PASS |
| 1050 | Table 6, readmit_window, Brier score, J1 (arm_laya minus jev_base), high | -0.0558 | comparison.json comparisons[81].difference.high | -0.055848 | PASS |
| 1051 | Table 6, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev_base), estimate | -0.0590 | comparison.json comparisons[91].difference.estimate | -0.059036 | PASS |
| 1052 | Table 6, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev_base), low | -0.0632 | comparison.json comparisons[91].difference.low | -0.063226 | PASS |
| 1053 | Table 6, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev_base), high | -0.0546 | comparison.json comparisons[91].difference.high | -0.054581 | PASS |
| 1054 | Table 6, readmit_window, ECE, J1 (arm_laya minus jev_base), estimate | -0.0324 | comparison.json comparisons[82].difference.estimate | -0.032379 | PASS |
| 1055 | Table 6, readmit_window, ECE, J1 (arm_laya minus jev_base), low | -0.0456 | comparison.json comparisons[82].difference.low | -0.045631 | PASS |
| 1056 | Table 6, readmit_window, ECE, J1 (arm_laya minus jev_base), high | -0.0139 | comparison.json comparisons[82].difference.high | -0.013882 | PASS |
| 1057 | Table 6, readmit_window, ECE, J2 (s5_final_fresh_head minus jev_base), estimate | -0.0152 | comparison.json comparisons[92].difference.estimate | -0.015238 | PASS |
| 1058 | Table 6, readmit_window, ECE, J2 (s5_final_fresh_head minus jev_base), low | -0.0321 | comparison.json comparisons[92].difference.low | -0.032115 | PASS |
| 1059 | Table 6, readmit_window, ECE, J2 (s5_final_fresh_head minus jev_base), high | 0.0027 | comparison.json comparisons[92].difference.high | 0.002694 | PASS |
| 1060 | Table 6, readmit_window, Accuracy, J1 (arm_laya minus jev_base), estimate | 0.0101 | comparison.json comparisons[83].difference.estimate | 0.010146 | PASS |
| 1061 | Table 6, readmit_window, Accuracy, J1 (arm_laya minus jev_base), low | 0.0054 | comparison.json comparisons[83].difference.low | 0.005427 | PASS |
| 1062 | Table 6, readmit_window, Accuracy, J1 (arm_laya minus jev_base), high | 0.0147 | comparison.json comparisons[83].difference.high | 0.014722 | PASS |
| 1063 | Table 6, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev_base), estimate | 0.0076 | comparison.json comparisons[93].difference.estimate | 0.007574 | PASS |
| 1064 | Table 6, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev_base), low | 0.0031 | comparison.json comparisons[93].difference.low | 0.003144 | PASS |
| 1065 | Table 6, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev_base), high | 0.0120 | comparison.json comparisons[93].difference.high | 0.012003 | PASS |
| 1066 | Table 6, readmit_window, Macro-F1, J1 (arm_laya minus jev_base), estimate | 0.0438 | comparison.json comparisons[84].difference.estimate | 0.043770 | PASS |
| 1067 | Table 6, readmit_window, Macro-F1, J1 (arm_laya minus jev_base), low | 0.0367 | comparison.json comparisons[84].difference.low | 0.036671 | PASS |
| 1068 | Table 6, readmit_window, Macro-F1, J1 (arm_laya minus jev_base), high | 0.0510 | comparison.json comparisons[84].difference.high | 0.051025 | PASS |
| 1069 | Table 6, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev_base), estimate | 0.0397 | comparison.json comparisons[94].difference.estimate | 0.039746 | PASS |
| 1070 | Table 6, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev_base), low | 0.0331 | comparison.json comparisons[94].difference.low | 0.033088 | PASS |
| 1071 | Table 6, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev_base), high | 0.0470 | comparison.json comparisons[94].difference.high | 0.046956 | PASS |
| 1072 | Table 6, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev_base), estimate | 0.0458 | comparison.json comparisons[85].difference.estimate | 0.045841 | PASS |
| 1073 | Table 6, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev_base), low | 0.0274 | comparison.json comparisons[85].difference.low | 0.027435 | PASS |
| 1074 | Table 6, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev_base), high | 0.0650 | comparison.json comparisons[85].difference.high | 0.064951 | PASS |
| 1075 | Table 6, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev_base), estimate | 0.0458 | comparison.json comparisons[95].difference.estimate | 0.045758 | PASS |
| 1076 | Table 6, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev_base), low | 0.0275 | comparison.json comparisons[95].difference.low | 0.027484 | PASS |
| 1077 | Table 6, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev_base), high | 0.0642 | comparison.json comparisons[95].difference.high | 0.064169 | PASS |
| 1078 | Table 6, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev_base), estimate | 0.0520 | comparison.json comparisons[86].difference.estimate | 0.051959 | PASS |
| 1079 | Table 6, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev_base), low | 0.0404 | comparison.json comparisons[86].difference.low | 0.040439 | PASS |
| 1080 | Table 6, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev_base), high | 0.0645 | comparison.json comparisons[86].difference.high | 0.064464 | PASS |
| 1081 | Table 6, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev_base), estimate | 0.0442 | comparison.json comparisons[96].difference.estimate | 0.044200 | PASS |
| 1082 | Table 6, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev_base), low | 0.0335 | comparison.json comparisons[96].difference.low | 0.033477 | PASS |
| 1083 | Table 6, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev_base), high | 0.0561 | comparison.json comparisons[96].difference.high | 0.056126 | PASS |
| 1084 | Table 6, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev_base), estimate | 0.0698 | comparison.json comparisons[87].difference.estimate | 0.069782 | PASS |
| 1085 | Table 6, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev_base), low | 0.0462 | comparison.json comparisons[87].difference.low | 0.046154 | PASS |
| 1086 | Table 6, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev_base), high | 0.0942 | comparison.json comparisons[87].difference.high | 0.094232 | PASS |
| 1087 | Table 6, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev_base), estimate | 0.0683 | comparison.json comparisons[97].difference.estimate | 0.068250 | PASS |
| 1088 | Table 6, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev_base), low | 0.0417 | comparison.json comparisons[97].difference.low | 0.041681 | PASS |
| 1089 | Table 6, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev_base), high | 0.0939 | comparison.json comparisons[97].difference.high | 0.093860 | PASS |
| 1090 | Table 6, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev_base), estimate | 1.1585 | comparison.json comparisons[88].difference.estimate | 1.158459 | PASS |
| 1091 | Table 6, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev_base), low | 1.1474 | comparison.json comparisons[88].difference.low | 1.147386 | PASS |
| 1092 | Table 6, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev_base), high | 1.1683 | comparison.json comparisons[88].difference.high | 1.168279 | PASS |
| 1093 | Table 6, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev_base), estimate | 1.1797 | comparison.json comparisons[98].difference.estimate | 1.179724 | PASS |
| 1094 | Table 6, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev_base), low | 1.1679 | comparison.json comparisons[98].difference.low | 1.167874 | PASS |
| 1095 | Table 6, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev_base), high | 1.1911 | comparison.json comparisons[98].difference.high | 1.191146 | PASS |
| 1096 | Table 6, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev_base), estimate | -0.4780 | comparison.json comparisons[89].difference.estimate | -0.478033 | PASS |
| 1097 | Table 6, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev_base), low | -0.8888 | comparison.json comparisons[89].difference.low | -0.888789 | PASS |
| 1098 | Table 6, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev_base), high | -0.0702 | comparison.json comparisons[89].difference.high | -0.070242 | PASS |
| 1099 | Table 6, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev_base), estimate | -0.5213 | comparison.json comparisons[99].difference.estimate | -0.521296 | PASS |
| 1100 | Table 6, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev_base), low | -0.9477 | comparison.json comparisons[99].difference.low | -0.947685 | PASS |
| 1101 | Table 6, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev_base), high | -0.0913 | comparison.json comparisons[99].difference.high | -0.091304 | PASS |
| 1102 | Table 7, pubmedqa_answer, jev minus prior, Log loss, estimate | -0.5785 | comparison.json comparisons[100].difference.estimate | -0.578540 | PASS |
| 1103 | Table 7, pubmedqa_answer, jev minus prior, Log loss, low | -0.6824 | comparison.json comparisons[100].difference.low | -0.682412 | PASS |
| 1104 | Table 7, pubmedqa_answer, jev minus prior, Log loss, high | -0.4797 | comparison.json comparisons[100].difference.high | -0.479661 | PASS |
| 1105 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Log loss, estimate | -0.4624 | comparison.json comparisons[101].difference.estimate | -0.462351 | PASS |
| 1106 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Log loss, low | -0.5352 | comparison.json comparisons[101].difference.low | -0.535223 | PASS |
| 1107 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Log loss, high | -0.3891 | comparison.json comparisons[101].difference.high | -0.389090 | PASS |
| 1108 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Brier score, estimate | -0.3139 | comparison.json comparisons[102].difference.estimate | -0.313904 | PASS |
| 1109 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Brier score, low | -0.3592 | comparison.json comparisons[102].difference.low | -0.359155 | PASS |
| 1110 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Brier score, high | -0.2699 | comparison.json comparisons[102].difference.high | -0.269921 | PASS |
| 1111 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, ECE, estimate | -0.0331 | comparison.json comparisons[103].difference.estimate | -0.033059 | PASS |
| 1112 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, ECE, low | -0.0739 | comparison.json comparisons[103].difference.low | -0.073922 | PASS |
| 1113 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, ECE, high | 0.0229 | comparison.json comparisons[103].difference.high | 0.022884 | PASS |
| 1114 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Accuracy, estimate | 0.2620 | comparison.json comparisons[104].difference.estimate | 0.262000 | PASS |
| 1115 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Accuracy, low | 0.2140 | comparison.json comparisons[104].difference.low | 0.214000 | PASS |
| 1116 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Accuracy, high | 0.3160 | comparison.json comparisons[104].difference.high | 0.316000 | PASS |
| 1117 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Macro-F1, estimate | 0.3144 | comparison.json comparisons[105].difference.estimate | 0.314378 | PASS |
| 1118 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Macro-F1, low | 0.2614 | comparison.json comparisons[105].difference.low | 0.261374 | PASS |
| 1119 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Macro-F1, high | 0.3727 | comparison.json comparisons[105].difference.high | 0.372681 | PASS |
| 1120 | Table 7, pubmedqa_yes_no, jev minus prior, Log loss, estimate | -0.4106 | comparison.json comparisons[106].difference.estimate | -0.410557 | PASS |
| 1121 | Table 7, pubmedqa_yes_no, jev minus prior, Log loss, low | -0.4639 | comparison.json comparisons[106].difference.low | -0.463860 | PASS |
| 1122 | Table 7, pubmedqa_yes_no, jev minus prior, Log loss, high | -0.3493 | comparison.json comparisons[106].difference.high | -0.349274 | PASS |
| 1123 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Log loss, estimate | -0.3933 | comparison.json comparisons[107].difference.estimate | -0.393333 | PASS |
| 1124 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Log loss, low | -0.4474 | comparison.json comparisons[107].difference.low | -0.447387 | PASS |
| 1125 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Log loss, high | -0.3352 | comparison.json comparisons[107].difference.high | -0.335208 | PASS |
| 1126 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Brier score, estimate | -0.3150 | comparison.json comparisons[108].difference.estimate | -0.314954 | PASS |
| 1127 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Brier score, low | -0.3568 | comparison.json comparisons[108].difference.low | -0.356761 | PASS |
| 1128 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Brier score, high | -0.2719 | comparison.json comparisons[108].difference.high | -0.271897 | PASS |
| 1129 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, ECE, estimate | 0.0070 | comparison.json comparisons[109].difference.estimate | 0.007026 | PASS |
| 1130 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, ECE, low | -0.0417 | comparison.json comparisons[109].difference.low | -0.041700 | PASS |
| 1131 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, ECE, high | 0.0410 | comparison.json comparisons[109].difference.high | 0.041043 | PASS |
| 1132 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Accuracy, estimate | 0.2719 | comparison.json comparisons[110].difference.estimate | 0.271910 | PASS |
| 1133 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Accuracy, low | 0.2202 | comparison.json comparisons[110].difference.low | 0.220169 | PASS |
| 1134 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Accuracy, high | 0.3236 | comparison.json comparisons[110].difference.high | 0.323596 | PASS |
| 1135 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Macro-F1, estimate | 0.4498 | comparison.json comparisons[111].difference.estimate | 0.449803 | PASS |
| 1136 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Macro-F1, low | 0.3963 | comparison.json comparisons[111].difference.low | 0.396272 | PASS |
| 1137 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Macro-F1, high | 0.4957 | comparison.json comparisons[111].difference.high | 0.495680 | PASS |
| 1138 | Table 7, readmit_window, jev minus prior, Log loss, estimate | 0.0873 | comparison.json comparisons[112].difference.estimate | 0.087290 | PASS |
| 1139 | Table 7, readmit_window, jev minus prior, Log loss, low | 0.0774 | comparison.json comparisons[112].difference.low | 0.077359 | PASS |
| 1140 | Table 7, readmit_window, jev minus prior, Log loss, high | 0.0961 | comparison.json comparisons[112].difference.high | 0.096123 | PASS |
| 1141 | Table 7, readmit_window, jev minus laya_zeroshot, Log loss, estimate | -0.1555 | comparison.json comparisons[113].difference.estimate | -0.155512 | PASS |
| 1142 | Table 7, readmit_window, jev minus laya_zeroshot, Log loss, low | -0.1678 | comparison.json comparisons[113].difference.low | -0.167759 | PASS |
| 1143 | Table 7, readmit_window, jev minus laya_zeroshot, Log loss, high | -0.1422 | comparison.json comparisons[113].difference.high | -0.142209 | PASS |
| 1144 | Table 7, readmit_window, jev minus laya_zeroshot, Brier score, estimate | -0.1176 | comparison.json comparisons[114].difference.estimate | -0.117576 | PASS |
| 1145 | Table 7, readmit_window, jev minus laya_zeroshot, Brier score, low | -0.1263 | comparison.json comparisons[114].difference.low | -0.126276 | PASS |
| 1146 | Table 7, readmit_window, jev minus laya_zeroshot, Brier score, high | -0.1084 | comparison.json comparisons[114].difference.high | -0.108416 | PASS |
| 1147 | Table 7, readmit_window, jev minus laya_zeroshot, ECE, estimate | -0.1759 | comparison.json comparisons[115].difference.estimate | -0.175918 | PASS |
| 1148 | Table 7, readmit_window, jev minus laya_zeroshot, ECE, low | -0.1878 | comparison.json comparisons[115].difference.low | -0.187766 | PASS |
| 1149 | Table 7, readmit_window, jev minus laya_zeroshot, ECE, high | -0.1643 | comparison.json comparisons[115].difference.high | -0.164308 | PASS |
| 1150 | Table 7, readmit_window, jev minus laya_zeroshot, Accuracy, estimate | 0.4646 | comparison.json comparisons[116].difference.estimate | 0.464561 | PASS |
| 1151 | Table 7, readmit_window, jev minus laya_zeroshot, Accuracy, low | 0.4480 | comparison.json comparisons[116].difference.low | 0.447982 | PASS |
| 1152 | Table 7, readmit_window, jev minus laya_zeroshot, Accuracy, high | 0.4806 | comparison.json comparisons[116].difference.high | 0.480569 | PASS |
| 1153 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, estimate | 0.1172 | comparison.json comparisons[117].difference.estimate | 0.117248 | PASS |
| 1154 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, low | 0.1074 | comparison.json comparisons[117].difference.low | 0.107374 | PASS |
| 1155 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, high | 0.1265 | comparison.json comparisons[117].difference.high | 0.126454 | PASS |
| 1156 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, decision weights, estimate | 0.0380 | comparison.json comparisons[118].difference.estimate | 0.038005 | PASS |
| 1157 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, decision weights, low | 0.0235 | comparison.json comparisons[118].difference.low | 0.023542 | PASS |
| 1158 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, decision weights, high | 0.0525 | comparison.json comparisons[118].difference.high | 0.052532 | PASS |
| 1159 | Table 7, readmit_window, jev minus laya_zeroshot, Quadratic weighted kappa, estimate | 0.0033 | comparison.json comparisons[119].difference.estimate | 0.003310 | PASS |
| 1160 | Table 7, readmit_window, jev minus laya_zeroshot, Quadratic weighted kappa, low | -0.0018 | comparison.json comparisons[119].difference.low | -0.001821 | PASS |
| 1161 | Table 7, readmit_window, jev minus laya_zeroshot, Quadratic weighted kappa, high | 0.0086 | comparison.json comparisons[119].difference.high | 0.008562 | PASS |
| 1162 | Table 7, readmit_window, jev minus laya_zeroshot, AUROC, 30 days, estimate | 0.0457 | comparison.json comparisons[120].difference.estimate | 0.045697 | PASS |
| 1163 | Table 7, readmit_window, jev minus laya_zeroshot, AUROC, 30 days, low | 0.0132 | comparison.json comparisons[120].difference.low | 0.013249 | PASS |
| 1164 | Table 7, readmit_window, jev minus laya_zeroshot, AUROC, 30 days, high | 0.0808 | comparison.json comparisons[120].difference.high | 0.080799 | PASS |
| 1165 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration intercept, 30 days, estimate | 0.5493 | comparison.json comparisons[121].difference.estimate | 0.549346 | PASS |
| 1166 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration intercept, 30 days, low | 0.5456 | comparison.json comparisons[121].difference.low | 0.545553 | PASS |
| 1167 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration intercept, 30 days, high | 0.5531 | comparison.json comparisons[121].difference.high | 0.553065 | PASS |
| 1168 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration slope, 30 days, estimate | 0.5100 | comparison.json comparisons[122].difference.estimate | 0.510011 | PASS |
| 1169 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration slope, 30 days, low | -2.1136 | comparison.json comparisons[122].difference.low | -2.113551 | PASS |
| 1170 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration slope, 30 days, high | 3.1162 | comparison.json comparisons[122].difference.high | 3.116189 | PASS |
| 1171 | Table 7, readmit_window, jev minus lightgbm, AUROC, 30 days, estimate | -0.0912 | comparison.json comparisons[123].difference.estimate | -0.091241 | PASS |
| 1172 | Table 7, readmit_window, jev minus lightgbm, AUROC, 30 days, low | -0.1192 | comparison.json comparisons[123].difference.low | -0.119243 | PASS |
| 1173 | Table 7, readmit_window, jev minus lightgbm, AUROC, 30 days, high | -0.0624 | comparison.json comparisons[123].difference.high | -0.062428 | PASS |
| 1174 | Table 7, readmit_window, jev minus lightgbm, Log loss, estimate | 0.1334 | comparison.json comparisons[124].difference.estimate | 0.133410 | PASS |
| 1175 | Table 7, readmit_window, jev minus lightgbm, Log loss, low | 0.1218 | comparison.json comparisons[124].difference.low | 0.121786 | PASS |
| 1176 | Table 7, readmit_window, jev minus lightgbm, Log loss, high | 0.1446 | comparison.json comparisons[124].difference.high | 0.144568 | PASS |
| 1177 | Table 7, readmit_window, jev minus lightgbm, ECE, estimate | 0.0382 | comparison.json comparisons[125].difference.estimate | 0.038218 | PASS |
| 1178 | Table 7, readmit_window, jev minus lightgbm, ECE, low | 0.0178 | comparison.json comparisons[125].difference.low | 0.017777 | PASS |
| 1179 | Table 7, readmit_window, jev minus lightgbm, ECE, high | 0.0424 | comparison.json comparisons[125].difference.high | 0.042428 | PASS |
| 1180 | Table 8, pubmedqa_answer, Jev requests | 950 | comparison.json j4.jev.pubmedqa_answer.requests | 950 | PASS |
| 1181 | Table 8, pubmedqa_answer, Billed input tokens | 720,970 | comparison.json j4.jev.pubmedqa_answer.input_tokens | 720970 | PASS |
| 1182 | Table 8, pubmedqa_answer, Dollars | 0.0303 | comparison.json j4.jev.pubmedqa_answer.dollars | 0.030281 | PASS |
| 1183 | Table 8, pubmedqa_answer, Jev latency, median, ms | 228.9 | comparison.json j4.jev.pubmedqa_answer.latency_ms_median | 228.850000 | PASS |
| 1184 | Table 8, pubmedqa_answer, Jev latency, 95th percentile, ms | 365.5 | comparison.json j4.jev.pubmedqa_answer.latency_ms_p95 | 365.490000 | PASS |
| 1185 | Table 8, pubmedqa_answer, v0.1, median, s per record | 0.9255 | timing_fiorillo.json questions.pubmedqa_answer.seconds_per_record_median | 0.925500 | PASS |
| 1186 | Table 8, pubmedqa_answer, v0.1, 95th percentile, s per record | 1.5620 | timing_fiorillo.json questions.pubmedqa_answer.seconds_per_record_p95 | 1.562000 | PASS |
| 1187 | Table 8, pubmedqa_answer, v0.1, mean, s per record | 0.9981 | timing_fiorillo.json questions.pubmedqa_answer.seconds_per_record_mean | 0.998100 | PASS |
| 1188 | Table 8, readmit_window, Jev requests | 34,987 | comparison.json j4.jev.readmit_window.requests | 34987 | PASS |
| 1189 | Table 8, readmit_window, Billed input tokens | 21,630,376 | comparison.json j4.jev.readmit_window.input_tokens | 21630376 | PASS |
| 1190 | Table 8, readmit_window, Dollars | 0.9085 | comparison.json j4.jev.readmit_window.dollars | 0.908476 | PASS |
| 1191 | Table 8, readmit_window, Jev latency, median, ms | 231.8 | comparison.json j4.jev.readmit_window.latency_ms_median | 231.800000 | PASS |
| 1192 | Table 8, readmit_window, Jev latency, 95th percentile, ms | 522.1 | comparison.json j4.jev.readmit_window.latency_ms_p95 | 522.070000 | PASS |
| 1193 | Table 8, readmit_window, v0.1, median, s per record | 0.6094 | timing_fiorillo.json questions.readmit_window.seconds_per_record_median | 0.609400 | PASS |
| 1194 | Table 8, readmit_window, v0.1, 95th percentile, s per record | 0.9099 | timing_fiorillo.json questions.readmit_window.seconds_per_record_p95 | 0.909900 | PASS |
| 1195 | Table 8, readmit_window, v0.1, mean, s per record | 0.6559 | timing_fiorillo.json questions.readmit_window.seconds_per_record_mean | 0.655900 | PASS |
| 1196 | Table 8, all, Jev requests | 35,937 | comparison.json j4.jev_total.requests | 35937 | PASS |
| 1197 | Table 8, all, Billed input tokens | 22,351,346 | comparison.json j4.jev_total.input_tokens | 22351346 | PASS |
| 1198 | Table 8, all, Dollars | 0.9388 | comparison.json j4.jev_total.dollars | 0.938757 | PASS |
| 1199 | line 205 ("Jev's requests cover the whole session (validati…"), number 1 | 100 | timing_fiorillo.json questions.pubmedqa_answer.n_records | 100 | PASS |
| 1200 | line 205 ("Jev's requests cover the whole session (validati…"), number 2 | 1 | timing_fiorillo.json questions.pubmedqa_answer.batch | 1 | PASS |
| 1201 | line 205 ("Jev's requests cover the whole session (validati…"), number 3 | 4 | timing_fiorillo.json questions.pubmedqa_answer.threads | 4 | PASS |
| 1202 | line 205 ("Jev's requests cover the whole session (validati…"), number 4 | 16.27 | timing_fiorillo.json questions.pubmedqa_answer.load_seconds_not_counted | 16.270000 | PASS |
| 1203 | line 205 ("Jev's requests cover the whole session (validati…"), number 5 | 15.52 | timing_fiorillo.json questions.readmit_window.load_seconds_not_counted | 15.520000 | PASS |
| 1204 | line 205 ("Jev's requests cover the whole session (validati…"), number 6 | 100 | timing_fiorillo.json questions.pubmedqa_answer.n_records | 100 | PASS |
| 1205 | line 205 ("Jev's requests cover the whole session (validati…"), number 7 | 0.0014 | timing_fiorillo.json questions.pubmedqa_answer.max_abs_difference_from_evaluation_probabilities | 0.001402 | PASS |
| 1206 | line 205 ("Jev's requests cover the whole session (validati…"), number 8 | 0.0003 | timing_fiorillo.json questions.readmit_window.max_abs_difference_from_evaluation_probabilities | 0.000336 | PASS |
| 1207 | line 209 ("Session 4's subgroup rule: sex, age band and rac…"), number 1 | 100 | comparison.json settings.subgroup_min_rows | 100 | PASS |
| 1208 | Table 9, sex Female, Encounters | 3,729 | comparison.json subgroups[0].n | 3729 | PASS |
| 1209 | Table 9, sex Female, Observed rate, estimate | 0.0880 | comparison.json subgroups[0].observed_30d.estimate | 0.087959 | PASS |
| 1210 | Table 9, sex Female, Observed rate, low | 0.0791 | comparison.json subgroups[0].observed_30d.low | 0.079110 | PASS |
| 1211 | Table 9, sex Female, Observed rate, high | 0.0971 | comparison.json subgroups[0].observed_30d.high | 0.097077 | PASS |
| 1212 | Table 9, sex Female, Expected rate, estimate | 0.2364 | comparison.json subgroups[0].expected_30d.estimate | 0.236410 | PASS |
| 1213 | Table 9, sex Female, Expected rate, low | 0.2355 | comparison.json subgroups[0].expected_30d.low | 0.235482 | PASS |
| 1214 | Table 9, sex Female, Expected rate, high | 0.2374 | comparison.json subgroups[0].expected_30d.high | 0.237420 | PASS |
| 1215 | Table 9, sex Female, Observed/expected, estimate | 0.3721 | comparison.json subgroups[0].observed_expected_30d.estimate | 0.372063 | PASS |
| 1216 | Table 9, sex Female, Observed/expected, low | 0.3346 | comparison.json subgroups[0].observed_expected_30d.low | 0.334632 | PASS |
| 1217 | Table 9, sex Female, Observed/expected, high | 0.4106 | comparison.json subgroups[0].observed_expected_30d.high | 0.410593 | PASS |
| 1218 | Table 9, sex Female, Calibration intercept, estimate | -1.1707 | comparison.json subgroups[0].calibration_intercept_30d.estimate | -1.170705 | PASS |
| 1219 | Table 9, sex Female, Calibration intercept, low | -1.2874 | comparison.json subgroups[0].calibration_intercept_30d.low | -1.287418 | PASS |
| 1220 | Table 9, sex Female, Calibration intercept, high | -1.0616 | comparison.json subgroups[0].calibration_intercept_30d.high | -1.061649 | PASS |
| 1221 | Table 9, sex Female, Calibration slope, estimate | 1.4133 | comparison.json subgroups[0].calibration_slope_30d.estimate | 1.413347 | PASS |
| 1222 | Table 9, sex Female, Calibration slope, low | 0.7459 | comparison.json subgroups[0].calibration_slope_30d.low | 0.745940 | PASS |
| 1223 | Table 9, sex Female, Calibration slope, high | 2.0230 | comparison.json subgroups[0].calibration_slope_30d.high | 2.023002 | PASS |
| 1224 | Table 9, sex Female, ECE, estimate | 0.0471 | comparison.json subgroups[0].ece.estimate | 0.047100 | PASS |
| 1225 | Table 9, sex Female, ECE, low | 0.0305 | comparison.json subgroups[0].ece.low | 0.030544 | PASS |
| 1226 | Table 9, sex Female, ECE, high | 0.0633 | comparison.json subgroups[0].ece.high | 0.063344 | PASS |
| 1227 | Table 9, sex Male, Encounters | 3,269 | comparison.json subgroups[1].n | 3269 | PASS |
| 1228 | Table 9, sex Male, Observed rate, estimate | 0.0857 | comparison.json subgroups[1].observed_30d.estimate | 0.085653 | PASS |
| 1229 | Table 9, sex Male, Observed rate, low | 0.0765 | comparison.json subgroups[1].observed_30d.low | 0.076476 | PASS |
| 1230 | Table 9, sex Male, Observed rate, high | 0.0954 | comparison.json subgroups[1].observed_30d.high | 0.095442 | PASS |
| 1231 | Table 9, sex Male, Expected rate, estimate | 0.2355 | comparison.json subgroups[1].expected_30d.estimate | 0.235472 | PASS |
| 1232 | Table 9, sex Male, Expected rate, low | 0.2345 | comparison.json subgroups[1].expected_30d.low | 0.234543 | PASS |
| 1233 | Table 9, sex Male, Expected rate, high | 0.2364 | comparison.json subgroups[1].expected_30d.high | 0.236445 | PASS |
| 1234 | Table 9, sex Male, Observed/expected, estimate | 0.3638 | comparison.json subgroups[1].observed_expected_30d.estimate | 0.363751 | PASS |
| 1235 | Table 9, sex Male, Observed/expected, low | 0.3249 | comparison.json subgroups[1].observed_expected_30d.low | 0.324906 | PASS |
| 1236 | Table 9, sex Male, Observed/expected, high | 0.4046 | comparison.json subgroups[1].observed_expected_30d.high | 0.404581 | PASS |
| 1237 | Table 9, sex Male, Calibration intercept, estimate | -1.1941 | comparison.json subgroups[1].calibration_intercept_30d.estimate | -1.194079 | PASS |
| 1238 | Table 9, sex Male, Calibration intercept, low | -1.3170 | comparison.json subgroups[1].calibration_intercept_30d.low | -1.317013 | PASS |
| 1239 | Table 9, sex Male, Calibration intercept, high | -1.0767 | comparison.json subgroups[1].calibration_intercept_30d.high | -1.076708 | PASS |
| 1240 | Table 9, sex Male, Calibration slope, estimate | 1.6943 | comparison.json subgroups[1].calibration_slope_30d.estimate | 1.694306 | PASS |
| 1241 | Table 9, sex Male, Calibration slope, low | 0.8677 | comparison.json subgroups[1].calibration_slope_30d.low | 0.867742 | PASS |
| 1242 | Table 9, sex Male, Calibration slope, high | 2.4274 | comparison.json subgroups[1].calibration_slope_30d.high | 2.427409 | PASS |
| 1243 | Table 9, sex Male, ECE, estimate | 0.0421 | comparison.json subgroups[1].ece.estimate | 0.042124 | PASS |
| 1244 | Table 9, sex Male, ECE, low | 0.0271 | comparison.json subgroups[1].ece.low | 0.027067 | PASS |
| 1245 | Table 9, sex Male, ECE, high | 0.0590 | comparison.json subgroups[1].ece.high | 0.059034 | PASS |
| 1246 | Table 9, age_band [20-30), Encounters | 110 | comparison.json subgroups[2].n | 110 | PASS |
| 1247 | Table 9, age_band [20-30), Observed rate, estimate | 0.0545 | comparison.json subgroups[2].observed_30d.estimate | 0.054545 | PASS |
| 1248 | Table 9, age_band [20-30), Observed rate, low | 0.0182 | comparison.json subgroups[2].observed_30d.low | 0.018182 | PASS |
| 1249 | Table 9, age_band [20-30), Observed rate, high | 0.1000 | comparison.json subgroups[2].observed_30d.high | 0.100000 | PASS |
| 1250 | Table 9, age_band [20-30), Expected rate, estimate | 0.2406 | comparison.json subgroups[2].expected_30d.estimate | 0.240615 | PASS |
| 1251 | Table 9, age_band [20-30), Expected rate, low | 0.2339 | comparison.json subgroups[2].expected_30d.low | 0.233919 | PASS |
| 1252 | Table 9, age_band [20-30), Expected rate, high | 0.2477 | comparison.json subgroups[2].expected_30d.high | 0.247746 | PASS |
| 1253 | Table 9, age_band [20-30), Observed/expected, estimate | 0.2267 | comparison.json subgroups[2].observed_expected_30d.estimate | 0.226692 | PASS |
| 1254 | Table 9, age_band [20-30), Observed/expected, low | 0.0755 | comparison.json subgroups[2].observed_expected_30d.low | 0.075481 | PASS |
| 1255 | Table 9, age_band [20-30), Observed/expected, high | 0.4085 | comparison.json subgroups[2].observed_expected_30d.high | 0.408489 | PASS |
| 1256 | Table 9, age_band [20-30), Calibration intercept, estimate | -1.7111 | comparison.json subgroups[2].calibration_intercept_30d.estimate | -1.711149 | PASS |
| 1257 | Table 9, age_band [20-30), Calibration intercept, low | -2.8463 | comparison.json subgroups[2].calibration_intercept_30d.low | -2.846336 | PASS |
| 1258 | Table 9, age_band [20-30), Calibration intercept, high | -1.0796 | comparison.json subgroups[2].calibration_intercept_30d.high | -1.079577 | PASS |
| 1259 | Table 9, age_band [20-30), Calibration slope, estimate | 6.2333 | comparison.json subgroups[2].calibration_slope_30d.estimate | 6.233254 | PASS |
| 1260 | Table 9, age_band [20-30), Calibration slope, low | 2.5531 | comparison.json subgroups[2].calibration_slope_30d.low | 2.553072 | PASS |
| 1261 | Table 9, age_band [20-30), Calibration slope, high | 15.7829 | comparison.json subgroups[2].calibration_slope_30d.high | 15.782923 | PASS |
| 1262 | Table 9, age_band [20-30), ECE, estimate | 0.1374 | comparison.json subgroups[2].ece.estimate | 0.137446 | PASS |
| 1263 | Table 9, age_band [20-30), ECE, low | 0.0634 | comparison.json subgroups[2].ece.low | 0.063395 | PASS |
| 1264 | Table 9, age_band [20-30), ECE, high | 0.2153 | comparison.json subgroups[2].ece.high | 0.215293 | PASS |
| 1265 | Table 9, age_band [30-40), Encounters | 255 | comparison.json subgroups[3].n | 255 | PASS |
| 1266 | Table 9, age_band [30-40), Observed rate, estimate | 0.0824 | comparison.json subgroups[3].observed_30d.estimate | 0.082353 | PASS |
| 1267 | Table 9, age_band [30-40), Observed rate, low | 0.0510 | comparison.json subgroups[3].observed_30d.low | 0.050980 | PASS |
| 1268 | Table 9, age_band [30-40), Observed rate, high | 0.1137 | comparison.json subgroups[3].observed_30d.high | 0.113725 | PASS |
| 1269 | Table 9, age_band [30-40), Expected rate, estimate | 0.2354 | comparison.json subgroups[3].expected_30d.estimate | 0.235388 | PASS |
| 1270 | Table 9, age_band [30-40), Expected rate, low | 0.2315 | comparison.json subgroups[3].expected_30d.low | 0.231506 | PASS |
| 1271 | Table 9, age_band [30-40), Expected rate, high | 0.2397 | comparison.json subgroups[3].expected_30d.high | 0.239717 | PASS |
| 1272 | Table 9, age_band [30-40), Observed/expected, estimate | 0.3499 | comparison.json subgroups[3].observed_expected_30d.estimate | 0.349860 | PASS |
| 1273 | Table 9, age_band [30-40), Observed/expected, low | 0.2172 | comparison.json subgroups[3].observed_expected_30d.low | 0.217186 | PASS |
| 1274 | Table 9, age_band [30-40), Observed/expected, high | 0.4873 | comparison.json subgroups[3].observed_expected_30d.high | 0.487289 | PASS |
| 1275 | Table 9, age_band [30-40), Calibration intercept, estimate | -1.2385 | comparison.json subgroups[3].calibration_intercept_30d.estimate | -1.238457 | PASS |
| 1276 | Table 9, age_band [30-40), Calibration intercept, low | -1.7491 | comparison.json subgroups[3].calibration_intercept_30d.low | -1.749070 | PASS |
| 1277 | Table 9, age_band [30-40), Calibration intercept, high | -0.8670 | comparison.json subgroups[3].calibration_intercept_30d.high | -0.866975 | PASS |
| 1278 | Table 9, age_band [30-40), Calibration slope, estimate | 1.1753 | comparison.json subgroups[3].calibration_slope_30d.estimate | 1.175274 | PASS |
| 1279 | Table 9, age_band [30-40), Calibration slope, low | -1.4161 | comparison.json subgroups[3].calibration_slope_30d.low | -1.416101 | PASS |
| 1280 | Table 9, age_band [30-40), Calibration slope, high | 3.1420 | comparison.json subgroups[3].calibration_slope_30d.high | 3.141963 | PASS |
| 1281 | Table 9, age_band [30-40), ECE, estimate | 0.1591 | comparison.json subgroups[3].ece.estimate | 0.159114 | PASS |
| 1282 | Table 9, age_band [30-40), ECE, low | 0.1070 | comparison.json subgroups[3].ece.low | 0.106981 | PASS |
| 1283 | Table 9, age_band [30-40), ECE, high | 0.2164 | comparison.json subgroups[3].ece.high | 0.216398 | PASS |
| 1284 | Table 9, age_band [40-50), Encounters | 726 | comparison.json subgroups[4].n | 726 | PASS |
| 1285 | Table 9, age_band [40-50), Observed rate, estimate | 0.0565 | comparison.json subgroups[4].observed_30d.estimate | 0.056474 | PASS |
| 1286 | Table 9, age_band [40-50), Observed rate, low | 0.0413 | comparison.json subgroups[4].observed_30d.low | 0.041288 | PASS |
| 1287 | Table 9, age_band [40-50), Observed rate, high | 0.0730 | comparison.json subgroups[4].observed_30d.high | 0.073003 | PASS |
| 1288 | Table 9, age_band [40-50), Expected rate, estimate | 0.2352 | comparison.json subgroups[4].expected_30d.estimate | 0.235154 | PASS |
| 1289 | Table 9, age_band [40-50), Expected rate, low | 0.2329 | comparison.json subgroups[4].expected_30d.low | 0.232946 | PASS |
| 1290 | Table 9, age_band [40-50), Expected rate, high | 0.2372 | comparison.json subgroups[4].expected_30d.high | 0.237243 | PASS |
| 1291 | Table 9, age_band [40-50), Observed/expected, estimate | 0.2402 | comparison.json subgroups[4].observed_expected_30d.estimate | 0.240157 | PASS |
| 1292 | Table 9, age_band [40-50), Observed/expected, low | 0.1738 | comparison.json subgroups[4].observed_expected_30d.low | 0.173774 | PASS |
| 1293 | Table 9, age_band [40-50), Observed/expected, high | 0.3106 | comparison.json subgroups[4].observed_expected_30d.high | 0.310599 | PASS |
| 1294 | Table 9, age_band [40-50), Calibration intercept, estimate | -1.6416 | comparison.json subgroups[4].calibration_intercept_30d.estimate | -1.641557 | PASS |
| 1295 | Table 9, age_band [40-50), Calibration intercept, low | -1.9856 | comparison.json subgroups[4].calibration_intercept_30d.low | -1.985629 | PASS |
| 1296 | Table 9, age_band [40-50), Calibration intercept, high | -1.3658 | comparison.json subgroups[4].calibration_intercept_30d.high | -1.365846 | PASS |
| 1297 | Table 9, age_band [40-50), Calibration slope, estimate | 1.8305 | comparison.json subgroups[4].calibration_slope_30d.estimate | 1.830490 | PASS |
| 1298 | Table 9, age_band [40-50), Calibration slope, low | 0.2352 | comparison.json subgroups[4].calibration_slope_30d.low | 0.235195 | PASS |
| 1299 | Table 9, age_band [40-50), Calibration slope, high | 3.2646 | comparison.json subgroups[4].calibration_slope_30d.high | 3.264611 | PASS |
| 1300 | Table 9, age_band [40-50), ECE, estimate | 0.0956 | comparison.json subgroups[4].ece.estimate | 0.095608 | PASS |
| 1301 | Table 9, age_band [40-50), ECE, low | 0.0635 | comparison.json subgroups[4].ece.low | 0.063469 | PASS |
| 1302 | Table 9, age_band [40-50), ECE, high | 0.1302 | comparison.json subgroups[4].ece.high | 0.130177 | PASS |
| 1303 | Table 9, age_band [50-60), Encounters | 1,152 | comparison.json subgroups[5].n | 1152 | PASS |
| 1304 | Table 9, age_band [50-60), Observed rate, estimate | 0.0677 | comparison.json subgroups[5].observed_30d.estimate | 0.067708 | PASS |
| 1305 | Table 9, age_band [50-60), Observed rate, low | 0.0538 | comparison.json subgroups[5].observed_30d.low | 0.053819 | PASS |
| 1306 | Table 9, age_band [50-60), Observed rate, high | 0.0825 | comparison.json subgroups[5].observed_30d.high | 0.082465 | PASS |
| 1307 | Table 9, age_band [50-60), Expected rate, estimate | 0.2355 | comparison.json subgroups[5].expected_30d.estimate | 0.235499 | PASS |
| 1308 | Table 9, age_band [50-60), Expected rate, low | 0.2339 | comparison.json subgroups[5].expected_30d.low | 0.233878 | PASS |
| 1309 | Table 9, age_band [50-60), Expected rate, high | 0.2371 | comparison.json subgroups[5].expected_30d.high | 0.237086 | PASS |
| 1310 | Table 9, age_band [50-60), Observed/expected, estimate | 0.2875 | comparison.json subgroups[5].observed_expected_30d.estimate | 0.287510 | PASS |
| 1311 | Table 9, age_band [50-60), Observed/expected, low | 0.2278 | comparison.json subgroups[5].observed_expected_30d.low | 0.227832 | PASS |
| 1312 | Table 9, age_band [50-60), Observed/expected, high | 0.3488 | comparison.json subgroups[5].observed_expected_30d.high | 0.348846 | PASS |
| 1313 | Table 9, age_band [50-60), Calibration intercept, estimate | -1.4493 | comparison.json subgroups[5].calibration_intercept_30d.estimate | -1.449316 | PASS |
| 1314 | Table 9, age_band [50-60), Calibration intercept, low | -1.6985 | comparison.json subgroups[5].calibration_intercept_30d.low | -1.698522 | PASS |
| 1315 | Table 9, age_band [50-60), Calibration intercept, high | -1.2397 | comparison.json subgroups[5].calibration_intercept_30d.high | -1.239682 | PASS |
| 1316 | Table 9, age_band [50-60), Calibration slope, estimate | 1.1504 | comparison.json subgroups[5].calibration_slope_30d.estimate | 1.150431 | PASS |
| 1317 | Table 9, age_band [50-60), Calibration slope, low | -0.3901 | comparison.json subgroups[5].calibration_slope_30d.low | -0.390130 | PASS |
| 1318 | Table 9, age_band [50-60), Calibration slope, high | 2.4962 | comparison.json subgroups[5].calibration_slope_30d.high | 2.496223 | PASS |
| 1319 | Table 9, age_band [50-60), ECE, estimate | 0.0738 | comparison.json subgroups[5].ece.estimate | 0.073760 | PASS |
| 1320 | Table 9, age_band [50-60), ECE, low | 0.0468 | comparison.json subgroups[5].ece.low | 0.046842 | PASS |
| 1321 | Table 9, age_band [50-60), ECE, high | 0.1003 | comparison.json subgroups[5].ece.high | 0.100350 | PASS |
| 1322 | Table 9, age_band [60-70), Encounters | 1,605 | comparison.json subgroups[6].n | 1605 | PASS |
| 1323 | Table 9, age_band [60-70), Observed rate, estimate | 0.0903 | comparison.json subgroups[6].observed_30d.estimate | 0.090343 | PASS |
| 1324 | Table 9, age_band [60-70), Observed rate, low | 0.0766 | comparison.json subgroups[6].observed_30d.low | 0.076636 | PASS |
| 1325 | Table 9, age_band [60-70), Observed rate, high | 0.1047 | comparison.json subgroups[6].observed_30d.high | 0.104673 | PASS |
| 1326 | Table 9, age_band [60-70), Expected rate, estimate | 0.2342 | comparison.json subgroups[6].expected_30d.estimate | 0.234172 | PASS |
| 1327 | Table 9, age_band [60-70), Expected rate, low | 0.2328 | comparison.json subgroups[6].expected_30d.low | 0.232821 | PASS |
| 1328 | Table 9, age_band [60-70), Expected rate, high | 0.2356 | comparison.json subgroups[6].expected_30d.high | 0.235597 | PASS |
| 1329 | Table 9, age_band [60-70), Observed/expected, estimate | 0.3858 | comparison.json subgroups[6].observed_expected_30d.estimate | 0.385796 | PASS |
| 1330 | Table 9, age_band [60-70), Observed/expected, low | 0.3278 | comparison.json subgroups[6].observed_expected_30d.low | 0.327783 | PASS |
| 1331 | Table 9, age_band [60-70), Observed/expected, high | 0.4461 | comparison.json subgroups[6].observed_expected_30d.high | 0.446092 | PASS |
| 1332 | Table 9, age_band [60-70), Calibration intercept, estimate | -1.1284 | comparison.json subgroups[6].calibration_intercept_30d.estimate | -1.128428 | PASS |
| 1333 | Table 9, age_band [60-70), Calibration intercept, low | -1.3077 | comparison.json subgroups[6].calibration_intercept_30d.low | -1.307717 | PASS |
| 1334 | Table 9, age_band [60-70), Calibration intercept, high | -0.9676 | comparison.json subgroups[6].calibration_intercept_30d.high | -0.967630 | PASS |
| 1335 | Table 9, age_band [60-70), Calibration slope, estimate | 2.0475 | comparison.json subgroups[6].calibration_slope_30d.estimate | 2.047493 | PASS |
| 1336 | Table 9, age_band [60-70), Calibration slope, low | 0.9314 | comparison.json subgroups[6].calibration_slope_30d.low | 0.931386 | PASS |
| 1337 | Table 9, age_band [60-70), Calibration slope, high | 3.0893 | comparison.json subgroups[6].calibration_slope_30d.high | 3.089346 | PASS |
| 1338 | Table 9, age_band [60-70), ECE, estimate | 0.0513 | comparison.json subgroups[6].ece.estimate | 0.051255 | PASS |
| 1339 | Table 9, age_band [60-70), ECE, low | 0.0309 | comparison.json subgroups[6].ece.low | 0.030924 | PASS |
| 1340 | Table 9, age_band [60-70), ECE, high | 0.0732 | comparison.json subgroups[6].ece.high | 0.073240 | PASS |
| 1341 | Table 9, age_band [70-80), Encounters | 1,802 | comparison.json subgroups[7].n | 1802 | PASS |
| 1342 | Table 9, age_band [70-80), Observed rate, estimate | 0.0932 | comparison.json subgroups[7].observed_30d.estimate | 0.093230 | PASS |
| 1343 | Table 9, age_band [70-80), Observed rate, low | 0.0805 | comparison.json subgroups[7].observed_30d.low | 0.080466 | PASS |
| 1344 | Table 9, age_band [70-80), Observed rate, high | 0.1060 | comparison.json subgroups[7].observed_30d.high | 0.105993 | PASS |
| 1345 | Table 9, age_band [70-80), Expected rate, estimate | 0.2376 | comparison.json subgroups[7].expected_30d.estimate | 0.237618 | PASS |
| 1346 | Table 9, age_band [70-80), Expected rate, low | 0.2364 | comparison.json subgroups[7].expected_30d.low | 0.236353 | PASS |
| 1347 | Table 9, age_band [70-80), Expected rate, high | 0.2389 | comparison.json subgroups[7].expected_30d.high | 0.238906 | PASS |
| 1348 | Table 9, age_band [70-80), Observed/expected, estimate | 0.3924 | comparison.json subgroups[7].observed_expected_30d.estimate | 0.392351 | PASS |
| 1349 | Table 9, age_band [70-80), Observed/expected, low | 0.3397 | comparison.json subgroups[7].observed_expected_30d.low | 0.339659 | PASS |
| 1350 | Table 9, age_band [70-80), Observed/expected, high | 0.4465 | comparison.json subgroups[7].observed_expected_30d.high | 0.446490 | PASS |
| 1351 | Table 9, age_band [70-80), Calibration intercept, estimate | -1.1130 | comparison.json subgroups[7].calibration_intercept_30d.estimate | -1.113018 | PASS |
| 1352 | Table 9, age_band [70-80), Calibration intercept, low | -1.2716 | comparison.json subgroups[7].calibration_intercept_30d.low | -1.271648 | PASS |
| 1353 | Table 9, age_band [70-80), Calibration intercept, high | -0.9691 | comparison.json subgroups[7].calibration_intercept_30d.high | -0.969115 | PASS |
| 1354 | Table 9, age_band [70-80), Calibration slope, estimate | 1.7698 | comparison.json subgroups[7].calibration_slope_30d.estimate | 1.769782 | PASS |
| 1355 | Table 9, age_band [70-80), Calibration slope, low | 0.5989 | comparison.json subgroups[7].calibration_slope_30d.low | 0.598901 | PASS |
| 1356 | Table 9, age_band [70-80), Calibration slope, high | 2.6970 | comparison.json subgroups[7].calibration_slope_30d.high | 2.697050 | PASS |
| 1357 | Table 9, age_band [70-80), ECE, estimate | 0.0115 | comparison.json subgroups[7].ece.estimate | 0.011473 | PASS |
| 1358 | Table 9, age_band [70-80), ECE, low | 0.0086 | comparison.json subgroups[7].ece.low | 0.008647 | PASS |
| 1359 | Table 9, age_band [70-80), ECE, high | 0.0365 | comparison.json subgroups[7].ece.high | 0.036459 | PASS |
| 1360 | Table 9, age_band [80-90), Encounters | 1,088 | comparison.json subgroups[8].n | 1088 | PASS |
| 1361 | Table 9, age_band [80-90), Observed rate, estimate | 0.1204 | comparison.json subgroups[8].observed_30d.estimate | 0.120404 | PASS |
| 1362 | Table 9, age_band [80-90), Observed rate, low | 0.1020 | comparison.json subgroups[8].observed_30d.low | 0.101999 | PASS |
| 1363 | Table 9, age_band [80-90), Observed rate, high | 0.1388 | comparison.json subgroups[8].observed_30d.high | 0.138810 | PASS |
| 1364 | Table 9, age_band [80-90), Expected rate, estimate | 0.2378 | comparison.json subgroups[8].expected_30d.estimate | 0.237789 | PASS |
| 1365 | Table 9, age_band [80-90), Expected rate, low | 0.2361 | comparison.json subgroups[8].expected_30d.low | 0.236136 | PASS |
| 1366 | Table 9, age_band [80-90), Expected rate, high | 0.2395 | comparison.json subgroups[8].expected_30d.high | 0.239474 | PASS |
| 1367 | Table 9, age_band [80-90), Observed/expected, estimate | 0.5063 | comparison.json subgroups[8].observed_expected_30d.estimate | 0.506349 | PASS |
| 1368 | Table 9, age_band [80-90), Observed/expected, low | 0.4284 | comparison.json subgroups[8].observed_expected_30d.low | 0.428385 | PASS |
| 1369 | Table 9, age_band [80-90), Observed/expected, high | 0.5853 | comparison.json subgroups[8].observed_expected_30d.high | 0.585268 | PASS |
| 1370 | Table 9, age_band [80-90), Calibration intercept, estimate | -0.8268 | comparison.json subgroups[8].calibration_intercept_30d.estimate | -0.826773 | PASS |
| 1371 | Table 9, age_band [80-90), Calibration intercept, low | -1.0153 | comparison.json subgroups[8].calibration_intercept_30d.low | -1.015310 | PASS |
| 1372 | Table 9, age_band [80-90), Calibration intercept, high | -0.6608 | comparison.json subgroups[8].calibration_intercept_30d.high | -0.660773 | PASS |
| 1373 | Table 9, age_band [80-90), Calibration slope, estimate | 0.2368 | comparison.json subgroups[8].calibration_slope_30d.estimate | 0.236834 | PASS |
| 1374 | Table 9, age_band [80-90), Calibration slope, low | -1.2730 | comparison.json subgroups[8].calibration_slope_30d.low | -1.272956 | PASS |
| 1375 | Table 9, age_band [80-90), Calibration slope, high | 1.5309 | comparison.json subgroups[8].calibration_slope_30d.high | 1.530877 | PASS |
| 1376 | Table 9, age_band [80-90), ECE, estimate | 0.0334 | comparison.json subgroups[8].ece.estimate | 0.033353 | PASS |
| 1377 | Table 9, age_band [80-90), ECE, low | 0.0150 | comparison.json subgroups[8].ece.low | 0.015023 | PASS |
| 1378 | Table 9, age_band [80-90), ECE, high | 0.0645 | comparison.json subgroups[8].ece.high | 0.064520 | PASS |
| 1379 | Table 9, age_band [90-100), Encounters | 184 | comparison.json subgroups[9].n | 184 | PASS |
| 1380 | Table 9, age_band [90-100), Observed rate, estimate | 0.0924 | comparison.json subgroups[9].observed_30d.estimate | 0.092391 | PASS |
| 1381 | Table 9, age_band [90-100), Observed rate, low | 0.0543 | comparison.json subgroups[9].observed_30d.low | 0.054348 | PASS |
| 1382 | Table 9, age_band [90-100), Observed rate, high | 0.1413 | comparison.json subgroups[9].observed_30d.high | 0.141304 | PASS |
| 1383 | Table 9, age_band [90-100), Expected rate, estimate | 0.2321 | comparison.json subgroups[9].expected_30d.estimate | 0.232069 | PASS |
| 1384 | Table 9, age_band [90-100), Expected rate, low | 0.2287 | comparison.json subgroups[9].expected_30d.low | 0.228741 | PASS |
| 1385 | Table 9, age_band [90-100), Expected rate, high | 0.2361 | comparison.json subgroups[9].expected_30d.high | 0.236107 | PASS |
| 1386 | Table 9, age_band [90-100), Observed/expected, estimate | 0.3981 | comparison.json subgroups[9].observed_expected_30d.estimate | 0.398120 | PASS |
| 1387 | Table 9, age_band [90-100), Observed/expected, low | 0.2338 | comparison.json subgroups[9].observed_expected_30d.low | 0.233772 | PASS |
| 1388 | Table 9, age_band [90-100), Observed/expected, high | 0.5936 | comparison.json subgroups[9].observed_expected_30d.high | 0.593641 | PASS |
| 1389 | Table 9, age_band [90-100), Calibration intercept, estimate | -1.0911 | comparison.json subgroups[9].calibration_intercept_30d.estimate | -1.091120 | PASS |
| 1390 | Table 9, age_band [90-100), Calibration intercept, low | -1.6654 | comparison.json subgroups[9].calibration_intercept_30d.low | -1.665410 | PASS |
| 1391 | Table 9, age_band [90-100), Calibration intercept, high | -0.6419 | comparison.json subgroups[9].calibration_intercept_30d.high | -0.641900 | PASS |
| 1392 | Table 9, age_band [90-100), Calibration slope, estimate | 0.7579 | comparison.json subgroups[9].calibration_slope_30d.estimate | 0.757871 | PASS |
| 1393 | Table 9, age_band [90-100), Calibration slope, low | -6.5820 | comparison.json subgroups[9].calibration_slope_30d.low | -6.581979 | PASS |
| 1394 | Table 9, age_band [90-100), Calibration slope, high | 4.2967 | comparison.json subgroups[9].calibration_slope_30d.high | 4.296676 | PASS |
| 1395 | Table 9, age_band [90-100), ECE, estimate | 0.0591 | comparison.json subgroups[9].ece.estimate | 0.059121 | PASS |
| 1396 | Table 9, age_band [90-100), ECE, low | 0.0225 | comparison.json subgroups[9].ece.low | 0.022513 | PASS |
| 1397 | Table 9, age_band [90-100), ECE, high | 0.1334 | comparison.json subgroups[9].ece.high | 0.133351 | PASS |
| 1398 | Table 9, race AfricanAmerican, Encounters | 1,214 | comparison.json subgroups[10].n | 1214 | PASS |
| 1399 | Table 9, race AfricanAmerican, Observed rate, estimate | 0.0832 | comparison.json subgroups[10].observed_30d.estimate | 0.083196 | PASS |
| 1400 | Table 9, race AfricanAmerican, Observed rate, low | 0.0684 | comparison.json subgroups[10].observed_30d.low | 0.068369 | PASS |
| 1401 | Table 9, race AfricanAmerican, Observed rate, high | 0.0997 | comparison.json subgroups[10].observed_30d.high | 0.099671 | PASS |
| 1402 | Table 9, race AfricanAmerican, Expected rate, estimate | 0.2364 | comparison.json subgroups[10].expected_30d.estimate | 0.236366 | PASS |
| 1403 | Table 9, race AfricanAmerican, Expected rate, low | 0.2347 | comparison.json subgroups[10].expected_30d.low | 0.234726 | PASS |
| 1404 | Table 9, race AfricanAmerican, Expected rate, high | 0.2381 | comparison.json subgroups[10].expected_30d.high | 0.238055 | PASS |
| 1405 | Table 9, race AfricanAmerican, Observed/expected, estimate | 0.3520 | comparison.json subgroups[10].observed_expected_30d.estimate | 0.351980 | PASS |
| 1406 | Table 9, race AfricanAmerican, Observed/expected, low | 0.2891 | comparison.json subgroups[10].observed_expected_30d.low | 0.289079 | PASS |
| 1407 | Table 9, race AfricanAmerican, Observed/expected, high | 0.4205 | comparison.json subgroups[10].observed_expected_30d.high | 0.420469 | PASS |
| 1408 | Table 9, race AfricanAmerican, Calibration intercept, estimate | -1.2312 | comparison.json subgroups[10].calibration_intercept_30d.estimate | -1.231221 | PASS |
| 1409 | Table 9, race AfricanAmerican, Calibration intercept, low | -1.4448 | comparison.json subgroups[10].calibration_intercept_30d.low | -1.444842 | PASS |
| 1410 | Table 9, race AfricanAmerican, Calibration intercept, high | -1.0347 | comparison.json subgroups[10].calibration_intercept_30d.high | -1.034666 | PASS |
| 1411 | Table 9, race AfricanAmerican, Calibration slope, estimate | 1.4953 | comparison.json subgroups[10].calibration_slope_30d.estimate | 1.495350 | PASS |
| 1412 | Table 9, race AfricanAmerican, Calibration slope, low | -0.0087 | comparison.json subgroups[10].calibration_slope_30d.low | -0.008717 | PASS |
| 1413 | Table 9, race AfricanAmerican, Calibration slope, high | 2.7652 | comparison.json subgroups[10].calibration_slope_30d.high | 2.765163 | PASS |
| 1414 | Table 9, race AfricanAmerican, ECE, estimate | 0.0450 | comparison.json subgroups[10].ece.estimate | 0.045027 | PASS |
| 1415 | Table 9, race AfricanAmerican, ECE, low | 0.0217 | comparison.json subgroups[10].ece.low | 0.021739 | PASS |
| 1416 | Table 9, race AfricanAmerican, ECE, high | 0.0719 | comparison.json subgroups[10].ece.high | 0.071911 | PASS |
| 1417 | Table 9, race Caucasian, Encounters | 5,293 | comparison.json subgroups[11].n | 5293 | PASS |
| 1418 | Table 9, race Caucasian, Observed rate, estimate | 0.0886 | comparison.json subgroups[11].observed_30d.estimate | 0.088608 | PASS |
| 1419 | Table 9, race Caucasian, Observed rate, low | 0.0805 | comparison.json subgroups[11].observed_30d.low | 0.080484 | PASS |
| 1420 | Table 9, race Caucasian, Observed rate, high | 0.0964 | comparison.json subgroups[11].observed_30d.high | 0.096354 | PASS |
| 1421 | Table 9, race Caucasian, Expected rate, estimate | 0.2358 | comparison.json subgroups[11].expected_30d.estimate | 0.235822 | PASS |
| 1422 | Table 9, race Caucasian, Expected rate, low | 0.2350 | comparison.json subgroups[11].expected_30d.low | 0.234970 | PASS |
| 1423 | Table 9, race Caucasian, Expected rate, high | 0.2366 | comparison.json subgroups[11].expected_30d.high | 0.236589 | PASS |
| 1424 | Table 9, race Caucasian, Observed/expected, estimate | 0.3757 | comparison.json subgroups[11].observed_expected_30d.estimate | 0.375739 | PASS |
| 1425 | Table 9, race Caucasian, Observed/expected, low | 0.3415 | comparison.json subgroups[11].observed_expected_30d.low | 0.341451 | PASS |
| 1426 | Table 9, race Caucasian, Observed/expected, high | 0.4079 | comparison.json subgroups[11].observed_expected_30d.high | 0.407934 | PASS |
| 1427 | Table 9, race Caucasian, Calibration intercept, estimate | -1.1591 | comparison.json subgroups[11].calibration_intercept_30d.estimate | -1.159115 | PASS |
| 1428 | Table 9, race Caucasian, Calibration intercept, low | -1.2637 | comparison.json subgroups[11].calibration_intercept_30d.low | -1.263735 | PASS |
| 1429 | Table 9, race Caucasian, Calibration intercept, high | -1.0684 | comparison.json subgroups[11].calibration_intercept_30d.high | -1.068358 | PASS |
| 1430 | Table 9, race Caucasian, Calibration slope, estimate | 1.6155 | comparison.json subgroups[11].calibration_slope_30d.estimate | 1.615521 | PASS |
| 1431 | Table 9, race Caucasian, Calibration slope, low | 1.0354 | comparison.json subgroups[11].calibration_slope_30d.low | 1.035367 | PASS |
| 1432 | Table 9, race Caucasian, Calibration slope, high | 2.1421 | comparison.json subgroups[11].calibration_slope_30d.high | 2.142119 | PASS |
| 1433 | Table 9, race Caucasian, ECE, estimate | 0.0387 | comparison.json subgroups[11].ece.estimate | 0.038651 | PASS |
| 1434 | Table 9, race Caucasian, ECE, low | 0.0264 | comparison.json subgroups[11].ece.low | 0.026423 | PASS |
| 1435 | Table 9, race Caucasian, ECE, high | 0.0522 | comparison.json subgroups[11].ece.high | 0.052185 | PASS |
| 1436 | Table 9, race Hispanic, Encounters | 137 | comparison.json subgroups[12].n | 137 | PASS |
| 1437 | Table 9, race Hispanic, Observed rate, estimate | 0.0803 | comparison.json subgroups[12].observed_30d.estimate | 0.080292 | PASS |
| 1438 | Table 9, race Hispanic, Observed rate, low | 0.0438 | comparison.json subgroups[12].observed_30d.low | 0.043796 | PASS |
| 1439 | Table 9, race Hispanic, Observed rate, high | 0.1314 | comparison.json subgroups[12].observed_30d.high | 0.131387 | PASS |
| 1440 | Table 9, race Hispanic, Expected rate, estimate | 0.2379 | comparison.json subgroups[12].expected_30d.estimate | 0.237949 | PASS |
| 1441 | Table 9, race Hispanic, Expected rate, low | 0.2333 | comparison.json subgroups[12].expected_30d.low | 0.233264 | PASS |
| 1442 | Table 9, race Hispanic, Expected rate, high | 0.2428 | comparison.json subgroups[12].expected_30d.high | 0.242825 | PASS |
| 1443 | Table 9, race Hispanic, Observed/expected, estimate | 0.3374 | comparison.json subgroups[12].observed_expected_30d.estimate | 0.337433 | PASS |
| 1444 | Table 9, race Hispanic, Observed/expected, low | 0.1818 | comparison.json subgroups[12].observed_expected_30d.low | 0.181843 | PASS |
| 1445 | Table 9, race Hispanic, Observed/expected, high | 0.5491 | comparison.json subgroups[12].observed_expected_30d.high | 0.549075 | PASS |
| 1446 | Table 9, race Hispanic, Calibration intercept, estimate | -1.2789 | comparison.json subgroups[12].calibration_intercept_30d.estimate | -1.278942 | PASS |
| 1447 | Table 9, race Hispanic, Calibration intercept, low | -1.9418 | comparison.json subgroups[12].calibration_intercept_30d.low | -1.941827 | PASS |
| 1448 | Table 9, race Hispanic, Calibration intercept, high | -0.7353 | comparison.json subgroups[12].calibration_intercept_30d.high | -0.735267 | PASS |
| 1449 | Table 9, race Hispanic, Calibration slope, estimate | 0.4739 | comparison.json subgroups[12].calibration_slope_30d.estimate | 0.473893 | PASS |
| 1450 | Table 9, race Hispanic, Calibration slope, low | -2.7764 | comparison.json subgroups[12].calibration_slope_30d.low | -2.776357 | PASS |
| 1451 | Table 9, race Hispanic, Calibration slope, high | 3.1826 | comparison.json subgroups[12].calibration_slope_30d.high | 3.182602 | PASS |
| 1452 | Table 9, race Hispanic, ECE, estimate | 0.0808 | comparison.json subgroups[12].ece.estimate | 0.080750 | PASS |
| 1453 | Table 9, race Hispanic, ECE, low | 0.0385 | comparison.json subgroups[12].ece.low | 0.038498 | PASS |
| 1454 | Table 9, race Hispanic, ECE, high | 0.1671 | comparison.json subgroups[12].ece.high | 0.167137 | PASS |
| 1455 | Table 9, race Other, Encounters | 110 | comparison.json subgroups[13].n | 110 | PASS |
| 1456 | Table 9, race Other, Observed rate, estimate | 0.0455 | comparison.json subgroups[13].observed_30d.estimate | 0.045455 | PASS |
| 1457 | Table 9, race Other, Observed rate, low | 0.0091 | comparison.json subgroups[13].observed_30d.low | 0.009091 | PASS |
| 1458 | Table 9, race Other, Observed rate, high | 0.0818 | comparison.json subgroups[13].observed_30d.high | 0.081818 | PASS |
| 1459 | Table 9, race Other, Expected rate, estimate | 0.2370 | comparison.json subgroups[13].expected_30d.estimate | 0.236986 | PASS |
| 1460 | Table 9, race Other, Expected rate, low | 0.2317 | comparison.json subgroups[13].expected_30d.low | 0.231683 | PASS |
| 1461 | Table 9, race Other, Expected rate, high | 0.2425 | comparison.json subgroups[13].expected_30d.high | 0.242511 | PASS |
| 1462 | Table 9, race Other, Observed/expected, estimate | 0.1918 | comparison.json subgroups[13].observed_expected_30d.estimate | 0.191803 | PASS |
| 1463 | Table 9, race Other, Observed/expected, low | 0.0384 | comparison.json subgroups[13].observed_expected_30d.low | 0.038449 | PASS |
| 1464 | Table 9, race Other, Observed/expected, high | 0.3493 | comparison.json subgroups[13].observed_expected_30d.high | 0.349297 | PASS |
| 1465 | Table 9, race Other, Calibration intercept, estimate | -1.8803 | comparison.json subgroups[13].calibration_intercept_30d.estimate | -1.880335 | PASS |
| 1466 | Table 9, race Other, Calibration intercept, low | -3.5112 | comparison.json subgroups[13].calibration_intercept_30d.low | -3.511213 | PASS |
| 1467 | Table 9, race Other, Calibration intercept, high | -1.2365 | comparison.json subgroups[13].calibration_intercept_30d.high | -1.236493 | PASS |
| 1468 | Table 9, race Other, Calibration slope, estimate | 0.3482 | comparison.json subgroups[13].calibration_slope_30d.estimate | 0.348248 | PASS |
| 1469 | Table 9, race Other, Calibration slope, low | -11.9796 | comparison.json subgroups[13].calibration_slope_30d.low | -11.979612 | PASS |
| 1470 | Table 9, race Other, Calibration slope, high | 4.8510 | comparison.json subgroups[13].calibration_slope_30d.high | 4.851008 | PASS |
| 1471 | Table 9, race Other, ECE, estimate | 0.1136 | comparison.json subgroups[13].ece.estimate | 0.113625 | PASS |
| 1472 | Table 9, race Other, ECE, low | 0.0570 | comparison.json subgroups[13].ece.low | 0.056957 | PASS |
| 1473 | Table 9, race Other, ECE, high | 0.2047 | comparison.json subgroups[13].ece.high | 0.204742 | PASS |
| 1474 | Table 9, race unknown, Encounters | 194 | comparison.json subgroups[14].n | 194 | PASS |
| 1475 | Table 9, race unknown, Observed rate, estimate | 0.0773 | comparison.json subgroups[14].observed_30d.estimate | 0.077320 | PASS |
| 1476 | Table 9, race unknown, Observed rate, low | 0.0412 | comparison.json subgroups[14].observed_30d.low | 0.041237 | PASS |
| 1477 | Table 9, race unknown, Observed rate, high | 0.1186 | comparison.json subgroups[14].observed_30d.high | 0.118557 | PASS |
| 1478 | Table 9, race unknown, Expected rate, estimate | 0.2361 | comparison.json subgroups[14].expected_30d.estimate | 0.236075 | PASS |
| 1479 | Table 9, race unknown, Expected rate, low | 0.2319 | comparison.json subgroups[14].expected_30d.low | 0.231870 | PASS |
| 1480 | Table 9, race unknown, Expected rate, high | 0.2401 | comparison.json subgroups[14].expected_30d.high | 0.240061 | PASS |
| 1481 | Table 9, race unknown, Observed/expected, estimate | 0.3275 | comparison.json subgroups[14].observed_expected_30d.estimate | 0.327522 | PASS |
| 1482 | Table 9, race unknown, Observed/expected, low | 0.1739 | comparison.json subgroups[14].observed_expected_30d.low | 0.173946 | PASS |
| 1483 | Table 9, race unknown, Observed/expected, high | 0.4965 | comparison.json subgroups[14].observed_expected_30d.high | 0.496546 | PASS |
| 1484 | Table 9, race unknown, Calibration intercept, estimate | -1.3095 | comparison.json subgroups[14].calibration_intercept_30d.estimate | -1.309453 | PASS |
| 1485 | Table 9, race unknown, Calibration intercept, low | -1.9831 | comparison.json subgroups[14].calibration_intercept_30d.low | -1.983117 | PASS |
| 1486 | Table 9, race unknown, Calibration intercept, high | -0.8497 | comparison.json subgroups[14].calibration_intercept_30d.high | -0.849672 | PASS |
| 1487 | Table 9, race unknown, Calibration slope, estimate | 1.8446 | comparison.json subgroups[14].calibration_slope_30d.estimate | 1.844609 | PASS |
| 1488 | Table 9, race unknown, Calibration slope, low | -1.6963 | comparison.json subgroups[14].calibration_slope_30d.low | -1.696273 | PASS |
| 1489 | Table 9, race unknown, Calibration slope, high | 4.8516 | comparison.json subgroups[14].calibration_slope_30d.high | 4.851553 | PASS |
| 1490 | Table 9, race unknown, ECE, estimate | 0.1751 | comparison.json subgroups[14].ece.estimate | 0.175113 | PASS |
| 1491 | Table 9, race unknown, ECE, low | 0.1310 | comparison.json subgroups[14].ece.low | 0.131009 | PASS |
| 1492 | Table 9, race unknown, ECE, high | 0.2427 | comparison.json subgroups[14].ece.high | 0.242742 | PASS |
| 1493 | Table 10, pubmedqa_answer, jev, Wording | base | reported_zeros.json questions.pubmedqa_answer.jev.wording | base | PASS |
| 1494 | Table 10, pubmedqa_answer, jev, Test items | 500 | reported_zeros.json questions.pubmedqa_answer.jev.n | 500 | PASS |
| 1495 | Table 10, pubmedqa_answer, jev, Right answer reported as 0 | 28 | reported_zeros.json questions.pubmedqa_answer.jev.reported_zero_on_the_label | 28 | PASS |
| 1496 | Table 10, pubmedqa_answer, jev, as reported | 1.9845 | reported_zeros.json questions.pubmedqa_answer.jev.raw_log_loss_as_reported | 1.984529 | PASS |
| 1497 | Table 10, pubmedqa_answer, jev, as read | 0.7757 | reported_zeros.json questions.pubmedqa_answer.jev.raw_log_loss_as_read | 0.775682 | PASS |
| 1498 | Table 10, readmit_window, jev, Wording | w1 | reported_zeros.json questions.readmit_window.jev.wording | w1 | PASS |
| 1499 | Table 10, readmit_window, jev, Test items | 6,998 | reported_zeros.json questions.readmit_window.jev.n | 6998 | PASS |
| 1500 | Table 10, readmit_window, jev, Right answer reported as 0 | 223 | reported_zeros.json questions.readmit_window.jev.reported_zero_on_the_label | 223 | PASS |
| 1501 | Table 10, readmit_window, jev, as reported | 2.4859 | reported_zeros.json questions.readmit_window.jev.raw_log_loss_as_reported | 2.485856 | PASS |
| 1502 | Table 10, readmit_window, jev, as read | 1.7966 | reported_zeros.json questions.readmit_window.jev.raw_log_loss_as_read | 1.796638 | PASS |
| 1503 | Table 10, readmit_window, jev_base, Wording | base | reported_zeros.json questions.readmit_window.jev_base.wording | base | PASS |
| 1504 | Table 10, readmit_window, jev_base, Test items | 6,998 | reported_zeros.json questions.readmit_window.jev_base.n | 6998 | PASS |
| 1505 | Table 10, readmit_window, jev_base, Right answer reported as 0 | 1 | reported_zeros.json questions.readmit_window.jev_base.reported_zero_on_the_label | 1 | PASS |
| 1506 | Table 10, readmit_window, jev_base, as reported | 1.5551 | reported_zeros.json questions.readmit_window.jev_base.raw_log_loss_as_reported | 1.555091 | PASS |
| 1507 | Table 10, readmit_window, jev_base, as read | 1.5520 | reported_zeros.json questions.readmit_window.jev_base.raw_log_loss_as_read | 1.552002 | PASS |
| 1508 | line 237 ("As reported, a 0 on the right answer is clipped…") (constant) | 0.0025 | reported_zeros.json rule (correction 3 (b)) | 0.002500 | PASS |
| 1509 | line 237 ("As reported, a 0 on the right answer is clipped…"), number 1 | 27.6 | derived: minus the natural log of metrics.py's clip, EPS = 1e-12 (src/eval/metrics.py) | 27.631021 | PASS |

## Every reading

| # | Where | As written | From the interval | Check |
|---|---|---|---|---|
| 1 | Table 4, pubmedqa_answer, Log loss, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 2 | Table 4, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 3 | Table 4, pubmedqa_answer, Brier score, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 4 | Table 4, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 5 | Table 4, pubmedqa_answer, ECE, J1 (arm_laya minus jev) | no difference detected | no difference detected | PASS |
| 6 | Table 4, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev) | no difference detected | no difference detected | PASS |
| 7 | Table 4, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 8 | Table 4, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 9 | Table 4, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 10 | Table 4, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 11 | Table 4, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 12 | Table 4, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 13 | Table 4, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 14 | Table 4, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 15 | Table 4, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev) | no difference detected | no difference detected | PASS |
| 16 | Table 4, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev) | no difference detected | no difference detected | PASS |
| 17 | Table 4, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 18 | Table 4, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 19 | Table 4, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev) | Jev better | Jev better | PASS |
| 20 | Table 4, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev) | Jev better | Jev better | PASS |
| 21 | Table 4, readmit_window, Log loss, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 22 | Table 4, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 23 | Table 4, readmit_window, Brier score, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 24 | Table 4, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 25 | Table 4, readmit_window, ECE, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 26 | Table 4, readmit_window, ECE, J2 (s5_final_fresh_head minus jev) | no difference detected | no difference detected | PASS |
| 27 | Table 4, readmit_window, Accuracy, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 28 | Table 4, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 29 | Table 4, readmit_window, Macro-F1, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 30 | Table 4, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 31 | Table 4, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 32 | Table 4, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 33 | Table 4, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 34 | Table 4, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 35 | Table 4, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev) | v0.1 better | v0.1 better | PASS |
| 36 | Table 4, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev) | candidate better | candidate better | PASS |
| 37 | Table 4, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev) | not ranked | not ranked | PASS |
| 38 | Table 4, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev) | not ranked | not ranked | PASS |
| 39 | Table 4, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev) | not ranked | not ranked | PASS |
| 40 | Table 4, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev) | not ranked | not ranked | PASS |
| 41 | Table 5, pubmedqa_answer, Log loss, J1 (arm_laya minus jev-raw) | no difference detected | no difference detected | PASS |
| 42 | Table 5, pubmedqa_answer, Log loss, J2 (s5_final_fresh_head minus jev-raw) | no difference detected | no difference detected | PASS |
| 43 | Table 5, pubmedqa_answer, Brier score, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 44 | Table 5, pubmedqa_answer, Brier score, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 45 | Table 5, pubmedqa_answer, ECE, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 46 | Table 5, pubmedqa_answer, ECE, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 47 | Table 5, pubmedqa_answer, Accuracy, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 48 | Table 5, pubmedqa_answer, Accuracy, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 49 | Table 5, pubmedqa_answer, Macro-F1, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 50 | Table 5, pubmedqa_answer, Macro-F1, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 51 | Table 5, pubmedqa_yes_no, Log loss, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 52 | Table 5, pubmedqa_yes_no, Log loss, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 53 | Table 5, pubmedqa_yes_no, Brier score, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 54 | Table 5, pubmedqa_yes_no, Brier score, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 55 | Table 5, pubmedqa_yes_no, ECE, J1 (arm_laya minus jev-raw) | no difference detected | no difference detected | PASS |
| 56 | Table 5, pubmedqa_yes_no, ECE, J2 (s5_final_fresh_head minus jev-raw) | no difference detected | no difference detected | PASS |
| 57 | Table 5, pubmedqa_yes_no, Accuracy, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 58 | Table 5, pubmedqa_yes_no, Accuracy, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 59 | Table 5, pubmedqa_yes_no, Macro-F1, J1 (arm_laya minus jev-raw) | Jev better | Jev better | PASS |
| 60 | Table 5, pubmedqa_yes_no, Macro-F1, J2 (s5_final_fresh_head minus jev-raw) | Jev better | Jev better | PASS |
| 61 | Table 5, readmit_window, Log loss, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 62 | Table 5, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 63 | Table 5, readmit_window, Brier score, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 64 | Table 5, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 65 | Table 5, readmit_window, ECE, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 66 | Table 5, readmit_window, ECE, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 67 | Table 5, readmit_window, Accuracy, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 68 | Table 5, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 69 | Table 5, readmit_window, Macro-F1, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 70 | Table 5, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 71 | Table 5, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 72 | Table 5, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 73 | Table 5, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 74 | Table 5, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 75 | Table 5, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev-raw) | v0.1 better | v0.1 better | PASS |
| 76 | Table 5, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev-raw) | candidate better | candidate better | PASS |
| 77 | Table 5, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev-raw) | not ranked | not ranked | PASS |
| 78 | Table 5, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev-raw) | not ranked | not ranked | PASS |
| 79 | Table 5, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev-raw) | not ranked | not ranked | PASS |
| 80 | Table 5, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev-raw) | not ranked | not ranked | PASS |
| 81 | Table 6, readmit_window, Log loss, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 82 | Table 6, readmit_window, Log loss, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 83 | Table 6, readmit_window, Brier score, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 84 | Table 6, readmit_window, Brier score, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 85 | Table 6, readmit_window, ECE, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 86 | Table 6, readmit_window, ECE, J2 (s5_final_fresh_head minus jev_base) | no difference detected | no difference detected | PASS |
| 87 | Table 6, readmit_window, Accuracy, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 88 | Table 6, readmit_window, Accuracy, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 89 | Table 6, readmit_window, Macro-F1, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 90 | Table 6, readmit_window, Macro-F1, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 91 | Table 6, readmit_window, Macro-F1, decision weights, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 92 | Table 6, readmit_window, Macro-F1, decision weights, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 93 | Table 6, readmit_window, Quadratic weighted kappa, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 94 | Table 6, readmit_window, Quadratic weighted kappa, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 95 | Table 6, readmit_window, AUROC, 30 days, J1 (arm_laya minus jev_base) | v0.1 better | v0.1 better | PASS |
| 96 | Table 6, readmit_window, AUROC, 30 days, J2 (s5_final_fresh_head minus jev_base) | candidate better | candidate better | PASS |
| 97 | Table 6, readmit_window, Calibration intercept, 30 days, J1 (arm_laya minus jev_base) | not ranked | not ranked | PASS |
| 98 | Table 6, readmit_window, Calibration intercept, 30 days, J2 (s5_final_fresh_head minus jev_base) | not ranked | not ranked | PASS |
| 99 | Table 6, readmit_window, Calibration slope, 30 days, J1 (arm_laya minus jev_base) | not ranked | not ranked | PASS |
| 100 | Table 6, readmit_window, Calibration slope, 30 days, J2 (s5_final_fresh_head minus jev_base) | not ranked | not ranked | PASS |
| 101 | Table 7, pubmedqa_answer, jev minus prior, Log loss | Jev better | Jev better | PASS |
| 102 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Log loss | Jev better | Jev better | PASS |
| 103 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Brier score | Jev better | Jev better | PASS |
| 104 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, ECE | no difference detected | no difference detected | PASS |
| 105 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Accuracy | Jev better | Jev better | PASS |
| 106 | Table 7, pubmedqa_answer, jev minus laya_zeroshot, Macro-F1 | Jev better | Jev better | PASS |
| 107 | Table 7, pubmedqa_yes_no, jev minus prior, Log loss | Jev better | Jev better | PASS |
| 108 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Log loss | Jev better | Jev better | PASS |
| 109 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Brier score | Jev better | Jev better | PASS |
| 110 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, ECE | no difference detected | no difference detected | PASS |
| 111 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Accuracy | Jev better | Jev better | PASS |
| 112 | Table 7, pubmedqa_yes_no, jev minus laya_zeroshot, Macro-F1 | Jev better | Jev better | PASS |
| 113 | Table 7, readmit_window, jev minus prior, Log loss | prior better | prior better | PASS |
| 114 | Table 7, readmit_window, jev minus laya_zeroshot, Log loss | Jev better | Jev better | PASS |
| 115 | Table 7, readmit_window, jev minus laya_zeroshot, Brier score | Jev better | Jev better | PASS |
| 116 | Table 7, readmit_window, jev minus laya_zeroshot, ECE | Jev better | Jev better | PASS |
| 117 | Table 7, readmit_window, jev minus laya_zeroshot, Accuracy | Jev better | Jev better | PASS |
| 118 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1 | Jev better | Jev better | PASS |
| 119 | Table 7, readmit_window, jev minus laya_zeroshot, Macro-F1, decision weights | Jev better | Jev better | PASS |
| 120 | Table 7, readmit_window, jev minus laya_zeroshot, Quadratic weighted kappa | no difference detected | no difference detected | PASS |
| 121 | Table 7, readmit_window, jev minus laya_zeroshot, AUROC, 30 days | Jev better | Jev better | PASS |
| 122 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration intercept, 30 days | not ranked | not ranked | PASS |
| 123 | Table 7, readmit_window, jev minus laya_zeroshot, Calibration slope, 30 days | not ranked | not ranked | PASS |
| 124 | Table 7, readmit_window, jev minus lightgbm, AUROC, 30 days | LightGBM better | LightGBM better | PASS |
| 125 | Table 7, readmit_window, jev minus lightgbm, Log loss | LightGBM better | LightGBM better | PASS |
| 126 | Table 7, readmit_window, jev minus lightgbm, ECE | LightGBM better | LightGBM better | PASS |
