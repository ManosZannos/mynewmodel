# Draft: Method, protocol and results

Status: first draft (2026-12-13). Every number comes from `docs/specification.md`; the section is given in an HTML
comment next to it. Tables marked *(generated)* must be replaced by the output of `paper_tables.py` before submission,
which also adds the ± std over seeds that the spec does not quote everywhere. Order of writing follows
`docs/paper_blueprint.md` §8 (results first, then method and protocol).

Open points are marked **[TODO]**.

---

## 4. Method

### 4.1 Problem and backbone

Given the last 10 min of a vessel's AIS track, resampled to a 1-min grid and observed causally (only reports available
at the end of the observation window), we predict its position at each minute of the next 10 min. The main metric is
the final displacement error at 10 min (FDE, m) on the headline windows; on EnvShip we use its own metrics (ADE and
FDE over 30 points at 20 s). <!-- §4.2, §12.6, §12.21 -->

The backbone **M0** is a temporal convolutional network that works in the course frame of the vessel at the end of the
observation and predicts a residual on top of constant velocity (CV). <!-- §12.9 --> The Phase 3 model **Φ3** adds a
polar context around the vessel: 16 sectors of 22.5°, each with the time to reach land at the current speed (capped at
20 min) and a habit value from a 250 m traffic map built from the training data of the region. <!-- §5.1, §12.9 -->

### 4.2 Trajectory memory and retrieval

The memory of a region is the set of its training windows, excluding the vessels used for early stopping. Each memory
entry stores the future of the window in its own course frame, its observed past in the same frame, and its speed.
<!-- §12.13, §12.15 -->

For a query at time t0 we retrieve up to k = 16 memory windows that satisfy all of:
- distance ≤ 250 m between the positions at t0;
- |Δcourse| ≤ 22.5°;
- speed ratio ≤ 1.5;
- the memory window ended at least G = 24 h before t0;
- the memory window belongs to another vessel.

Candidates are ranked by d/250 + |Δcourse|/22.5 + |ln speed ratio| / ln 1.5. All thresholds were fixed before any
result. <!-- §12.11, §12.12 --> A query with at least one neighbour is *covered*.

Each neighbour's future is moved into the query's course frame, with its along-track component scaled by the speed
ratio. <!-- §12.13 -->

### 4.3 Memory branch and past-agreement gate (`agree`)

For each neighbour j an MLP receives four inputs:
- the encoding of the query's observation;
- the retrieval features (d/250, Δcourse/22.5, ln ratio / ln 1.5);
- the transplanted future;
- a past-disagreement score m_j, the RMS distance between the neighbour's past (transformed like its future) and the
  query's past, on the minutes observed in both.

A softmax over valid neighbours gives the memory prediction, a weighted mean of their futures. <!-- §12.13, §12.15 -->

A gate g = σ(MLP[·]) mixes the memory prediction with the physics branch (the M0 architecture):
prediction = g · memory + (1 − g) · physics, with g = 0 when no neighbour exists. The gate sees:
- the observation encoding;
- the mean neighbour embedding;
- the neighbour count / 16;
- the spread of the neighbour endpoints;
- the attention-weighted mean and the minimum of m_j.

<!-- §12.13, §12.15 -->

During training, 25% of the covered windows receive the neighbours of another random covered window. The gate therefore
learns to close when the retrieved trajectories do not match the observed past. The 25% was fixed, not tuned.
<!-- §12.15 --> The loss is Huber on the predicted positions, with the Phase 3 training protocol (early stopping on 10%
of the training vessels). <!-- §12.13 -->

### 4.4 Coverage switch (final model)

The final model uses `agree` on covered windows and Φ3 on uncovered ones (same seed). Coverage is known at prediction
time, so the switch has no free parameter. On EnvShip, where we have no land or habit field, the final model is `agree`
alone. <!-- §12.18, §12.21 -->

### 4.5 Transfer to a new region

The model is trained once, on SoCal (March 2025), and never retrained. In a new region we replace the memory (and the
habit map of Φ3) with ones built from that region's training data. On EnvShip, each source is trained on its own
training split, following its protocol. <!-- §12.13, §12.16, §12.21 -->

Parameters, read from the checkpoints <!-- §12.21 -->:

| Model | Parameters |
|---|---|
| M0 | 168,468 |
| Φ3 | 189,204 |
| LSTM | 223,380 |
| `agree` | 238,230 |

**[TODO]** F1 (architecture figure).

---

## 5. Experimental protocol

- **Decisions on validation only.** Every model choice and threshold was decided on the validation sets of the
  development regions (SoCal, Houston, nynj, miss). Each criterion was committed to the repository before the run it
  judges. <!-- §12.11–§12.21 -->
- **One evaluation on test.** <!-- §12.21, §12.22 --> The test sets of the development regions had been used in
  earlier phases and are reported separately (R1). The clean tests are:
  - San Francisco (sf, March 2025);
  - three regions built after the model was frozen: hrd, fla, pnw (March 2025);
  - sf in December 2025;
  - the four EnvShip Track A sources.
- **Seeds.** Three on our regions and five on EnvShip, as in the EnvShip paper. <!-- §12.21 --> We compare two models
  by the paired per-seed difference ± its standard error (z). Because the seed variance is tiny, we also report a 95%
  bootstrap interval that resamples vessels. <!-- §12.14 -->
- **Baselines.** CV, dead reckoning (DR, EnvShip), LSTM, M0 and Φ3, with hyper-parameters fixed in advance and not tuned
  against our model. Unlearned retrieval (knn_mean: the mean of the transplanted neighbour futures) is reported as an
  additional baseline. <!-- §12.12, §12.22 -->
- **Leakage controls.**
  - Memory entries must have ended ≥ 24 h before t0, and the query's own vessel is never retrieved.
  - All splits are vessel-disjoint.
  - In sf, the vessels shared with the SoCal training set fall into the training (memory) split only: 0 test windows
    come from them.

  <!-- §12.12, §12.21 -->
- **Deviations from the plan, stated explicitly.**
  - Criterion 3 of §12.11 was changed after the result.
  - The judge script of step 3 was committed after the results; its criteria had been committed before.
  - The coverage switch was conceived after seeing validation results. Its validation judgement is indicative only;
    the test is the real one.

  <!-- §12.11, §12.13, §12.18 -->

---

## 6. Results

### 6.1 Transfer to unseen regions without retraining (C1)

Table 4 gives FDE on the test sets of the nine regions. All models were trained on SoCal; only the memory and the habit
map come from the evaluated region.

**Table 4.** Test, FDE at 10 min (m), mean of seeds 0–2. The last column is switch − Φ3, the paired per-seed
difference ± SE, with z and the 95% vessel-bootstrap CI. *(generated: `paper_tables.py` T4)*
<!-- §12.21, §12.22 -->

| Region | Windows | Coverage | CV | LSTM | M0 | Φ3 | `agree` | **Switch** | Switch − Φ3 |
|---|---|---|---|---|---|---|---|---|---|
| *Clean tests* | | | | | | | | | |
| sf (Mar) | 20,386 | 50.3% | 699.6 | 576.2 | 548.2 | 484.7 | 447.3 | **435.3** | −49.4 ± 1.2 (z −41.3, [−78.9, −18.0]) |
| hrd¹ | 45,836 | 43.4% | 588.9 | 509.7 | 484.3 | 445.5 | 405.2 | **397.2** | −48.3 ± 1.8 (z −27.3, [−60.5, −37.3]) |
| fla | 87,076 | 40.2% | 623.1 | 537.5 | 508.9 | 473.9 | 442.9 | **433.0** | −41.0 ± 1.1 (z −38.7, [−67.7, −24.1]) |
| pnw | 101,893 | 62.0% | 1076.8 | 831.4 | 804.2 | 697.5 | 628.4 | **590.9** | −106.6 ± 3.5 (z −30.8, [−170.7, −56.3]) |
| sf (Dec) | 28,156 | 43.0% | 923.7 | 688.8 | 679.7 | 595.4 | 506.7 | **497.8** | −97.6 ± 0.4 (z −255.3, [−190.0, −23.7]) |
| *Test sets used in earlier phases* | | | | | | | | | |
| SoCal (training region) | 42,603 | 45.6% | 803.4 | 581.4 | 599.7 | 503.6 | 521.3 | **496.4** | −7.2 ± 2.1 (z −3.4, [−10.7, −3.7]) |
| Houston | 188,248 | 82.8% | 555.9 | 456.5 | 433.8 | 360.0 | 266.5 | **264.1** | −95.8 ± 3.4 (z −28.1, [−112.7, −82.4]) |
| nynj | 79,519 | 68.2% | 1190.0 | 969.4 | 932.1 | 813.5 | 639.4 | **632.1** | −181.4 ± 5.4 (z −33.8, [−265.4, −105.1]) |
| miss | 192,957 | 78.7% | 833.3 | 651.1 | 623.1 | 530.4 | 402.5 | **399.0** | −131.3 ± 6.4 (z −20.5, [−146.3, −118.3]) |

¹ Windows of vessels not in the SoCal training set (`seen_mmsi` = 0). For the other regions this subset is all
windows. <!-- §12.21, §12.22 -->

**Findings:**
- **The switch beats Φ3, M0 and the LSTM in all nine regions, with every vessel-bootstrap CI below 0.** Against M0 and
  the LSTM, z ranges from −19 to −147. <!-- §12.22 -->
- **The preregistered rule for C1 passes.** It required the switch to beat Φ3 in ≥ 3 of the 4 new test sets
  (hrd, fla, pnw, sf Dec); it did so in 4/4. <!-- §12.22 -->
- **The gain comes only from covered windows.** On uncovered windows the switch equals Φ3 exactly, by construction.
  In sf, for example, covered windows score 526.3 m against 624.6 m for Φ3 (n = 10,253). <!-- §12.21 -->
- **Unlearned retrieval is weaker.** The switch beats knn_mean in all nine regions, by −60 to −159 m. knn_mean beats
  Φ3 only in Houston, miss, nynj and sf Dec. <!-- §12.22 -->
- **The model also generalises across seasons.** In sf in December, a memory built from March (nine months older,
  without the 24 h rule) still beats Φ3: −64.2 ± 1.8 (z −35.2, CI [−104.1, −26.2]), about two thirds of the gain of
  the same-month memory.
- **A fresh memory is better on average (+33.4 ± 1.6 m for the stale one), but not consistently across vessels:** the
  vessel CI of that difference, [−26.9, 120.1], includes 0. <!-- §12.22 -->
- **In the training region the gain is small** (SoCal −7.2 m, z −3.4). <!-- §12.21 -->

**[TODO]** F2 (map of regions with memory density), F5 (example trajectories).

### 6.2 Public benchmark: EnvShip Track A (C3)

We first checked that our use of the benchmark matches the published results:
- Our DR and CV reproduce every column of the EnvShip Table 3 on DMA, to the published decimal;
- the window and vessel counts match its Table 2;
- the strata use the labels of the authors' code.

<!-- §12.21 -->

**Table 2.** EnvShip Track A, test, ADE (m), mean of 5 seeds. *(generated: `paper_tables.py` T2, with ± std)*
<!-- §12.21 -->

| Source | Memory (`agree`) | Best published, paper² | Model card³ | Memory − M0 (z) | Memory / DR (best published / paper DR) | Memory FDE |
|---|---|---|---|---|---|---|
| DMA | **68.90** | 85.5 (LSTM + SDF) | 78.74 | −13.07 ± 0.16 (z −81.8) | 0.753 (0.933) | 166.4 |
| NOAA | **82.05** | 91.7 (TCN, multi-source) | 97.12 | −10.21 ± 0.73 (z −13.9) | 0.792 (0.861) | 202.9 |
| Piraeus | **133.58** | 142.1 (LSTM + SDF, multi-source) | 139.82 | −32.96 ± 0.91 (z −36.1) | 0.686 (—) | 326.6 |
| Norway | **100.63** | 108.4 (DR) | 106.61 | −0.81 ± 0.23 (z −3.4) | 0.929 (1.000) | 228.8 |

² Lowest ADE anywhere in the EnvShip paper (v2: Table 3, §5.1, Table 5). The paper reports FDE only for DMA (210.3).

³ Deterministic EnvShip-PhysFuse in the authors' Hugging Face model card. It is not peer-reviewed, and we found it
after our preregistration. <!-- §12.21 -->

The memory FDE column is from §12.29. <!-- §12.29 -->

**Findings:**
- **Both preregistered criteria pass in all four sources** <!-- §12.21 -->:
  - E1: below the best published ADE, and a lower ratio to DR;
  - E2: memory beats our M0 with z < −3.
- **The memory also beats the model card's numbers,** by −12.5% / −15.5% / −4.5% / −5.6%.
- **This claim is about deterministic single-trajectory ADE only.** The card's multimodal minADE@6 is a different
  metric (see §6.7).

**Table 3.** DMA test, strata of EnvShip Table 3 (ADE, m): ours / best in that column of Table 3.
<!-- §12.21 -->

| 3 min | 6 min | Easy | Medium | Hard | Open | Nearshore | Harbor (n = 15) |
|---|---|---|---|---|---|---|---|
| 13.94 / 15.9 | 33.15 / 40.5 | 27.0 / **26.5** (DR) | 86.78 / 94.4 | 231.31 / 275.8 | 67.0 / 82.2 | 105.34 / 144.9 | 136.44 / **134.6** (SDF) |

We lose slightly only on easy windows (to DR, by 0.5 m) and on the 15 harbour windows. The gain over M0 tracks memory
coverage: Piraeus has 80% coverage and the largest gain, Norway 7% and the smallest. With four points we do not claim
a relation between the two. <!-- §12.21, §12.29 -->

**[TODO]** F3 (gain vs coverage, descriptive).

### 6.3 How much data a new region needs: memory vs fine-tuning (C2)

All results in this section are on validation sets.
- **Evaluation set:** the windows of Houston, miss and nynj with t0 in the last 7 days of March 2025.
- **Data:** the training windows of the N = 1, 3, 7 or 14 days before that date. The same windows serve as memory for
  our model and as training data for the alternatives.
- **Alternatives:**
  - fine-tuning the SoCal M0, with the best of four learning rates per region and N (chosen on these same evaluation
    windows, which deliberately favours fine-tuning);
  - training M0 from scratch.

<!-- §12.14, §12.24 -->

**Table 6.** Validation, FDE (m), mean of 3 seeds. *(generated: `paper_tables.py` T6; best-lr column from
`phase5_ft_lr_judge`)* <!-- §12.15, §12.24, §12.14 -->

| Region | N (days) | Memory | Fine-tuning (best lr) | From scratch | Memory − fine-tuning (95% vessel CI) |
|---|---|---|---|---|---|
| Houston | 1 | 351.5 | 443.8 | 447.6 | −92.4 [−105.3, −79.0] |
| | 3 | 322.6 | 441.3 | 442.2 | −118.7 [−133.3, −103.6] |
| | 7 | 311.5 | 437.0 | 437.1 | **−125.5 [−141.2, −109.6]** |
| | 14 | 304.8 | 432.8 | 432.5 | −128.0 [−144.1, −111.6] |
| miss | 1 | 504.5 | 608.2 | 614.8 | −103.7 [−128.5, −76.1] |
| | 3 | 435.3 | 598.8 | 600.0 | −163.5 [−194.2, −132.2] |
| | 7 | 393.6 | 586.4 | 586.7 | **−192.8 [−220.3, −168.1]** |
| | 14 | 369.8 | 579.5 | 577.9 | −209.8 [−238.8, −184.6] |
| nynj | 1 | 749.1 | 844.6 | 856.1 | −95.5 [−142.6, −55.3] |
| | 3 | 677.6 | 836.9 | 838.7 | −159.4 **[TODO: CI from `judge_step4.json`]** |
| | 7 | 638.5 | 823.2 | 818.8 | **−184.7 [−245.6, −134.4]** |
| | 14 | 608.3 | 805.7 | 801.7 | −197.4 [−258.4, −145.8] |

**Findings:**
- **The preregistered criterion holds in 3/3 regions.** At N = 7, memory beats the best-tuned fine-tuning with a
  vessel CI below 0. <!-- §12.24 -->
- **Memory wins at every N, in every region.**
- **With one day of data, the memory already beats an M0 trained on all days of the region.** That M0 scores
  427.9 / 572.4 / 774.7. <!-- §12.14, §12.15 -->
- **Fine-tuning is insensitive to the learning rate.** At N = 7 the four rates span 2–7 m, against a 125–193 m gap to
  the memory. Under-tuning therefore does not explain the gap. <!-- §12.24 -->
- **The memory's gain grows with N in both coverage and gain per covered window.** On covered windows from N = 1 to
  N = 14, measured with the previous gate:
  - Houston: coverage 0.68 → 0.83, gain −177 → −201 m;
  - miss: 0.63 → 0.85, −229 → −336 m;
  - nynj: 0.45 → 0.73, −351 → −422 m.

  <!-- §12.14 -->

**[TODO]** F4 (data-quantity curves, three panels).

### 6.4 Why it works: memory content and the gate (C4)

**Table 5.** Validation ablations, FDE (m), mean of 3 seeds. *(generated: `paper_tables.py` T5)*
<!-- §12.13, §12.15, §12.17, §12.18 -->

| Model | SoCal | Houston | nynj | miss |
|---|---|---|---|---|
| M0 trained on SoCal | 579.5 | 469.0 | 821.6 | 628.8 |
| M0 trained on the region | 579.5 | 432.8 | 709.6 | 560.6 |
| Φ3 (land + habit) | 498.2 | 390.2 | 707.9 | 523.3 |
| knn_mean (G = 24 h) | 643.5 | 378.3 | 604.6 | 464.8 |
| Memory, retrieval-feature gate (v0.3) | 510.5 | 310.9 | 563.9 | 388.2 |
|   … with shuffled memory | 852.3 | 910.1 | 1169.8 | 1047.2 |
| `agree` (past-agreement gate + 25% corruption) | 515.5 | 313.4 | 567.7 | 391.0 |
|   … with shuffled memory | — | 492.0 | 836.5 | 651.1 |
|   … with the gate off (g = 0) | — | 472.0 | 830.9 | 634.4 |
| Joint memory + land/habit physics (not adopted, §6.6) | **484.7** | 318.5 | 571.9 | 403.0 |
| **Switch** (`agree` if covered, else Φ3) | 490.4 | **309.7** | **558.7** | **383.9** |

The Φ3 row uses the seeds of §12.17–12.18. §12.13 lists slightly different Φ3 values (498.6 / 390.3 / 710.1 / 523.1).
**[TODO]** Reconcile with `paper_tables.py`.

**Findings:**
- **The gain comes from the content of the memory, not from capacity.**
  - With shuffled neighbours the first model becomes worse than CV.
  - With the gate off, `agree` is close to M0 trained on SoCal.
  - The LSTM has 33% more parameters than M0 and is worse than it.

  <!-- §12.13, §12.21 -->
- **The past-agreement gate limits the damage of a wrong memory.**
  - The first gate saw only retrieval features and kept trusting shuffled neighbours (mean g on covered windows
    0.51–0.71).
  - The `agree` gate closes: g 0.07–0.15. Its FDE with a shuffled memory is within 0.7–4.2% of its gate-off FDE.
  - This robustness costs 0.7–1.0% FDE with a correct memory (preregistered limit: 1%).

  <!-- §12.13, §12.15 -->
- **Limits of the gate.**
  - It cannot detect a memory that matches the observed past but not the future, for example a route that changed
    after the retrieval point. <!-- §12.15 -->
  - With a shuffled memory, `agree` remains slightly worse than M0 (Houston 492.0 vs 469.0); it does not fully recover.
  - The idea of a learned selector over historical context is not new (Xu & Qin). Our difference is retrieved
    snapshots and an explicit check of past agreement. <!-- §13 -->

**[TODO]** F6 (distribution of g, normal vs shuffled memory, per tier).

### 6.5 Where the model loses

- **Easy windows (`tier_cv`).** Switch − CV:
  - in the five step-6 regions, −0.3 to −8.8 m;
  - in hrd +1.6, fla +2.0, sf Dec +2.0 m.

  The switch stays within ±2 m of CV on easy windows, whereas Φ3 degrades them (test: Houston 93.07 vs CV 59.28, miss
  98.07 vs 71.90). We therefore do not claim to be "better than CV" on easy windows. <!-- §12.21, §12.22 -->
- **Training region.** In SoCal the switch is only 7.2 m better than Φ3: the memory is sparse there (45.6% coverage)
  and Φ3 already has the habit map. <!-- §12.21 -->
- **Sparse memory.** Norway on EnvShip has 7% test coverage, and its gain over M0 is 0.8 m (z −3.4). <!-- §12.21, §12.29 -->
- **Uncovered hard windows.** These fall back to Φ3. 53–62% of them are turns of ≥ 45°. The information available at
  t0 (the vessel's past, time of day, vessel type) does not predict which way the vessel will go: no selector passed in
  ≥ 3 of 4 regions. <!-- §12.23, §12.25 -->
- **Covered windows with diverging neighbours.** The model stays far from an oracle that picks the best neighbour
  (Houston 291 vs 154 m on covered validation windows). <!-- §12.20 -->

### 6.6 Negative results

All of the following are validation-only. Each was judged against a criterion written before its run, and each failed
it:

| Idea | Preregistered gate | Result |
|---|---|---|
| Physics branch with land + habit, trained jointly with the memory <!-- §12.17 --> | Covered windows no worse than `agree` + 1% | ✗ in 3/3 transfer regions (+10 to +23 m). It is the only single model that beats Φ3 in all four regions; reported as an ablation. |
| Second retrieval tier (1 km, 30°) for uncovered windows <!-- §12.19 --> | Ceiling with an oracle | Passed the gate, but the realistic gain is about 2–8 m. Not pursued. |
| Robust combination of neighbours (geometric median, dominant mode) <!-- §12.20 --> | ≥ 5% better than the mean in ≥ 3/4 regions | ✗ 0/4. The median is better by 2.5–4.6%; the mode makes hard windows worse. |
| Information at t0 to choose a branch (past, time, type) <!-- §12.25 --> | Better than the largest branch in ≥ 3/4 regions | ✗ (past 0/4, time 0/4, type 2/4). |
| Moving neighbour futures along their path (Frenet) instead of in the vessel frame <!-- §12.26–§12.28 --> | Better than `agree` in ≥ 2/3 confirmation regions and easy covered windows ≤ +1% | ✗. Better than `agree` in all 7 validation regions (−4.2 to −20.8 m, all vessel CIs < 0), but in fla the easy covered windows were +0.66 m against a limit of +0.63 m. Not adopted. |

The last row is the strongest lead for future work. The easy-window condition was a point check without an interval;
we note this as a weakness of our own design. We did not change the criterion after the result.

### 6.7 Supplement: multiple hypotheses (not a claim)

The final model is deterministic. As a supplement that needs no training, we form up to six hypotheses per window, in
this order <!-- §12.29 -->:
1. the switch's own prediction;
2. the mean trajectories of the neighbour branches (endpoints within 300 m form one branch), largest branch first;
3. six motion anchors: k-means of the memory futures of moving vessels, normalised by speed and scaled to the query's
   speed.

A hypothesis is skipped if its endpoint lies within 300 m of one already chosen.

Retrieving several futures from a memory has already been published for AIS (MANTRA-AIS). We report this only as a
supplement, not as a contribution. <!-- §13 --> The anchors were corrected once on validation, before the test: in
v0.1, near-stationary windows turned GPS noise into outlier anchors. <!-- §12.29 -->

**Table 7.** Test, min-of-K error (m). minFDE for our regions, minADE for EnvShip. "Memory − anchors" compares against
the same procedure without the neighbour branches, at K = 6, with the 95% vessel CI. <!-- §12.29 -->

| Region | @1 | @3 | @6 | Anchors only @6 | Memory − anchors @6 |
|---|---|---|---|---|---|
| sf | 435.3 | 316.7 | 289.5 | 343.0 | −53.6 [−71.0, −30.4] |
| SoCal | 496.4 | 378.7 | 336.4 | 392.0 | −55.6 [−75.1, −38.0] |
| Houston | 264.1 | 187.9 | 157.3 | 208.1 | −50.7 [−56.6, −45.1] |
| nynj | 632.1 | 420.5 | 350.7 | 534.4 | −183.7 [−255.4, −118.2] |
| miss | 399.0 | 280.1 | 237.4 | 291.4 | −54.1 [−61.2, −48.6] |
| DMA (ADE) | 68.9 | 56.3 | 46.4 | 47.2 | −0.80 [−1.21, −0.43] |
| NOAA (ADE) | 82.1 | 66.4 | 56.9 | 57.5 | −0.55 [−0.91, −0.23] |
| Piraeus (ADE) | 133.6 | 108.9 | 98.1 | 106.6 | −8.56 [−11.25, −5.32] |
| Norway (ADE) | 100.6 | 86.9 | 78.8 | 80.2 | −1.32 [−2.92, −0.35] |

**Findings:**
- **Memory branches are better hypotheses than generic motion anchors in all nine regions.** The gain is concentrated
  on covered and hard windows (hard: −141 to −445 m in our regions).
- **On easy windows the memory adds nothing:** the CI includes 0, or the difference is slightly positive (Norway ADE
  +0.26).
- **We do not compare with the minADE@6 of the EnvShip model card** (48.5 / 61.1 / 89.2 / 71.7). The card does not
  define the metric or how its hypotheses are built, and the repository it points to was unavailable (2026-12-13).

### 6.8 Computational cost

Measured on an RTX 4090 and the CPU of the same server, in ms per window <!-- §12.24, §12.22 -->:

| Model | CPU, batch 1 | CPU, batch 1024 | GPU, batch 1 | GPU, batch 1024 |
|---|---|---|---|---|
| M0 | 0.804 | 0.0062 | 0.464 | 0.0006 |
| Φ3 | 0.633 | 0.0068 | 0.519 | 0.0009 |
| `agree` | 1.083 | 0.0136 | 1.287 | 0.0015 |

`agree` also needs:
- neighbour search: 0.012–0.116 ms per query on CPU (sf: 0.24 s for 20k queries against a memory of 165k windows;
  Houston: 21.8 s for 188k queries against 1.49M windows);
- context assembly: 0.026 ms.

The total for one vessel on CPU is about 1.2 ms, orders of magnitude below the AIS reporting interval.
**[TODO]** Memory size in RAM.

---

## Remaining before this section is final

- [ ] Replace the *(generated)* tables with `paper_tables.py` output, with ± std over seeds. Add T7 for the multimodal
      results.
- [ ] Reconcile the Φ3 validation values (§12.13 vs §12.17–12.18).
- [ ] Add the nynj N = 3 CI from `judge_step4.json`.
- [ ] Check the EnvShip-side details of §4.1 (minute grid → 20 s interpolation cost, `minute_grid_interp_cost` in the
      result JSONs).
- [ ] Figures F1–F6.
- [ ] Rerun the literature search for EnvShip results before submission (§12.21).
