<!--
Draft: Method, protocol and results. Status: first draft (2026-12-13), reformatted to the Ocean Engineering Guide for
Authors (docs/papers/oe_guide.txt) and the published OE papers in docs/papers.
Every number comes from docs/specification.md; the section is given in an HTML comment next to it. The tables were
checked against paper_tables.py v0.4 (reports/paper/tables.md, 2026-12-13); Tables 3 and 6 against v0.7 (2026-12-15).
Numbering follows the order of appearance in the text (guide). Assumed placement: Table 1 and Fig. 1 (map) in Section 3,
Fig. 2 (architecture) in Section 4, Fig. 3 (example trajectories) in Section 6.1.
Map to paper_tables.py / paper_figures.py ids:
  Table 2 = T4, Table 3 = T9, Table 4 = T2, Table 5 = T3, Table 6 = T8, Table 7 = T6 + T6b, Table 8 = T5, Table 9 = T7, Table A.1 = inference time (§12.24);
  Fig. 4 = F3_gain_vs_coverage.png, Fig. 5 = F4_data_quantity.png, Fig. 6 = F6_gate_shuffled.png (paper_figures v0.3).
Open points are marked TODO in comments.

Guide for Authors requirements outside this section (docs/papers/oe_guide.txt):
  abstract ≤ 200 words, no references; 1–7 keywords; highlights 3–5 bullets, ≤ 85 characters each, separate file;
  research paper preferably ≤ 40 double-spaced pages including tables and figures (move material to Appendix A,
  numbered Table A.1, Fig. A.1); Word single-column or LaTeX source; equations as editable text;
  figures as separate files Figure_1, Figure_2, … (PNG ≥ 1000 dpi, ≥ 7480 px full page / 3543 px single column);
  references author–year, alphabetical, with DOIs, journal names abbreviated per LTWA;
  sections before the references: Acknowledgements, CRediT author statement, Declaration of competing interests,
  Funding (or the standard no-funding sentence), "Declaration of generative AI and AI-assisted technologies in the
  manuscript preparation process"; if generative AI was used to create images, disclose it in each caption as well;
  research data, Option C: deposit the data in a repository and link it, or state why it cannot be shared.
Decisions (2026-12-13), following the published OE papers in docs/papers:
  data statement: "The AIS data analysed in this study are publicly available at
  https://hub.marinecadastre.gov/pages/vesseltraffic (Marine Cadastre, 2025). Other data will be made available on
  request." (raw-data source as in papers that use MarineCadastre data; "on request" as Ocean and Coastal Management
  276, 108160);
  no negative-results section (none of the OE papers has one; limitations go in the Conclusion);
  computational cost in Appendix A, Table A.1 (as RIST-Net, Ocean Eng. 367, 127938);
  length: published OE papers in docs/papers have 16–24 pages, 9–13 tables, 11–17 figures;
  generative-AI declaration: the user chose not to include one; the guide requires it when AI tools were used.
-->

# PAGE-Net: a past-agreement gated trajectory memory for vessel trajectory prediction in new regions without retraining

Emmanouil Loukas Zannos<sup>a,*</sup>, Ioannis Hatzilygeroudis<sup>a</sup>

<sup>a</sup> Department of Computer Engineering and Informatics, University of Patras, 26504 Rio, Patras, Greece

\* Corresponding author. E-mail address: manoszannos1@gmail.com (E.L. Zannos).

<!-- Title approved by the user (2026-12-14). Names in Latin script as on the identity card (Zannos Emmanouil-Loukas),
given names first and without a hyphen (user, 2026-12-14), as in the OE papers. Address from the official CEID website (University Campus, 26504 Rio). TODO: the supervisor confirms the affiliation
when the draft is ready. -->

## Abstract

Vessel trajectory predictors are mostly trained and tested in the same waters, so new regions need retraining. We
propose PAGE-Net, a past-agreement gated experience network that predicts the next 10 min of a vessel's track from its
last 10 min of Automatic Identification System (AIS) reports. PAGE-Net retrieves trajectories of vessels that passed
the same place at a similar course and speed, and a gate weighs them by how well their past agrees with the observed
one; windows without such trajectories use a model with land and traffic-habit context. It is trained once
and transferred to a new region by replacing only its memory. Trained on Southern California and tested in new US
regions, PAGE-Net reduced the final displacement error by 41–107 m (9–16%) relative to its memory-less
counterpart on five clean test sets; the gain remained when Houston was the training region. On the EnvShip benchmark,
the memory model outperformed the best published average displacement error on all four sources; trained on Danish
waters with a US memory, it was 18% more accurate than the best published Danish-trained model. One day of
new-region data used as memory outperformed fine-tuning on it, and with a wrong memory the gate closed.
<!-- 200 words (guide: ≤ 200); numbers from Tables 2, 3, 4, 6 and 7 -->

Keywords: Vessel trajectory prediction; Automatic identification system; Trajectory retrieval; Memory-augmented
network; Cross-region transfer; Maritime safety
<!-- 1–7 keywords (guide); style of the OE papers in docs/papers -->

## Highlights

<!-- Separate file at submission (guide): 3–5 bullets, ≤ 85 characters each, including spaces. -->

- A trajectory memory transfers a vessel predictor to new waters without retraining
- A gate trusts retrieved trajectories only when their past matches the vessel's past
- Final error at 10 min fell by 9–16% on five clean test sets in new US regions
- One day of AIS data as memory outperformed fine-tuning on the same data
- Lower error than the best published results on all four EnvShip benchmark sources

## 1. Introduction

Short-term prediction of vessel trajectories from Automatic Identification System (AIS) data supports collision-risk
assessment, vessel traffic services and route monitoring. Deep models now dominate the task: recurrent encoder–decoders
(Capobianco et al., 2021) and transformers (Nguyen and Fablet, 2024) encode the observed track, and recent models add interactions with neighbouring vessels (Huang et al., 2024;
Yin et al., 2026; Yu et al., 2026) or the geometry of the waterway (Xie et al., 2026). Most of these models are
trained and evaluated in the same waters, often with a chronological split in which the same vessels appear in
training and test, which overstates the accuracy expected for new vessels or waters (Raisi and Nazarzehi Had, 2026). What they learn about a waterway, such as where vessels turn or which channel they follow, is stored
in their weights, and some of it is built explicitly for one area: channel axes fitted to the routes of one port (Xie
et al., 2026), one model per route cluster (Li et al., 2026) or per berthing side (Shin and Yang, 2025). A new region
then requires new data and retraining. On the public EnvShip benchmark, models trained on Danish waters lose 15–20 m of
average displacement error when applied to US waters, and models with coastline context lose no less than a model
without it (Ma et al., 2026).

Historical AIS data contain this knowledge explicitly: vessels that passed the same place at a similar course and speed
show where a vessel is likely to go next. Two recent studies retrieve such trajectories from a memory for vessel
prediction (Koo et al., 2026; Zhang et al., 2026), and another feeds statistics of historical traffic to the predictor
through a learned selector (Xu and Qin, 2026). Three questions remain open. First, can a memory be exchanged, so that a
model trained in one region works in another when only its memory comes from the new region? Second, how should the
model decide when to trust the retrieved trajectories rather than its own extrapolation, given that a retrieved
trajectory can be close in position, course and speed and still belong to another manoeuvre? Third, how much data from
a new region does a memory need, and is it better used as memory or for fine-tuning?

This paper addresses these questions with PAGE-Net. A temporal convolutional network predicts a residual on top of
constant velocity. A memory branch retrieves up to 16 trajectories of other vessels from the memory of the region,
moves their futures into the frame of the query and weighs them by attention. A gate mixes the memory prediction with
the physics prediction according to how well the observed past of each neighbour agrees with that of the query, and it
is trained with deliberately wrong neighbours so that it learns to close. Windows without neighbours use the backbone
with land and traffic-habit context. The network is trained once, in Southern California, and evaluated in seven other
US regions and in a second season, as well as on the four sources of EnvShip Track A, with every split vessel-disjoint
and every model choice made on validation data. To check that the result does not depend on the training data, we also
train it on Houston and apply the models trained on the Danish source of EnvShip to the other three sources.

The main contributions are as follows:

(1) A trajectory memory with a past-agreement gate that transfers a vessel predictor to new regions without
retraining: on five clean test sets, PAGE-Net reduces the final displacement error at 10 min by 9–16% relative to the
same backbone with land and habit context, and on EnvShip the memory model has a lower error than the best published
result on all four sources. The gain remains when the network is trained on another region, and a model trained on
Danish waters, given only the memory of US waters, is 18% more accurate there than the best published model trained on
the same Danish data.

(2) Evidence that the gain comes from the content of the memory and that the gate protects against a wrong memory: with
shuffled neighbours the gate closes, and the error returns close to that of the model without memory.

(3) A comparison of memory and fine-tuning as functions of the amount of data from the new region: one day of data used
as memory outperforms a model trained on all days of the region, and the memory outperforms the best-tuned fine-tuning
at every amount of data tested.

(4) An evaluation protocol for cross-region prediction with vessel-disjoint splits, a 24 h separation between memory and
query, clean test regions built after the model was frozen, and results stratified by difficulty, which reports where
the model does not help: on easy windows and where the memory has no coverage.

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 describes the data and
Section 4 the method. Section 5 gives the experimental protocol and Section 6 the results. Section 7 concludes.
<!-- Sources: spec §13.7, §13.10–§13.12; EnvShip zero-shot DMA → NOAA: TCN 87.0 → 101.5, SDF 85.5 → 105.5, DR 91.6 → 106.5 (§13.1, §13.7). -->

## 2. Related work

### 2.1 Deep models for AIS trajectory prediction

Early deep models for AIS data were recurrent encoder–decoders trained on historical trajectories (Capobianco et al.,
2021); TrAISformer represents AIS data as discrete, high-dimensional tokens and is trained with a cross-entropy loss
(Nguyen and Fablet, 2024). Recent models differ mainly in what they add to the encoder of the observed track. DualSTMA models the behaviour of the
vessel and its interactions in two attention paths and controls the static attributes of neighbours with a gate
(Huang et al., 2024). MIGSSM combines graphs of neighbourhood, sustained proximity and collision risk with a latent
intention to generate multiple hypotheses (Yin et al., 2026), and RIST-Net biases the interaction attention towards
high-risk neighbours and decodes short-, medium- and long-term trends (Yu et al., 2026). Other studies encode the
waterway: a channel-aware residual bidirectional long short-term memory (BiLSTM) network predicts a correction to constant velocity using the axis of the channel,
fitted to the AIS routes of the area, and reduces the average displacement error (ADE) by 28–35% (Xie et al., 2026). Region-specific structure can
also be imposed through separate models per route cluster (Li et al., 2026) or per berthing side (Shin and Yang, 2025).
These models are evaluated in the waters they were trained on. The EnvShip benchmark makes the transfer question
explicit, with four public sources and a zero-shot setting, and shows that context features such as signed-distance
fields of the coast do not prevent the loss of accuracy in a new region (Ma et al., 2026). <!-- §13.7, §13.11 -->

### 2.2 Historical traffic as prior knowledge

Historical AIS data have been used as priors in several forms: route clusters (Li et al., 2026), channel geometry
(Xie et al., 2026), Gaussian mixture models of the lateral position and speed of vessels along an inland fairway used
as input features of a transformer (Donandt and Söffker, 2024), and statistics of historical traffic per spatial cell. The closest to our setting is the work of
Xu and Qin (2026), who aggregate historical displacements per H3 cell, course sector and speed class, and let a learned
selector decide how much of this context enters the forecast; the context of a new region can be built from its AIS
archive without retraining. The habit map of our context model (Section 4.1) follows the same idea in a different form, a polar distribution aligned
with the course of the vessel. The memory of PAGE-Net differs in that it keeps individual trajectories rather than cell
averages, so that it can represent several continuations at the same place. <!-- §13.10, §13.11 -->

### 2.3 Trajectory memory and retrieval

Memory-augmented networks store pairs of encoded past and future trajectories and retrieve the futures whose pasts
are most similar to the observation. MANTRA introduced this approach for road agents, decoding several retrieved
futures as multiple hypotheses, and showed that the memory can keep improving after training by storing new examples
(Marchetti et al., 2020). Koo et al.
(2026) adapted MANTRA to AIS data, adding speed and course to the encodings, and decode the retrieved futures
as multiple hypotheses. Zhang et al. (2026) first filter historical trajectories by a spatial buffer around the
observation, then retrieve the most similar ones in a learned representation and fuse their futures with the encoding of a long short-term memory (LSTM)
network through attention, with ADE reductions of 7.7–10.5% over the best baseline at horizons of 60–180 min in the Pearl River
Delta. Both studies train and test in the same waters with a chronological split, and neither has a mechanism trained
to ignore a wrong memory. PAGE-Net
differs in three respects: retrieval uses explicit thresholds on distance, course and speed and excludes the query's
own vessel; a gate trained with corrupted neighbours decides when the memory is trusted; and the memory is exchanged
between regions, with the network trained only once. <!-- §13.12 -->

### 2.4 Evaluation protocol

Results in vessel trajectory prediction depend strongly on the protocol. Raisi and Nazarzehi Had (2026) showed that
sharing vessels between training and test lowers the one-hour error of models that use absolute positions by 23–30%,
and that holding out a region raises their error to 5–8 times that of constant velocity; errors measured with shared
vessels therefore overstate the accuracy that can be expected for new vessels or waters. Small differences between
models can also lie within the variation across seeds. <!-- arXiv 2609.25827v2, abstract --> We therefore use
vessel-disjoint splits, report paired per-seed differences with their standard error and a confidence interval over
vessels, and fix every threshold on validation data before the test.

## 3. Data

### 3.1 AIS data and study areas

We use the AIS data of the US coast published as daily files by Marine Cadastre (2025), a joint initiative of the
Bureau of Ocean Energy Management (BOEM) and the National Oceanic and Atmospheric Administration (NOAA). <!-- §2 --> Each study area is a 5° × 5° box (Table 1, Fig. 1). The main month is March 2025. Southern
California is the training region. Houston, New York–New Jersey and Mississippi Delta served as development regions
for transfer, and San Francisco, Hampton Roads, South Florida and Pacific Northwest are clean test regions that were
built only after the model was frozen. To test robustness across seasons, San Francisco is also built for December
2025 with the same box. The boxes do not overlap. <!-- §12.10, §12.21, §12.22 --> New York–New Jersey and Mississippi
Delta were chosen before any result by a written rule on the share of moving AIS reports within 900 m of the shore,
to give one region with medium and one with high exposure to the coastline. <!-- §12.10 --> Each region is processed
in its box extended by a 10 km margin, so that vessels near the border keep their surroundings, but only vessels inside
the box are prediction targets. <!-- §3 -->

![](../../reports/paper/figures/F2_map.png)

Fig. 1. Study areas and density of the memory. (a) The eight 5° × 5° study areas; memory density in (b) Southern
California, (c) Houston, (d) New York–New Jersey, (e) Mississippi Delta, (f) San Francisco, (g) Hampton Roads, (h) South
Florida, and (i) Pacific Northwest, as memory windows per km² on cells of 0.01° (logarithmic scale), with each window
placed at the end of its observation. The memory of a region is its training split without the vessels used for early
stopping (Table 1). Land: OpenStreetMap land polygons (OpenStreetMap contributors, 2026), which do not exclude rivers
and canals; memory on inland waterways (e.g. the Mississippi and Columbia rivers) is therefore drawn over land.
<!-- paper_map v0.1, checked 2026-12-14: counts equal Table 1 memory windows in all eight regions, none outside the box -->

### 3.2 Preprocessing

AIS data contain noise, duplicates, gaps and erroneous fields that must be handled before learning (Emmens et al.,
2021). The raw reports are read by column name, and all days of a month are processed together for each vessel, so that no
trajectory is cut at midnight UTC. We keep reports with a valid nine-digit Maritime Mobile Service Identity (MMSI) whose Maritime Identification Digits
lie in 201–775 (ship stations). Sentinel values of heading, course over ground (COG) and speed over ground (SOG), and
SOG above 55 kn (28.3 m/s), are set to missing while the report is kept. Of duplicate reports with the same MMSI and
timestamp, the most complete one is kept. <!-- §3, A1–A5 --> An isolated report is removed as a spike when the implied
speeds to and from it both exceed a threshold, max(27 kn, 1.5 × SOG + 5 kn), capped at 60 kn (in SI, max(13.9 m/s,
1.5 × SOG + 2.6 m/s), capped at 30.9 m/s), while the jump between its two neighbours is plausible; a second criterion removes reports that
lie far from the position predicted by their neighbours. At most two consecutive reports are removed; otherwise the
track is cut. <!-- §3, A6 -->

Tracks are split into segments at gaps longer than 10 min and at remaining implausible jumps, and segments shorter
than 5 min are removed. Each segment is then resampled to a 1 min grid by kinematic Hermite interpolation that uses the
SOG and COG of the two enclosing reports (linear interpolation when they are not valid), with no grid point inside a
gap longer than 180 s. SOG is interpolated linearly when the two reports differ by at most 5 kn (2.6 m/s) and is
otherwise taken from the nearest report, and COG is treated as invalid below 0.5 kn (0.26 m/s). <!-- §3, A7–A12 -->
Kinematic interpolation was chosen because it reconstructs turns better than linear interpolation (Chen et al., 2025),
whereas cubic splines can produce physically unrealistic motion on corrupted tracks (Goh et al., 2026). <!-- §13.3,
§13.4; V3 -->
For each grid point we store the time to the next report used for it, so that every input can be restricted to the
reports available at the end of the observation window. <!-- §3, stageA-v3.4; §12.6 --> Land and coastline
features come from OpenStreetMap land polygons minus the water polygons of the Geofabrik regional extracts (OpenStreetMap contributors, 2026; Geofabrik, 2026); a window with any point deeper than 25 m inside
land is removed, since such points are errors (trailers, ramps or gaps in the map). <!-- §5, §4.2β; snapshots
2026-10-29, 2026-12-01 and 2026-12-10; data © OpenStreetMap contributors, ODbL 1.0 --> Table 1 gives the numbers of reports at each
stage; in every region the numbers close, that is, the input equals the output plus every documented removal.
Cleaning removes 0.4–2.2% of the reports in the area. The resampled grid has more points than there are reports,
because moving vessels report about every 70 s (median) and the grid step is 60 s. <!-- T1; §2 -->

### 3.3 Windows and splits

A sample is a window of 10 min of observation and 10 min of prediction on the 1 min grid, taken every 5 min. A window
is a target if the vessel is complete over the 20 min and is moving according to the observation only: mean SOG of at
least 0.5 kn (0.26 m/s) and a net displacement of at least 100 m. The headline windows, on which all results are
reported, are those with a mean observed SOG of at least 3 kn (1.54 m/s). <!-- §4.2 --> Difficulty is measured by the
final displacement error (FDE) of constant velocity (CV) that extrapolates the velocity of the last 3 min of observation; the windows are divided into easy, medium
and hard tiers at 80.4 m and 921.6 m, thresholds set on the Southern California training split so that the tiers hold
35%, 40% and 25% of its windows, as in EnvShip, and applied unchanged to every region. <!-- §4.2β -->

The vessels of each region are assigned to training, validation and test splits (80%, 10% and 10%) by a deterministic
hash of the MMSI, so that no vessel appears in two splits. <!-- §4.1 --> A few vessels of the new regions also appear
in the Southern California training set; their test windows are reported separately where they matter (Table 2).
<!-- §12.21, §12.22 --> The memory of a region (Section 4.2) is built from its training split only.

Table 1
Study areas and data at successive stages. Records in the area include the 10 km margin. Vessels and windows are all
target vessels and windows of each split; the headline test windows, and the vessels they come from, are given in
Table 2. <!-- T1, paper_tables.py v0.5, server run 2026-12-13 -->

| Region | Period | Latitude (°N) | Longitude (°W) | AIS records in area | After cleaning | Points after resampling | Vessels (train / val / test) | Windows (train / val / test) | Memory windows |
|---|---|---|---|---|---|---|---|---|---|
| Southern California | Mar. 2025 | 30–35 | 115–120 | 15,114,307 | 14,954,912 | 21,230,765 | 1,792 / 230 / 264 | 402,423 / 49,674 / 50,374 | 365,291 |
| Houston | Mar. 2025 | 26.5–31.5 | 92–97 | 33,990,834 | 33,855,854 | 45,320,051 | 2,562 / 322 / 328 | 1,666,874 / 234,249 / 240,038 | 1,485,125 |
| New York–New Jersey | Mar. 2025 | 38.5–43.5 | 71–76 | 18,037,582 | 17,948,392 | 24,486,167 | 1,648 / 187 / 178 | 916,656 / 97,654 / 92,270 | 827,905 |
| Mississippi Delta | Mar. 2025 | 27.5–32.5 | 87–92 | 40,165,557 | 39,769,501 | 51,871,849 | 2,714 / 322 / 351 | 1,775,409 / 247,971 / 262,631 | 1,604,154 |
| San Francisco | Mar. 2025 | 35.5–40.5 | 120–125 | 6,242,190 | 6,104,391 | 8,735,589 | 960 / 112 / 110 | 179,680 / 26,312 / 23,129 | 164,645 |
| Hampton Roads | Mar. 2025 | 33–38 | 75–80 | 11,146,185 | 11,084,280 | 15,446,084 | 1,641 / 197 / 185 | 566,534 / 68,055 / 54,016 | 505,601 |
| South Florida | Mar. 2025 | 24–29 | 78–83 | 30,262,814 | 29,856,520 | 40,450,324 | 5,323 / 643 / 656 | 821,190 / 91,615 / 98,286 | 729,408 |
| Pacific Northwest | Mar. 2025 | 45–50 | 122–127 | 34,333,910 | 33,973,598 | 47,151,732 | 3,012 / 357 / 375 | 880,611 / 107,968 / 126,254 | 788,637 |
| San Francisco | Dec. 2025 | 35.5–40.5 | 120–125 | 6,776,447 | 6,737,123 | 9,523,892 | 885 / 104 / 101 | 291,339 / 35,392 / 31,500 | 265,528 |

<!-- Segments (T1): SoCal 143,909; Houston 133,755; nynj 70,559; miss 254,998; sf 57,687; hrd 63,581; fla 415,963;
pnw 399,861; sf Dec 30,694. -->

### 3.4 EnvShip Track A

For comparison with published results we use Track A of the EnvShip benchmark (Ma et al., 2026), which provides
short-term windows of 30 past and 30 future points at 20 s intervals from four sources: DMA (Danish waters, September
2025), NOAA (US waters, March 2025), Piraeus (2019) and Norway (August–September 2025). <!-- §12.16, §12.21 --> We use
the benchmark's splits, which assign vessels by an MD5 hash of the MMSI, and its metrics. The training, validation and
test splits hold 120,000, 15,000 and 15,000 windows for DMA and 48,000, 6,000 and 6,000 for each of the other sources;
the training splits come from 3,307, 2,727, 1,447 and 554 vessels and the test splits from 341, 335, 162 and 65
vessels for DMA, NOAA, Piraeus and Norway. <!-- T1 --> For our models each window is
converted to the 1 min grid by taking every third point, and the predicted minutes are linearly interpolated back to
the 20 s points for evaluation. This conversion alone, applied to the ground truth, costs an ADE of 2.18, 1.02, 2.39
and 2.94 m on the test sets of DMA, NOAA, Piraeus and Norway, and no FDE, since the last point lies on the grid; it is
included in every result we report. <!-- §12.16; minute_grid_interp_cost in reports/envship/es_*_test_s0.json,
server 2026-12-14 --> Because the NOAA source covers the same month and coast as our regions,
no model trained on our regions is evaluated on EnvShip: every model is trained on the benchmark's own training split
and evaluated once on its test split. <!-- §12.16 -->

## 4. Method

### 4.1 Problem and backbone

Given the last 10 min of a vessel's AIS track, resampled to a 1 min grid and observed causally (only reports available
at the end of the observation window), we predict its position at each minute of the next 10 min. The main metric is
the final displacement error at 10 min (FDE, m) on the headline windows. On EnvShip we use the benchmark's own metrics,
the average displacement error (ADE) and FDE over 30 points at 20 s intervals. <!-- §4.2, §12.6, §12.21 -->

The backbone, M0, is a temporal convolutional network (TCN). It works in the course frame of the vessel at the end of the
observation and predicts a residual on top of constant velocity (CV). <!-- §12.9 --> The context model, Φ3, adds a
polar context around the vessel: 16 sectors of 22.5°, each with the time to reach land at the current speed (capped at
20 min) and a habit value from a 250 m traffic map built from the training data of the region. <!-- §5.1, §12.9 -->

### 4.2 Trajectory memory and retrieval

The memory of a region is the set of its training windows, excluding the vessels used for early stopping. Each memory
entry stores the future of the window in its own course frame, its observed past in the same frame, and its speed.
<!-- §12.13, §12.15 -->

For a query at time *t*<sub>0</sub> we retrieve up to *k* = 16 memory windows whose position at *t*<sub>0</sub> lies within 250 m of the query,
whose course differs by at most 22.5°, whose speed ratio to the query is at most 1.5, which ended at least *G* = 24 h
before *t*<sub>0</sub>, and which belong to another vessel. Candidates are ranked by *d*/250 + |Δcourse|/22.5 + |ln *r*|/ln 1.5, where
d is the distance in metres and *r* the speed ratio. All thresholds were fixed before any result was seen.
<!-- §12.11, §12.12 --> A query with at least one neighbour is called covered. The future of each neighbour is moved
into the course frame of the query, with its along-track component scaled by the speed ratio. <!-- §12.13 -->

### 4.3 Memory branch and past-agreement gate

For each neighbour *j*, a multilayer perceptron (MLP) receives the encoding of the query's observation, the retrieval
features (*d*/250, Δcourse/22.5, ln *r*/ln 1.5), the transplanted future, and a past-disagreement score *m*<sub>*j*</sub>. The score
*m*<sub>*j*</sub> is the root-mean-square distance between the neighbour's past, transformed like its future, and the query's past,
over the minutes observed in both. A softmax over the valid neighbours gives the memory prediction as a weighted mean
of their futures. <!-- §12.13, §12.15 -->

A gate *g* = σ(MLP[·]), where σ is the logistic sigmoid, mixes the memory prediction with a physics branch that has the
M0 architecture, as in Eq. (1):

*ŷ* = *g* *ŷ*<sub>mem</sub> + (1 − *g*) *ŷ*<sub>phys</sub>, (1)

where *ŷ*<sub>mem</sub> and *ŷ*<sub>phys</sub> are the predicted future positions of the memory and physics
branches, and *g* = 0 when no neighbour exists. The gate receives the observation encoding, the mean neighbour embedding, the
neighbour count divided by 16, the spread of the neighbour endpoints, and the attention-weighted mean and the minimum of
*m*<sub>*j*</sub>. <!-- §12.13, §12.15 --> During training, 25% of the covered windows receive the neighbours of another, randomly
chosen covered window, so that the gate learns to close when the retrieved trajectories do not match the observed
past. The 25% was fixed, not tuned. <!-- §12.15 --> The loss is the Huber loss on the predicted positions, with the
training protocol of M0 (Section 5.2). <!-- §12.13 --> We call this the memory model. <!-- code: phase5_agree (agree) -->

### 4.4 Coverage switch: PAGE-Net

The final model, PAGE-Net (Past-Agreement Gated Experience Network), uses the memory model on covered windows and Φ3
on uncovered ones, with the same seed (Fig. 2). Coverage is known at
prediction time, so the switch has no free parameter. On EnvShip, where no land or habit field is available,
PAGE-Net is the memory model alone. <!-- §12.18, §12.21 -->

### 4.5 Transfer to a new region

The model is trained once, on Southern California (March 2025), and is never retrained. In a new region, the memory and
the habit map of Φ3 are replaced by ones built from that region's training data. On EnvShip, each source is trained on
its own training split, following the benchmark protocol. <!-- §12.13, §12.16, §12.21 --> The numbers of trainable
parameters, read from the checkpoints, are 168,468 for M0, 189,204 for Φ3, 223,380 for the LSTM baseline and 238,230
for the memory model (also the trained part of PAGE-Net). <!-- §12.21 -->

![](../../reports/paper/figures/F1_architecture.png)

Fig. 2. Architecture of PAGE-Net: the memory model and the coverage switch. The temporal convolutional network (TCN)
encoder gives the encoding *h* of the observed track, shared by the physics head and the memory branch. Retrieval
returns up to *k* neighbours from the memory of the region; *R*<sub>*j*</sub> is the future of neighbour *j* moved into
the course frame of the query, *d* its distance, Δcourse its course difference, *r* its speed ratio and *m*<sub>*j*</sub>
its past disagreement (Section 4.3). The neighbour multilayer perceptron (MLP) gives embeddings *e*<sub>*j*</sub> and
softmax weights *a*<sub>*j*</sub>; the gate *g*, with σ the logistic sigmoid, mixes the memory and physics predictions
(Eq. (1)). *t*<sub>0</sub>, end of the observation; M0, backbone; Φ3, M0 with the polar land and habit field.
<!-- paper_figures v0.4 (F1); thresholds read from the code -->

## 5. Experimental protocol

### 5.1 Evaluation design

Every model choice and threshold was decided on the validation sets of the development regions (Southern California,
Houston, New York–New Jersey and Mississippi Delta), and each criterion was committed to the repository before the run
it judges. <!-- §12.11–§12.21 --> The test sets were evaluated once. <!-- §12.21, §12.22 --> The test sets of the
development regions had been used in earlier phases and are reported separately. The clean test sets are San Francisco
(March 2025); three regions built after the model was frozen, Hampton Roads, South Florida and Pacific Northwest (March
2025); San Francisco in December 2025; and the four sources of EnvShip Track A: the Danish Maritime Authority (DMA), the US National Oceanic and
Atmospheric Administration (NOAA), Piraeus and Norway.

We use three seeds on our regions and five on EnvShip, as in the EnvShip paper. <!-- §12.21 --> Two models are
compared by the paired per-seed difference ± its standard error, reported with *z*. Because the variance across seeds is
very small, we also report a 95% bootstrap confidence interval (CI) that resamples vessels. <!-- §12.14 --> The
baselines are CV, dead reckoning (DR, EnvShip only), a long short-term memory (LSTM) network, M0 and Φ3, with hyper-parameters fixed in advance and not
tuned against our model. Unlearned retrieval, the k-nearest-neighbour mean (kNN-mean) of the transplanted neighbour futures, is
reported as an additional baseline. <!-- §12.12, §12.22 -->

Memory entries must have ended at least 24 h before *t*<sub>0</sub>, the query's own vessel is never retrieved, and all splits are
vessel-disjoint. In San Francisco, the vessels shared with the Southern California training set fall into the training
(memory) split only, so no test window comes from them. <!-- §12.12, §12.21 -->

Three deviations from the plan are stated explicitly. The first preregistered check, whether retrieval alone helps, required unlearned
retrieval to outperform Φ3 also on easy windows of busy areas; it failed in two of four regions and was set aside
after its result, because deciding when to ignore the memory is the task of the gate. The judge script of one step was committed after the results, although its criteria had been committed before.
The coverage switch was conceived after validation results had been seen; its validation judgement is therefore only
indicative, and the test is the real one. <!-- §12.11, §12.13, §12.18 --> Two experiments were added after the test
evaluation, each with criteria committed before its run: training on Houston instead of Southern California, judged on
validation sets only (Section 6.1), and the DMA models applied to the other three EnvShip sources, which evaluates their
test sets a second time with other models (Section 6.2). <!-- §12.30 -->

### 5.2 Implementation details

All networks were implemented in PyTorch and trained on one NVIDIA RTX 4090 GPU with one protocol, fixed before the
first experiment and not tuned for our model: Adam with an initial learning rate of 1 × 10<sup>−3</sup>, halved when the
early-stopping error has not improved by more than 0.1 m for 3 epochs; batch size 1024; gradient-norm clipping at 1.0;
and at most 200 epochs, with early stopping after 8 epochs without such an improvement and a return to the best epoch.
The early-stopping error is the ADE on the windows of 10% of the training vessels, chosen by a hash of the MMSI; these
vessels are not used for training and are not in the memory. M0 stopped after 21–35 epochs. <!-- phase3.py
train(); arguments and epochs read from reports/phase3_rtx/m0_*_s[0-2].json (35, 21, 29 epochs) --> The TCN encoder has a 1 × 1 input
convolution and three causal residual convolutions with kernel 3, dilations 1, 2 and 4 and 128 channels, so that its
receptive field (15 steps) covers the 11 observed steps; its output at *t*<sub>0</sub> feeds a two-layer MLP head whose
last layer is initialised to zero, so that the untrained network equals CV. In Φ3 the polar context passes through a
128-unit layer and is concatenated with the encoding. The neighbour MLP and the gate of the memory model have two layers
of 128 units. M0, Φ3 and the memory model are trained with the Huber loss on the Euclidean position error, with a
threshold of 100 m. The LSTM baseline has two layers of 128 units with dropout 0.1 and is trained with the mean
Euclidean error under the same protocol. The same settings were used on EnvShip and for the models trained on Houston.
<!-- phase3.py (DILATIONS, HUBER_M), phase5_agree.py, baselines.make_lstm, envship_run.py, paper_houston (spec §12.30) -->

## 6. Results

### 6.1 Transfer to unseen regions without retraining

Table 2 reports the test FDE in the nine regions. All models were trained on Southern California; only the memory and
the habit map come from the evaluated region.

Table 2
Test FDE at 10 min of the models trained on Southern California, in m, reported as mean ± standard deviation over
three seeds (0–2). PAGE-Net − Φ3 is the paired per-seed difference ± its standard error, with *z* and the 95% vessel
bootstrap CI. The best result in each row is in bold. <!-- T4; §12.21, §12.22 -->

| Region | Windows (vessels) | Coverage (%) | CV | LSTM | M0 | Φ3 | kNN-mean | Memory model | PAGE-Net | PAGE-Net − Φ3 |
|---|---|---|---|---|---|---|---|---|---|---|
| *Clean test sets* | | | | | | | | | | |
| San Francisco (Mar.) | 20,386 (107) | 50.3 | 699.6 | 576.2 ± 1.8 | 548.2 ± 2.3 | 484.7 ± 3.8 | 553.2 | 447.3 ± 2.8 | **435.3 ± 3.3** | −49.4 ± 1.2 (*z* = −41.3, [−78.9, −18.0]) |
| Hampton Roads<sup>a</sup> | 45,836 (183) | 43.4 | 588.9 | 509.7 ± 3.0 | 484.3 ± 3.5 | 445.5 ± 2.8 | 491.8 | 405.2 ± 1.2 | **397.2 ± 0.6** | −48.3 ± 1.8 (*z* = −27.3, [−60.5, −37.3]) |
| South Florida | 87,076 (652) | 40.2 | 623.1 | 537.5 ± 3.2 | 508.9 ± 5.0 | 473.9 ± 2.8 | 518.4 | 442.9 ± 1.1 | **433.0 ± 2.0** | −41.0 ± 1.1 (*z* = −38.7, [−67.7, −24.1]) |
| Pacific Northwest | 101,893 (372) | 62.0 | 1076.8 | 831.4 ± 0.6 | 804.2 ± 8.1 | 697.5 ± 3.0 | 749.5 | 628.4 ± 8.7 | **590.9 ± 3.5** | −106.6 ± 3.5 (*z* = −30.8, [−170.7, −56.3]) |
| San Francisco (Dec.) | 28,156 (98) | 43.0 | 923.7 | 688.8 ± 2.1 | 679.7 ± 4.1 | 595.4 ± 1.5 | 564.1 | 506.7 ± 1.2 | **497.8 ± 1.8** | −97.6 ± 0.4 (*z* = −255.3, [−190.0, −23.7]) |
| San Francisco (Dec.), March memory<sup>b</sup> | 28,156 (98) | 49.4 | 923.7 | 688.8 ± 2.1 | 679.7 ± 4.1 | 595.4 ± 1.5 | 650.5 | 548.8 ± 3.3 | **531.2 ± 2.6** | −64.2 ± 1.8 (*z* = −35.2, [−104.1, −26.2]) |
| *Test sets used in earlier phases* | | | | | | | | | | |
| Southern California (training region) | 42,603 (262) | 45.6 | 803.4 | 581.4 ± 2.3 | 599.7 ± 3.1 | 503.6 ± 1.2 | 650.7 | 521.3 ± 3.8 | **496.4 ± 2.9** | −7.2 ± 2.1 (*z* = −3.4, [−10.7, −3.7]) |
| Houston | 188,248 (327) | 82.8 | 555.9 | 456.5 ± 0.9 | 433.8 ± 2.4 | 360.0 ± 5.3 | 324.1 | 266.5 ± 1.8 | **264.1 ± 1.4** | −95.8 ± 3.4 (*z* = −28.1, [−112.7, −82.4]) |
| New York–New Jersey | 79,519 (176) | 68.2 | 1190.0 | 969.4 ± 1.7 | 932.1 ± 11.2 | 813.5 ± 3.6 | 696.8 | 639.4 ± 9.3 | **632.1 ± 9.1** | −181.4 ± 5.4 (*z* = −33.8, [−265.4, −105.1]) |
| Mississippi Delta | 192,957 (346) | 78.7 | 833.3 | 651.1 ± 0.1 | 623.1 ± 2.8 | 530.3 ± 10.5 | 486.7 | 402.5 ± 2.8 | **399.0 ± 2.0** | −131.3 ± 6.4 (*z* = −20.5, [−146.3, −118.3]) |

<sup>a</sup> Windows of vessels not in the Southern California training set; in the other regions this subset contains all
windows. <!-- §12.21, §12.22 -->
<sup>b</sup> Memory of San Francisco in March 2025, nine months older and without the 24 h rule; Φ3 uses the December
habit map.

PAGE-Net outperforms Φ3, M0 and the LSTM in all nine regions, and every vessel bootstrap CI lies below zero; against
M0 and the LSTM, *z* ranges from −19 to −147. <!-- §12.22 --> The preregistered rule required PAGE-Net to outperform Φ3
in at least three of the four new test sets (Hampton Roads, South Florida, Pacific Northwest and San Francisco in
December); it did so in all four. <!-- §12.22 --> The gain comes only from covered windows, since on uncovered windows
PAGE-Net equals Φ3 by construction. In San Francisco, for example, the covered windows score 526.3 m against 624.6 m
for Φ3 (*n* = 10,253). <!-- §12.21 --> Unlearned retrieval is weaker: PAGE-Net outperforms kNN-mean in all nine regions,
by 60–159 m, and kNN-mean outperforms Φ3 only in Houston, Mississippi Delta, New York–New Jersey and San Francisco in
December. <!-- §12.22 -->

The model also generalises across seasons. In San Francisco in December, a memory built from March still outperforms
Φ3 by 64.2 ± 1.8 m (*z* = −35.2, CI [−104.1, −26.2]), about two thirds of the gain obtained with the memory of the same
month. A fresh memory is better on average (the stale one is worse by 33.4 ± 1.6 m), but not consistently across
vessels: the vessel CI of that difference, [−26.9, 120.1], includes zero. <!-- §12.22 --> In the training region the
gain is small (Southern California, −7.2 m, *z* = −3.4). <!-- §12.21 -->

To check that the result does not depend on the training region, we trained M0, Φ3 and the memory model again on
Houston, with the same hyper-parameters and three seeds, and evaluated them on the validation sets of the other seven
regions (Table 3). To separate the region from the amount of data, the Houston training set was reduced, by vessel, to
the size of the Southern California one (402,518 against 402,423 windows); it has fewer vessels (629 against 1,792),
because Houston vessels contribute more windows each. Windows of vessels in the Houston training subset were excluded
from the evaluation. The criterion, set before the run, required PAGE-Net to outperform Φ3, both trained on Houston,
with *z* < −3 and a vessel CI below zero in at least five of the seven regions. PAGE-Net did so in all seven, by
12.9–105.3 m. In South Florida the memory model alone was worse than Φ3 (+6.5 m), and PAGE-Net outperformed Φ3 because
it uses Φ3 on windows without neighbours. The absolute error depends on the training region: PAGE-Net trained on
Houston was better than PAGE-Net trained on Southern California in Mississippi Delta (−13.9 m, *z* = −38.9), the
region next to Houston, marginally better in Hampton Roads (−3.0 m, *z* = −3.2), equal in San Francisco (+0.2 m,
*z* = 0.2) and worse in New York–New Jersey, Pacific Northwest and South Florida (by 23–50 m, *z* = 4.5–12.8).
<!-- §12.30; T9, paper_tables v0.7, server run 2026-12-15 -->

Table 3
Validation FDE at 10 min of the models trained on Houston, in m, mean over three seeds (0–2), on windows of vessels
outside the Houston training subset. PAGE-Net − Φ3 is the paired per-seed difference ± its standard error, with *z* and
the 95% vessel bootstrap CI. The last column gives PAGE-Net trained on Southern California (Table 2) on the same
windows. <!-- T9; §12.30 -->

| Region | Windows | CV | M0 | Φ3 | Memory model | PAGE-Net | PAGE-Net − Φ3 | PAGE-Net, trained on Southern California |
|---|---|---|---|---|---|---|---|---|
| San Francisco (Mar.) | 21,596 | 655.1 | 524.9 | 455.6 | 445.2 | 432.1 | −23.5 ± 0.5 (*z* = −46.9, [−33.5, −9.9]) | 431.9 |
| Hampton Roads | 58,131 | 663.0 | 519.7 | 430.9 | 392.0 | 378.2 | −52.7 ± 0.8 (*z* = −63.5, [−80.0, −28.9]) | 381.1 |
| South Florida | 83,318 | 550.4 | 526.2 | 472.8 | 479.4 | 459.9 | −12.9 ± 0.6 (*z* = −20.5, [−18.7, −8.0]) | 409.9 |
| Pacific Northwest | 92,274 | 955.9 | 751.0 | 638.4 | 592.7 | 572.4 | −66.0 ± 4.9 (*z* = −13.6, [−101.7, −39.9]) | 542.5 |
| Southern California | 38,654 | 753.9 | 618.7 | 560.8 | 553.2 | 543.2 | −17.6 ± 0.1 (*z* = −287.2, [−28.2, −8.9]) | 490.4<sup>a</sup> |
| New York–New Jersey | 80,370 | 1060.0 | 830.7 | 687.1 | 591.5 | 581.8 | −105.3 ± 2.6 (*z* = −41.3, [−149.8, −65.5]) | 558.8 |
| Mississippi Delta | 175,512 | 841.6 | 627.6 | 441.7 | 382.1 | 370.1 | −71.6 ± 1.3 (*z* = −56.2, [−83.5, −61.6]) | 383.9 |

<sup>a</sup> Training region of that model.

Fig. 3 shows test windows chosen by a fixed rule rather than by hand. In the windows typical of each clean test region
(panels a–d) PAGE-Net is closer to the ground truth than Φ3; in panel (c) the gate is almost closed (*g* = 0.06), so
the gain there comes from the physics branch of the memory model rather than from the retrieved trajectories. Panel (e) shows a
window where PAGE-Net is worse than Φ3: the single neighbour receives little weight (*g* = 0.05) and the prediction
continues at the observed speed while the vessel slows down. <!-- F5_examples.csv, paper_examples v0.6 -->

![](../../reports/paper/figures/F5_examples.png)

Fig. 3. Example predictions on the clean test regions, seed 0. Windows were selected by rule: (a) San Francisco, (b)
Hampton Roads, (c) South Florida and (d) Pacific Northwest, covered hard windows at the median of the per-window
difference PAGE-Net − Φ3 in FDE; (e) Pacific Northwest, covered hard window at the 90th percentile of that difference
over the four regions; (f) Hampton Roads, uncovered window at the median FDE of Φ3, where PAGE-Net equals Φ3. FDE at
10 min (PAGE-Net / Φ3 / LSTM, m) and gate: (a) 518 / 650 / 957, *g* = 0.54; (b) 177 / 323 / 808, *g* = 0.99; (c) 63 /
202 / 49, *g* = 0.06; (d) 28 / 268 / 63, *g* = 0.80; (e) 1888 / 1441 / 1990, *g* = 0.05; (f) 123 / 123 / 145. Axes in
km from the last AIS report at *t*<sub>0</sub>; grey, land after removing rivers and docks (Section 3.2); grey lines,
retrieved neighbours, darker for larger attention weight. Each panel is scaled to the predicted and true futures, so
the earlier part of the observed track may extend beyond it. LSTM, long short-term memory network.
<!-- paper_examples v0.6, checked 2026-12-14: FDE reproduced within 0.8 m of the evaluation (seed 0 − seed 1 ≥ 14.7 m),
no ground-truth point deeper than 25 m on land; numbers from F5_examples.csv -->

### 6.2 Public benchmark: EnvShip Track A

We first verified that our use of the benchmark reproduces the published results. Our DR and CV reproduce every column
of Table 3 of the EnvShip paper on DMA to the published decimal, the window and vessel counts match its Table 2, and
the strata use the labels of the authors' code. <!-- §12.21; arXiv 2606.15240 v2 -->
Table 4 compares our models with the published results.

Table 4
EnvShip Track A, test ADE and FDE, in m, reported as mean ± standard deviation over five seeds. DR is given as our value
/ the value of the EnvShip paper. <!-- T2; §12.21 -->

| Source | DR (ours / paper) | Best published<sup>a</sup> | M0 (ours) | Memory model | Memory − M0 (*z*) | Memory / DR (best published / DR) | Memory FDE |
|---|---|---|---|---|---|---|---|
| DMA | 91.56 / 91.6 | 85.5 (LSTM + SDF) | 81.97 ± 0.29 | **68.90 ± 0.39** | −13.07 ± 0.16 (−81.8) | 0.752 (0.933) | 166.42 ± 1.01 |
| NOAA | 103.65 / 106.5 | 91.7 (TCN, trained without Piraeus) | 92.26 ± 1.24 | **82.05 ± 0.62** | −10.21 ± 0.73 (−13.9) | 0.792 (0.861) | 202.94 ± 1.15 |
| Piraeus | 194.66 / – | 142.1 (LSTM + SDF, trained without Norway) | 166.54 ± 1.93 | **133.58 ± 0.40** | −32.96 ± 0.91 (−36.1) | 0.686 (–) | 326.57 ± 1.58 |
| Norway | 108.36 / 108.4 | 108.4 (DR) | 101.44 ± 0.12 | **100.63 ± 0.51** | −0.81 ± 0.23 (−3.4) | 0.929 (1.000) | 228.83 ± 1.41 |

<sup>a</sup> Lowest ADE anywhere in the EnvShip paper (v2: Table 3, Section 5.1, Table 5). For NOAA and Piraeus it comes
from the source-removal rows of its Table 5, trained on the other three sources. On Track A the paper reports FDE only
for DMA (210.3 m). <!-- Table 3 and Table 5 of EnvShip v2 checked against the user's copy, 2026-12-14 -->
<!-- Removed (user, 2026-12-14: compare only with the EnvShip paper): EnvShip-PhysFuse, deterministic test ADE
in the Hugging Face model card mark000071/transformer-ship-traj-pred (not peer-reviewed, found after preregistration):
DMA 78.74, NOAA 97.12, Piraeus 139.82, Norway 106.61; ours lower by 12.5%, 15.5%, 4.5%, 5.6%. Card minADE@6:
48.5, 61.1, 89.2, 71.7 (metric undefined; linked repository 404 on 13 December 2026). Keep for the response to
reviewers. Spec §12.21.
Literature check 2026-12-15: no newer peer-reviewed Track A result found. github.com/SpyrosD3v25/trajectory_forecasting
reports test ADE 50.37 m (GRU) on the "compact" DMA/NOAA lite_v1 subsets of EnvShip-Bench (test 3,262 windows), not on
Track A and not published; not comparable. -->
Model names in the third column are those of the EnvShip paper: SDF, signed-distance field; TCN, temporal
convolutional network.

Both preregistered criteria are met in all four sources: the memory model has a lower ADE than the best published result
and a lower ratio to DR, and it outperforms our M0 with *z* < −3. <!-- §12.21 --> On DMA, our M0 alone already
outperforms every model in Table 3 of the EnvShip paper (81.97 m against 85.5 m), and the memory reduces the ADE by a
further 13 m. Table 5 breaks the DMA result down by the strata of the EnvShip paper.

Table 5
ADE on the DMA test set by the strata of Table 3 of the EnvShip paper, in m: ours / best value in that column of the
EnvShip table. <!-- T3; §12.21 -->

| 3 min | 6 min | Easy | Medium | Hard | Open | Nearshore | Harbour (*n* = 15) |
|---|---|---|---|---|---|---|---|
| 13.94 / 15.9 | 33.15 / 40.5 | 27.0 / **26.5** (DR) | 86.78 / 94.4 | 231.31 / 275.8 | 67.0 / 82.2 | 105.34 / 144.9 | 136.44 / **134.6** (SDF) |

Table 5 shows that the memory model is slightly worse only on easy windows, where DR is better by 0.5 m, and on the 15
harbour windows. The gain over M0 follows memory coverage (Fig. 4): Piraeus has 80% coverage and the largest relative
gain (−19.8%), and Norway has 7% coverage and the smallest (−0.8%). The same pattern appears in our regions, from
Houston (83% coverage, −26.6%) to South Florida (40%, −8.6%), with Southern California, the training region, as the
exception (46%, −1.4%). With four EnvShip sources and two different metrics we do not claim a relation between coverage
and gain. <!-- §12.21, §12.29; reports/paper_figures.log -->

![](../../reports/paper/figures/F3_gain_vs_coverage.png)

Fig. 4. Relative gain of the memory against memory coverage. Coverage is the share of test windows with at least one
retrieved neighbour. (a) EnvShip Track A, four sources: memory model − M0, as a percentage of the M0 ADE, mean of five
seeds. (b) Our regions: PAGE-Net − Φ3, as a percentage of the Φ3 FDE at 10 min, mean of three seeds; filled markers denote
clean test sets and open markers test sets used in earlier phases. The two panels use different metrics and baselines.
M0, backbone without memory; Φ3, M0 with the land and habit context; ADE, average displacement error; FDE, final
displacement error at 10 min.

The EnvShip paper also applies models trained on DMA to NOAA without retraining; the best of them reaches 101.5 m ADE
(TCN, 87.0 m on DMA) (Ma et al., 2026). We applied our M0 and memory model trained on DMA, unchanged, to the other
three sources, with the memory built from the training split of each target source (Table 6). The comparison with the
published result is not strictly zero-shot: those models use no NOAA data, whereas ours uses the NOAA training
trajectories as memory, although its weights are not changed. The criteria were set before the runs: the memory model
had to outperform M0 with *z* < −3 on the validation set of each target source, and its NOAA test ADE had to be below
101.5 m. Both were met (validation: −13.2, −32.5 and −3.0 m; *z* ≤ −8.6). <!-- §12.30 -->

Table 6
EnvShip Track A, test ADE of the models trained on DMA and applied to the other sources with the memory of the target
source, in m, reported as mean ± standard deviation over five seeds. Memory − M0 is the paired per-seed difference ± its
standard error, with *z*. The last two columns repeat the memory model trained on the target source (Table 4) and the
best published result. <!-- T8; §12.30 -->

| Target source | Coverage (%) | DR | M0 (DMA) | Memory model (DMA) | Memory − M0 (*z*) | Memory model trained on target | Best published |
|---|---|---|---|---|---|---|---|
| NOAA | 15.5 | 103.65 | 94.97 ± 0.34 | **83.21 ± 0.64** | −11.75 ± 0.33 (−36.2) | 82.05 ± 0.62 | 101.5 (TCN trained on DMA); 91.7<sup>a</sup> |
| Piraeus | 80.3 | 194.66 | 183.63 ± 0.89 | 157.14 ± 1.80 | −26.49 ± 0.62 (−42.4) | 133.58 ± 0.40 | 142.1<sup>a</sup> |
| Norway | 7.4 | 108.36 | 107.58 ± 1.69 | 105.55 ± 0.67 | −2.03 ± 0.55 (−3.7) | 100.63 ± 0.51 | 108.4 (DR) |

<sup>a</sup> Trained on three sources including the target (Table 4, footnote a).

On NOAA, the DMA model with the NOAA memory reached 83.21 m, 18% below the best published model trained on DMA and
1.2 m from our memory model trained on NOAA. The memory reduced the error of the DMA model on all three sources, most
on Piraeus (−26.5 m, 80% coverage) and least on Norway (−2.0 m, 7% coverage). The transfer does not close the gap
everywhere: on Piraeus the DMA model remained 23.6 m behind the memory model trained on Piraeus and above the best
published result (142.1 m), and on Norway it was 4.1 m worse than our M0 trained on Norway, although better than DR.
<!-- §12.30 -->

### 6.3 Data needed in a new region: memory versus fine-tuning

All results in this section are on validation sets. The evaluation windows are those of Houston, Mississippi Delta and
New York–New Jersey with *t*<sub>0</sub> in the last 7 days of March 2025. The data are the training windows of the *N* = 1, 3, 7 or
14 days before that date; the same windows serve as the memory of our model and as the training data of the
alternatives. The alternatives are fine-tuning the M0 trained on Southern California, with the best of four learning
rates per region and *N* (selected on the same evaluation windows, which deliberately favours fine-tuning), and training
M0 from scratch. <!-- §12.14, §12.24 -->

Fig. 5 shows the FDE of the three approaches against *N*, and Table 7 gives the difference between the memory and the
best fine-tuning. The memory is better at every *N* in every region, and the preregistered criterion is met in all three
regions: at *N* = 7, the memory outperforms the best-tuned fine-tuning with a vessel CI below zero. <!-- §12.24 --> With a
single day of data, the memory already outperforms an M0 trained on all days of the region, which scores 427.9, 572.4
and 774.7 m in Houston, Mississippi Delta and New York–New Jersey. <!-- §12.14, §12.15 --> Fine-tuning is insensitive to
the learning rate: at *N* = 7 the four rates differ by 2–7 m, against a gap of 125–193 m to the memory, so under-tuning
does not explain the gap. <!-- §12.24 --> Fine-tuning and training from scratch are almost indistinguishable at every
*N*.

![](../../reports/paper/figures/F4_data_quantity.png)

Fig. 5. Validation FDE at 10 min against the number of days *N* of data from the new region: (a) Houston, (b) Mississippi
Delta and (c) New York–New Jersey. Memory: the model trained on Southern California, with the *N* days as its memory and
no training. Fine-tuning: the M0 trained on Southern California, fine-tuned on the same *N* days at the best of four
learning rates per region and *N*. From scratch: M0 trained on the *N* days. Dashed line: M0 trained on all days of the
region. Mean of three seeds; *N* on a logarithmic axis. FDE, final displacement error; M0, backbone without memory; lr, learning rate.

Table 7
Validation FDE difference between the memory and the best fine-tuning, in m, with the 95% vessel bootstrap CI (mean of
three seeds). Negative values favour the memory. <!-- T6, T6b; §12.15, §12.24, §12.14 -->

| *N* (days) | Houston | Mississippi Delta | New York–New Jersey |
|---|---|---|---|
| 1 | −92.4 [−105.3, −79.0] | −103.7 [−128.5, −76.1] | −95.5 [−142.6, −55.3] |
| 3 | −118.7 [−133.3, −103.6] | −163.5 [−194.2, −132.2] | −159.3 [−218.3, −108.9] |
| 7 | −125.5 [−141.2, −109.6] | −192.8 [−220.3, −168.1] | −184.7 [−245.6, −134.4] |
| 14 | −128.0 [−144.1, −111.6] | −209.8 [−238.8, −184.6] | −197.4 [−258.4, −145.8] |

<!-- Absolute values (memory / fine-tuning best lr / from scratch), shown in Fig. 5 and kept here for checking:
Houston 1: 351.5/443.8/447.6, 3: 322.6/441.3/442.2, 7: 311.5/437.0/437.1, 14: 304.8/432.8/432.5;
miss 1: 504.5/608.2/614.8, 3: 435.3/598.8/600.0, 7: 393.6/586.4/586.7, 14: 369.8/579.5/577.9;
nynj 1: 749.1/844.6/856.1, 3: 677.6/836.9/838.7, 7: 638.5/823.2/818.8, 14: 608.3/805.7/801.7. -->

The gain of the memory grows with *N* through both coverage and the gain per covered window. From *N* = 1 to *N* = 14,
measured on covered windows with the earlier gate, coverage rises from 0.68 to 0.83 in Houston, from 0.63 to 0.85 in
Mississippi Delta and from 0.45 to 0.73 in New York–New Jersey, and the gain per covered window from −177 to −201 m,
from −229 to −336 m and from −351 to −422 m, respectively. <!-- §12.14 -->

### 6.4 Memory content and the gate

Table 8 reports the validation ablations.

Table 8
Validation FDE at 10 min, in m, mean of three seeds; in parentheses, the mean gate *g* on covered windows. The best result
in each column is in bold. <!-- T5; §12.13, §12.15, §12.17, §12.18 -->

| Model | Southern California | Houston | New York–New Jersey | Mississippi Delta |
|---|---|---|---|---|
| CV | 753.9 | 596.3 | 1060.0 | 841.6 |
| M0 trained on Southern California | 579.5 | 469.0 | 821.6 | 628.8 |
| M0 trained on the region | 579.5 | 432.8 | 709.6 | 560.6 |
| Φ3 (land and habit)<sup>a</sup> | 498.2 | 390.2 | 707.9 | 523.3 |
| kNN-mean (*G* = 24 h) | 643.5 | 378.3 | 604.6 | 464.8 |
| Memory, retrieval-feature gate | 510.5 (0.51) | 310.9 (0.77) | 563.9 (0.60) | 388.2 (0.76) |
| with shuffled memory | 852.3 (0.52) | 910.1 (0.70) | 1169.8 (0.52) | 1047.2 (0.67) |
| with the gate off (*g* = 0) | 586.2 | 474.7 | 829.7 | 636.1 |
| Memory model (past-agreement gate, 25% corruption) | 515.5 (0.47) | 313.4 (0.72) | 567.7 (0.55) | 391.0 (0.73) |
| with shuffled memory | – | 492.0 (0.15) | 836.5 (0.07) | 651.1 (0.13) |
| with the gate off (*g* = 0) | – | 472.0 | 830.9 | 634.4 |
| Joint memory and land/habit physics<sup>b</sup> | **484.7** | 318.5 | 571.9 | 403.0 |
| PAGE-Net (memory model if covered, else Φ3) | 490.4 | **309.7** | **558.7** | **383.9** |

<sup>a</sup> Seeds 0–2, the seeds shared with the memory model, as in PAGE-Net. Φ3 was originally trained with seeds 0–5; their
mean is 498.6, 390.3, 710.1 and 523.1 m (at most 2.2 m different), which changes no comparison.
<sup>b</sup> Not adopted: on covered windows it was worse than the memory model by 10–23 m in the three transfer regions. <!-- §12.17 -->

The gain comes from the content of the memory, not from capacity. With shuffled neighbours, the model with the
retrieval-feature gate becomes worse than CV; with the gate off, the memory model is close to the M0 trained on Southern
California; and the LSTM, with 33% more parameters than M0, is worse than M0. <!-- §12.13, §12.21 --> The
past-agreement gate limits the damage of a wrong memory. The retrieval-feature gate kept trusting shuffled neighbours
(mean *g* on covered windows 0.52–0.70), whereas the past-agreement gate closes (*g* = 0.07–0.15), and its FDE with a shuffled memory
is within 0.7–4.2% of its FDE with the gate off. This robustness costs 0.7–1.0% FDE with a correct memory, within the
preregistered limit of 1%. <!-- §12.13, §12.15 -->

Fig. 6 shows the distribution of *g* in the three transfer regions. With a shuffled memory the gate closes almost
completely: the median *g* is at most 0.03 in every tier and region, and the means in Table 8 (0.07–0.15) come from a
small tail of windows. With the correct memory, *g* rises with difficulty, from a median of 0.76, 0.71 and 0.13 on easy
windows to 0.97, 0.94 and 0.87 on hard windows in Houston, Mississippi Delta and New York–New Jersey. On easy windows,
where CV is already accurate, the model relies more on the physics branch, especially in New York–New Jersey, where
memory coverage is lower. <!-- reports/paper_figures.log -->

![](../../reports/paper/figures/F6_gate_shuffled.png)

Fig. 6. Gate *g* of the memory model, the weight of the memory branch in Eq. (1), on covered validation windows by difficulty tier, with the correct memory of the region and
with a shuffled memory (each window receives the neighbours of another, randomly chosen window): (a) Houston, (b) New
York–New Jersey and (c) Mississippi Delta. Boxes span the interquartile range (IQR), the line marks the median and the
whiskers extend to 1.5 × IQR; outliers are not shown. Seeds 0–2 are pooled. The model was trained on Southern
California and is evaluated without retraining.

The gate has limits. It cannot detect a memory that matches the observed past but not the future, for example a route
that changed after the retrieval point. <!-- §12.15 --> With a shuffled memory, the memory model remains slightly worse than M0
(Houston, 492.0 m against 469.0 m), so it does not fully recover. A learned selector over historical context has been
proposed before (Xu and Qin, 2026); our difference lies in retrieved snapshots and an explicit check of past agreement.
<!-- §13 -->

### 6.5 Where the model loses

On easy windows (lowest CV-error tier), the difference between PAGE-Net and CV ranges from −0.3 to −8.8 m in five
regions, but is +1.6 m in Hampton Roads, +2.0 m in South Florida and +2.0 m in San Francisco in December. PAGE-Net
thus stays within 2 m of CV on easy windows, whereas Φ3 degrades them (test FDE in Houston, 93.07 m against 59.28 m for
CV; Mississippi Delta, 98.07 m against 71.90 m). We therefore do not claim to be better than CV on easy windows.
<!-- §12.21, §12.22 --> In the training region PAGE-Net is only 7.2 m better than Φ3, because the memory is sparse
there (45.6% coverage) and Φ3 already has the habit map. <!-- §12.21 --> With a sparse memory the gain vanishes: Norway
on EnvShip has 7% test coverage and a gain over M0 of 0.8 m (*z* = −3.4). <!-- §12.21, §12.29 -->

Uncovered hard windows fall back to Φ3, and 53–62% of them are turns of at least 45°. The information available at *t*<sub>0</sub>
(the vessel's past, the time of day and the vessel type) does not predict the direction of the turn: no selector passed
in at least three of four regions. <!-- §12.23, §12.25 --> On covered validation windows, the model remains far from an
oracle that picks the best neighbour after the fact (Houston, 291 m against 154 m), and most of the gap (89–96% in
the three transfer regions) lies in windows whose neighbours split into at least three branches. <!-- §12.20 -->

<!-- Negative results section removed (2026-12-13): the published OE papers have no such section. For the Conclusion
(limitations / future work): moving neighbour futures along their path (Frenet frame) was better than the memory model in all
seven validation regions (−4.2 to −20.8 m) but failed the easy-window condition in South Florida (+0.66 m vs +0.63 m);
§12.17, §12.19, §12.20, §12.25, §12.26–§12.28 keep the other failed ideas. -->

### 6.6 Supplement: multiple hypotheses

The final model is deterministic. As a supplement that needs no training, we form up to six hypotheses per window, in
the following order: the prediction of PAGE-Net; the mean trajectories of the neighbour branches (neighbours whose
endpoints lie within 300 m form one branch), largest branch first; and six motion anchors, obtained by k-means on the
memory futures of moving vessels, normalised by speed and scaled to the speed of the query. A hypothesis is skipped if
its endpoint lies within 300 m of one already chosen. <!-- §12.29 --> Retrieving several futures from a memory has
already been proposed for AIS with a memory-augmented network (Koo et al., 2026), so we report this only as a
supplement, not as a contribution. <!-- §13 --> The anchors were corrected once on validation, before the
test: in the first version, near-stationary windows turned GPS noise into outlier anchors. <!-- §12.29 -->

Table 9
Test min-of-*K* error, in m: minFDE for our regions and minADE for EnvShip. Memory − anchors compares, at *K* = 6, with the
same procedure without the neighbour branches, with the 95% vessel bootstrap CI. The single hypothesis (*K* = 1) is the
deterministic prediction of Tables 2 and 4. <!-- T7; §12.29 -->

| Region | *K* = 3 | *K* = 6 | Anchors only, *K* = 6 | Memory − anchors, *K* = 6 |
|---|---|---|---|---|
| San Francisco | 316.7 | 289.5 | 343.0 | −53.6 [−71.0, −30.4] |
| Southern California | 378.7 | 336.4 | 392.0 | −55.6 [−75.1, −38.0] |
| Houston | 187.9 | 157.3 | 208.1 | −50.7 [−56.6, −45.1] |
| New York–New Jersey | 420.5 | 350.7 | 534.4 | −183.7 [−255.4, −118.2] |
| Mississippi Delta | 280.1 | 237.4 | 291.4 | −54.1 [−61.2, −48.6] |
| DMA (ADE) | 56.3 | 46.4 | 47.2 | −0.80 [−1.21, −0.43] |
| NOAA (ADE) | 66.4 | 56.9 | 57.5 | −0.55 [−0.91, −0.23] |
| Piraeus (ADE) | 108.9 | 98.1 | 106.6 | −8.56 [−11.25, −5.32] |
| Norway (ADE) | 86.9 | 78.8 | 80.2 | −1.32 [−2.92, −0.35] |

The neighbour branches are better hypotheses than generic motion anchors in all nine regions (Table 9). The gain is concentrated
on covered and hard windows (hard windows: −141 to −445 m in our regions). On easy windows the memory adds nothing: the
CI includes zero or the difference is slightly positive (Norway, +0.26 m ADE).

## 7. Conclusion

This paper proposed PAGE-Net, a vessel trajectory predictor that combines a temporal convolutional backbone with a
memory of the past AIS trajectories of a region. For each query, trajectories of other vessels that passed the same
place at a similar course and speed are retrieved, moved into the course frame of the query and weighted by a learned
attention. A gate, trained with deliberately corrupted neighbours, mixes them with a physics branch according to how
well their observed past agrees with that of the query. Windows without neighbours use Φ3, the backbone with land and
traffic-habit context. The network is trained once, on Southern California, and transferred to a new region by
replacing its memory and habit map. Model choices were made on validation data, and the test sets were evaluated once.

On the five clean test sets, PAGE-Net reduced the FDE at 10 min relative to Φ3 by 41.0–106.6 m (9–16%), with every
vessel bootstrap CI below zero, and it outperformed Φ3, M0 and the LSTM in all nine regions. A memory nine months old
still reduced the FDE by 64.2 m in San Francisco in December. On the four sources of EnvShip Track A, the memory model
achieved a lower ADE than the best published result (on DMA, 68.90 m against 85.5 m). Trained on DMA and given only
the memory of NOAA, it reached 83.21 m on NOAA, against 101.5 m for the best published model trained on DMA. Trained on
Houston instead of Southern California, PAGE-Net outperformed Φ3 on the validation sets of all seven other regions,
although the absolute error changed with the training region. In a new region, one day of data
used as memory outperformed an M0 trained on all days of the region, and with seven days the memory outperformed the
best-tuned fine-tuning by 125–193 m. The gain comes from the content of the memory: with shuffled neighbours the
past-agreement gate closes (mean *g* 0.07–0.15), at a cost of at most 1% FDE with a correct memory. Inference takes about
1.2 ms per vessel on a CPU. <!-- Tables 2–4, 6–8, A.1; Sections 6.1–6.4 -->

The study has limitations. First, the gain exists only where the memory covers the query: uncovered windows fall back to
Φ3, and with a sparse memory the gain vanishes (Norway, 7% coverage, 0.8 m). Most uncovered hard windows are turns
whose direction could not be predicted from the information available at *t*<sub>0</sub>. Second, PAGE-Net is not better than CV
on easy windows; it stays within 2 m of it. Third, the gate cannot detect a memory that matches the observed past but
not the future, such as a route that changed after the memory was collected, and when the neighbours diverge the model
remains far from an oracle that picks the best neighbour (291 m against 154 m on covered windows in Houston). Fourth,
the main model was trained on one region and one month; training on Houston kept the gain over Φ3 but changed the
absolute error by −14 to +50 m, and the transfer from DMA did not reach the models trained on Piraeus and Norway.
The regions are US coastal waters and the four EnvShip sources, the horizon is 10 min, and the main prediction is
deterministic. Fifth, the memory must be kept current: in San Francisco in
December, the memory of the same month outperformed the one nine months older by 33.4 m on average.
<!-- Sections 6.1, 6.4, 6.5 -->

Future work can address these limitations in four directions. First, giving each neighbour a second candidate future,
moved along its own path (a Frenet frame, which has improved the generalisation of road-traffic predictors to unseen
road geometries; Ye et al., 2023) rather than rigidly, was better than the memory model on validation in all
seven regions, by 4.2–20.8 m, but exceeded the preregistered limit on covered easy windows in South Florida (+0.66 m
against +0.63 m) and was therefore not adopted; a variant that leaves easy windows intact could replace the current
transfer. <!-- §12.27, §12.28 --> Second, uncovered turns need information that AIS kinematics
do not provide, such as the declared destination, traffic separation schemes or port schedules. Third, incremental
updating and pruning of the memory would keep it current and bound its size. Finally, the approach should be tested on
longer horizons, in non-US waters with other traffic rules, and with multiple calibrated hypotheses, for which the
neighbour branches of Section 6.6 are a first step.

## Appendix A. Computational cost

Table A.1 gives the inference time per window, measured on an RTX 4090 GPU and the CPU of the same server.

Table A.1
Inference time per window, in ms. <!-- §12.24, §12.22 -->

| Model | CPU, batch 1 | CPU, batch 1024 | GPU, batch 1 | GPU, batch 1024 |
|---|---|---|---|---|
| M0 | 0.804 | 0.0062 | 0.464 | 0.0006 |
| Φ3 | 0.633 | 0.0068 | 0.519 | 0.0009 |
| Memory model | 1.083 | 0.0136 | 1.287 | 0.0015 |

In addition, the memory model needs the neighbour search, 0.012–0.116 ms per query on the CPU (San Francisco: 0.24 s for 20,000
queries against a memory of 165,000 windows; Houston: 21.8 s for 188,000 queries against 1.49 million windows), and the
assembly of the context, 0.026 ms. The total for one vessel on the CPU is about 1.2 ms, orders of magnitude below the
AIS reporting interval. The memory takes 198 bytes per window (future and past at ten minutes, speed, vessel
identifier and time), that is 31 MiB for San Francisco (164,645 windows) and 303 MiB for Mississippi Delta (1,604,154
windows), the largest region. <!-- bank.npz array sizes, server 2026-12-14 -->

## CRediT authorship contribution statement

**Emmanouil Loukas Zannos:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation,
Data curation, Writing – original draft, Writing – review & editing, Visualization. **Ioannis Hatzilygeroudis:**
Supervision, Writing – review & editing. <!-- TODO: the supervisor's roles to be confirmed with the supervisor. -->

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have
appeared to influence the work reported in this paper. <!-- Confirmed by the user (2026-12-14); the declarations tool
must also be completed at submission (guide). -->

## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit
sectors. <!-- Confirmed by the user (2026-12-14). -->

## Data availability

The AIS data analysed in this study are publicly available at https://hub.marinecadastre.gov/pages/vesseltraffic
(Marine Cadastre, 2025). The EnvShip benchmark is publicly available from its authors (Ma et al., 2026). Other data
will be made available on request.

## Acknowledgements

The authors thank the Department of Computer Engineering and Informatics, University of Patras, for access to the
GPU server (NVIDIA RTX 4090) on which the computations were carried out.

## References

Capobianco, S., Millefiori, L.M., Forti, N., Braca, P., Willett, P., 2021. Deep learning methods for vessel trajectory
prediction based on recurrent neural networks. IEEE Trans. Aerosp. Electron. Syst. 57, 4329–4346.
https://doi.org/10.1109/TAES.2021.3096873.

Chen, Y., Chen, Y., Cui, Y., Cai, X., Yin, C., Cheng, Y., 2025. Optimizing vessel trajectories: advanced denoising and
interpolation techniques for AIS data. Ocean Eng. 327, 120988. https://doi.org/10.1016/j.oceaneng.2025.120988.

Donandt, K., Söffker, D., 2024. Incorporating navigation context into inland vessel trajectory prediction: a Gaussian
mixture model and transformer approach. arXiv preprint arXiv:2406.02344v3. https://doi.org/10.48550/arXiv.2406.02344.

Emmens, T., Amrit, C., Abdi, A., Ghosh, M., 2021. The promises and perils of Automatic Identification System data.
Expert Syst. Appl. 178, 114975. https://doi.org/10.1016/j.eswa.2021.114975.

Geofabrik, 2026. OpenStreetMap data extracts. https://download.geofabrik.de/ (accessed 13 December 2026).
<!-- Extracts with water polygons inside each region (stageC_meta.json, server 2026-12-14):
2026-10-29: Southern California (socal), Houston (texas, louisiana);
2026-12-01: San Francisco, both months (norcal, socal), New York–New Jersey (us-northeast, maryland, delaware),
Mississippi Delta (louisiana, mississippi, alabama, florida);
2026-12-10: Hampton Roads (north-carolina, virginia, maryland, south-carolina, delaware, us-northeast), South Florida
(florida), Pacific Northwest (british-columbia, washington, oregon).
The spec (§5, §12.22) gives 2026-12-09 for the last snapshot; the meta says 2026-12-10. -->

Goh, J.-H., Teng, Y., Zhu, T., Kang, H.-S., Siow, C.-L., Guedes Soares, C., 2026. Data-driven AIS trajectory
reconstruction framework for reliable ship trajectory prediction under sparse and irregular data conditions. Ocean Eng.
364, 127152. https://doi.org/10.1016/j.oceaneng.2026.127152.

Huang, F., Liu, Z., Li, X., Mou, F., Li, P., Fan, Z., 2024. Vessel trajectory prediction based on AIS data: dual-path
spatial–temporal attention network with multi-attribute information. J. Mar. Sci. Eng. 12, 2031.
https://doi.org/10.3390/jmse12112031.

Koo, W., Chang, S., Kim, H., 2026. AIS-based vessel trajectory prediction using memory-augmented neural networks. arXiv
preprint arXiv:2606.06311. https://doi.org/10.48550/arXiv.2606.06311.

Li, Y., Song, L., Yang, Z., Li, H., 2026. Cluster-aware deep learning-based vessel trajectory prediction for maritime
traffic management. Ocean Coast. Manag. 276, 108160. https://doi.org/10.1016/j.ocecoaman.2026.108160.

Ma, K., Han, Q., Yao, J., Song, C., Wang, H., Wu, C., Chiasserini, C.F., 2026. EnvShip: A unified framework for context-aware and
cross-region vessel trajectory forecasting. arXiv preprint arXiv:2606.15240v2. https://doi.org/10.48550/arXiv.2606.15240.
<!-- Seven authors in the order of the v2 PDF header (the arXiv abstract page omits Chiasserini and lists Song before
Yao). The v2 HTML lists KDD 2027 (Datasets & Benchmarks); cite as published only if
it appears. -->

Marchetti, F., Becattini, F., Seidenari, L., Del Bimbo, A., 2020. MANTRA: memory augmented networks for multiple
trajectory prediction. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR),
pp. 7143–7152. https://doi.org/10.1109/CVPR42600.2020.00717.

Marine Cadastre, 2025. Vessel traffic data (AIS), March and December 2025.
https://hub.marinecadastre.gov/pages/vesseltraffic (accessed 13 December 2026).

Nguyen, D., Fablet, R., 2024. A transformer network with sparse augmented data representation and cross entropy loss
for AIS-based vessel trajectory prediction. IEEE Access 12, 21596–21609. https://doi.org/10.1109/ACCESS.2024.3349957.

OpenStreetMap contributors, 2026. Land polygons. https://osmdata.openstreetmap.de/data/land-polygons.html (accessed 13
December 2026). Data available under the Open Database License.

Raisi, Z., Nazarzehi Had, V.M., 2026. Protocol before progress: leakage-aware evaluation of AIS-based vessel trajectory
prediction. arXiv preprint arXiv:2609.25827v2. https://doi.org/10.48550/arXiv.2609.25827.

Shin, G.-h., Yang, H., 2025. Vessel trajectory prediction in harbors: a deep learning approach with maritime-based data
preprocessing and berthing side integration. Ocean Eng. 316, 119908. https://doi.org/10.1016/j.oceaneng.2024.119908.

Xie, H., Shi, Z., Jiang, Y., Ren, Y., 2026. Channel-aware residual BiLSTM for ship trajectory prediction and collision
risk assessment in restricted waters. J. Mar. Sci. Eng. 14, 1437. https://doi.org/10.3390/jmse14151437.

Xu, Z., Qin, R., 2026. AIS-based vessel trajectory prediction using H3-indexed historical trajectory context. J. Mar.
Sci. Eng. 14, 1496. https://doi.org/10.3390/jmse14161496.

Ye, L., Zhou, Z., Wang, J., 2023. Improving the generalizability of trajectory prediction models with Frenét-based
domain normalization. arXiv preprint arXiv:2305.17965v3. https://doi.org/10.48550/arXiv.2305.17965.

Yin, X., Yue, H., Yu, Q., Feng, H., Zhang, Z., 2026. AIS-based risk-aware multi-graph vessel trajectory prediction with
conditional intention modeling. Ocean Eng. 364, 126755. https://doi.org/10.1016/j.oceaneng.2026.126755.

Yu, Y., Lin, H., Dai, S., 2026. RIST-Net: a risk-aware spatiotemporal interaction and risk-guided multi-scale trend
decoding network for vessel trajectory prediction. Ocean Eng. 367, 127938. https://doi.org/10.1016/j.oceaneng.2026.127938.

Zhang, P., Yang, T., Yang, D., Jiang, N., Du, K., Yang, M., 2026. Spatially constrained memory-augmented vessel
trajectory prediction in complex nearshore waters. ISPRS Int. J. Geo-Inf. 15, 506. https://doi.org/10.3390/ijgi15110506.

<!--
## Remaining before this section is final

- [x] Tables 2, 4, 5, 6 and 7 checked against `paper_tables.py` v0.4.
- [x] Two Φ3 validation values (Table 5, footnote 4): the ceiling file averages Φ3 seeds 0–5, the switch seeds 0–2
      (`reports/phase3_rtx`, checked 2026-12-13).
- [x] Table 1 (data, `paper_tables.py` T1) in Section 3.3 (T1 v0.5, server run 2026-12-13).
- [x] EnvShip minute grid → 20 s interpolation cost in Section 3.4 (`minute_grid_interp_cost`, server 2026-12-14).
- [x] Figures F3, F4, F6 (`paper_figures.py` v0.1, 2026-12-13).
- [x] Figures F1 (architecture, `paper_figures.py` v0.5), F2 (map, `paper_map.py` v0.1), F5 (example trajectories,
      `paper_examples.py` v0.7), checked visually 2026-12-14.
- [ ] Confirm with the supervisor (when the draft is ready): affiliation, his CRediT roles, corresponding author, the acknowledgement of the GPU server.
- [ ] Rerun the literature search for EnvShip results before submission (§12.21).

(Table numbers in this checklist are the old draft numbers: old Table 5 = new Table 6, old 4 = 2, old 2 = 3,
old 6 = 5, old 7 = 8.)
-->
