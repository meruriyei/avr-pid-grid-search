# Census protocol

English translation of `protocol_original_zh.md`, with the file names of this repository. Fixed on 6 December 2026 and
not changed afterwards; departures are recorded at the end with date and reason.

**Purpose.** To replace a sample of fifteen papers traced through comparison tables by a sample obtained by rule, and
to cover 2021–2026.

## Frame

All works in OpenAlex that cite Gaing 2004 (doi:10.1109/TEC.2003.821821) or Gozde and Taplamacioglu 2011
(doi:10.1016/j.jfranklin.2011.05.012), published 2021–2026. Query date 6 December 2026, script `query.py`, raw result
`query_result.json` (559 works). The 28 papers of 2004–2020 already read are judged again by the same full-text rules.

## Title screening (`title_screening.py`, rules fixed as regular expressions)

- T1: the title contains AVR or "voltage regulat".
- T2: the title does not indicate a controller other than a three-gain integer-order PID.
- T3: the title does not indicate a review.
- T4: the title does not indicate another problem or another class of controller, and the work is in English.

## Full-text screening (decision and reason for each work in `fulltext_screening.md`)

- F1: the full text can be obtained (open access or through the university library). Works not obtained are listed
  separately and do not count as excluded.
- F2: the plant is the standard AVR of four first-order blocks with Ka=10, Ta=0.1, Ke=1, Te=0.4, Kg=1, Tg=1, Ks=1,
  Ts=0.01. If other operating points are also treated, only this one is taken.
- F3: at least one result is a three-gain integer-order PID obtained by an optimisation method proposed or run in the
  paper, with the gains printed.
- F4: step-response metrics of that gain set are printed (peak value or overshoot, and settling time).

Works that pass F1–F4 are recomputed.

## Recomputation

1. Reproducibility: peak value and settling time (2% or 5% band) are recomputed from the printed gains; a set is
   reproduced if both agree within 0.01. Sets that are not are tried with the PI-D loop and a parallel derivative
   filter with N=100, and the outcome is recorded.
2. Objective: ITSE, another single integral criterion, the W of Gaing, or another composite. Recorded: whether search
   bounds, simulation horizon, settling band, controller realisation and number of runs are stated.
3. For reproduced sets with ITSE as objective: J/J* at T=2, 10 and 20 s and at the stated horizon.
4. Whether the three gain sets of Gozde 2011 are listed as comparators and an improvement over them is claimed.

## Limitations stated in advance

- The frame contains only works that cite one of the two papers.
- Title screening misses papers whose title does not mention the AVR, such as algorithm papers with the AVR as one of
  several applications.
- The entries for 2026 are incomplete, as they end at the query date.

## Departures

- 6 Dec 2026, after title screening and before reading full texts: rule T4 added. It was written after the titles
  passing T1–T3 had been seen. Some patterns that had no effect (PSS, ANN, PI controller) were corrected the same day,
  which changed the candidates from 46 to 43.
- 6 Dec 2026, at recomputation: a settling band of 1% admitted besides 2% and 5%, because one source states it. This
  gave 72 reproduced sets instead of 71 at that stage.
- 6 Dec 2026, at recomputation: a reading with the sensor output as controlled variable was tried and dropped.
  Corrected on 17 Dec 2026: the entry first gave as reason that this reading cannot be distinguished from the printed
  loop at the tolerance used. That was wrong. It reproduces 9 of the 93 sets, 8 of which the terminal voltage also
  reproduces, against 81 for the terminal voltage. One source (10.51483/ijaiml.6.9s.2026.2031-2037) prints a closed loop
  whose output is the sensor signal; by its own formula one of its five sets is reproduced, and a different one at the
  terminal voltage.
- 6 Dec 2026, after an internal review of the draft: scan over sixteen filter coefficients added (the protocol has only
  N=100). A category "peak value only" was introduced and later replaced by a description of each set.
- 6 Dec 2026: the protocol provides J/J* for sets tuned with ITSE. Only one recent source uses ITSE as a separate
  criterion, so the comparison was made for each integral criterion the sources use.
- 6 Dec 2026: one of seven works first recorded as not obtained (IEEE Access 2026) was read on the publisher's page and
  excluded under F3 (analytical design). Six remained.
- The 28 papers of 2004–2020 were judged again by F2–F4 (25 comply). They were still found through comparison tables
  and do not belong to this frame; the paper reports the two groups separately.
- 6 Dec 2026, after the same review: frame and title rules applied to 2004–2020 (`query_2004_2020.py`) up to title
  screening only, to report coverage. The frame has 1471 works and 120 pass the title rules; 19 of the 28 papers read
  are among these 120, four are in the frame but fail the title rules, four are outside it and one is a source paper.
- 6 Dec 2026, after four further full texts were obtained: these were transcribed from the PDF text layer by Claude
  (`extraction/batch12-result.json`), not by Gemini. Three were retained (eight gain sets, all reproduced) and one was
  excluded under F3. The census then stood at 559, 43, 2 not obtained, 16 excluded, 25 retained, with 80 of 93 sets
  reproduced. Still not obtained: 10.1063/5.0144167 and 10.1177/01423312211037967.
- 7 Dec 2026, after the results of all readings of the twelve sets not reproduced had been seen: a reading with a
  finite horizon and the last sample as final value added (`analysis_final_value.py`). Horizons from 0.5 to 20 s were
  scanned at about 120 values. One set (Measurement 2025) agrees in overshoot, settling time and rise time at 0.85 s,
  and also in the steady-state error of 0.0056, which was not used to choose the horizon. Some of the other eleven meet
  the criterion at some horizon, but rows of the same paper need different horizons; they are not interpreted.

The paper reports 81 reproduced sets: one gain was later corrected as a presumed misprint.
