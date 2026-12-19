# Singing confidence screening: count-level replay

Effect of Onset Tolerance on Confidence Threshold Selection in Singing Transcription
Count-level replication supplement

Unzip and run python audit.py with Python 3.12 and NumPy 2.5.5. Compare the printed results to results.txt. The script reproduces the paired analyses from the event counts in windows.csv and stress.csv. See the article for pitch estimation, calibration and note matching.

windows.csv: 22752 rows. Each row gives a recording, tracker (swift=SwiftF0, crepe=CREPE, pesto=PESTO), group (N20EMv2 song number or Vocadito development group), annotation (ann 0 external, 1 and 2 two references for the same development clips), db (gain), alg (run: min. 3 frames; dp: global), target (80 strict, 99 relaxed), tol (ms), predicted count pred, reference count N, and maximum-cardinality match count hit. External recording identifiers are recoded; the pXX portion preserves prefix groups, not verified identities. Songs 4 and 17 are the 18 performances in the published test partition.
stress.csv: 22608 rows. N20EMv2 only, -18 dB, run segmentation. length is the minimum number of frames and shift the number of milliseconds subtracted from the first frame center with zero clipping. The common 3/8 setting must match windows.csv exactly. Other conditions are sensitivity analyses.
Output row order: SwiftF0, CREPE, PESTO. Columns for windows: 25, 50, 100, 150 ms. Scores are percentages; gaps are relaxed minus strict. Interval arrays have window, tracker, then bounds. Score arrays have tracker, strict/relaxed, then window. "test" uses only songs 4 and 17. Choices 0 and 1 refer to strict and relaxed screens. Five thousand paired song resamples use seed 20261218. Prefix resampling is separate.
Figure 1 and Table I: gap and pooled scores, run/dp -18. Table II: duration and shift, columns 1 and 4. Figure 2: SwiftF0 (first entry) of extra matches and break-even at shift 8. Ties in selection default to strict. This exploratory analysis is conditional on the frozen models.

## Data sources and attribution

The event counts are derived from evaluations using the following datasets; no audio is included:

- Bittner et al., *vocadito*, version 3, [DOI: 10.5281/zenodo.5578807](https://doi.org/10.5281/zenodo.5578807), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Gu et al., *N20EMv2*, [DOI: 10.5281/zenodo.10814703](https://doi.org/10.5281/zenodo.10814703), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The CSV files contain per-recording reference, prediction and match counts. Source-dataset license terms apply where relevant. The scripts reproduce count-level analyses rather than model inference from audio.
