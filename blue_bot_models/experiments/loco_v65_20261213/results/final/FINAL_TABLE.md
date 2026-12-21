# V65 final comparison (simulation; same seeds for every row)

Scores = (2 x rug + parquet + friction 8) / 4 success share; 40 sequences per test (rug 24, parquet 8, friction 8). Sorted by FULL + mean of left / right. Standard error of one score about 0.06.

| candidate | profile | left | right | FULL | FULL rug | mean L/R | Pi-rule stops (L/R) | main failures (FULL) |
|---|---|---|---|---|---|---|---|---|
| c8_R1454 | LATE_SLOW4 | 0.854 | 0.760 | 0.760 | 0.83 | 0.807 | 0.15 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 2, 'turn L:heading': 1, '0:tilt (Pi rule)': 1} |
| c7_J293 | LATE_SLOW4 | 0.802 | 0.688 | 0.792 | 0.83 | 0.745 | 0.12 | {'2:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 2, 'turn L:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c4_L1490 | LATE_SLOW4 | 0.833 | 0.760 | 0.719 | 0.75 | 0.797 | 0.12 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 3, 'turn L:heading miss': 2, '2:tilt (Pi rule)': 1, 'turn R:heading': 1, '0:tilt (Pi rule)': 1} |
| c5_R700 | LATE_SLOW6 | 0.854 | 0.708 | 0.729 | 0.83 | 0.781 | 0.11 | {'sequence:ended early': 2, '1:tilt (Pi rule)': 2, 'turn R:heading': 2, '2:tilt (Pi rule)': 1, 'turn L:heading': 1, '0:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1} |
| c7_L1045 | LATE_SLOW4 | 0.844 | 0.698 | 0.740 | 0.79 | 0.771 | 0.14 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 2, '2:tilt (Pi rule)': 1, 'turn R:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c8_J697 | LATE_SLOW4 | 0.802 | 0.750 | 0.719 | 0.75 | 0.776 | 0.11 | {'2:tilt (Pi rule)': 4, '1:tilt (Pi rule)': 2, 'turn R:heading': 1, 'turn L:heading': 1, '0:tilt (Pi rule)': 1, 'turn L:heading miss': 1, '3:tilt (Pi rule)': 1} |
| c7_R480 | LATE_SLOW4 | 0.781 | 0.740 | 0.729 | 0.71 | 0.760 | 0.14 | {'3:tilt (Pi rule)': 5, '1:tilt (Pi rule)': 2, 'sequence:ended early': 1, 'turn R:heading': 1, 'turn L:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c7_R480 | LATE_SLOW6 | 0.823 | 0.740 | 0.708 | 0.79 | 0.781 | 0.12 | {'3:tilt (Pi rule)': 4, '1:tilt (Pi rule)': 2, 'turn L:heading': 1, 'sequence:ended early': 1, 'turn R:heading': 1, 'turn L:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c4_L1490 | LATE_SLOW6 | 0.792 | 0.740 | 0.719 | 0.75 | 0.766 | 0.12 | {'2:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 2, 'turn L:heading miss': 2, 'sequence:ended early': 1, '0:tilt (Pi rule)': 1} |
| c6_soupA | LATE_SLOW4 | 0.792 | 0.740 | 0.719 | 0.75 | 0.766 | 0.14 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn L:heading miss': 2, 'turn L:hold': 1, '3:tilt (Pi rule)': 1, 'turn L:heading': 1, '0:tilt (Pi rule)': 1} |
| c6_soupA | LATE_SLOW6 | 0.823 | 0.688 | 0.729 | 0.83 | 0.755 | 0.12 | {'sequence:ended early': 2, '3:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 2, 'turn R:heading': 2, 'turn L:heading': 1, '0:tilt (Pi rule)': 1} |
| c5_R700 | LATE_SLOW4 | 0.833 | 0.719 | 0.698 | 0.71 | 0.776 | 0.12 | {'3:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 2, 'sequence:ended early': 1, 'turn R:heading': 1, 'turn L:heading': 1, 'turn R:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c6_J1728 | LATE_SLOW4 | 0.792 | 0.708 | 0.719 | 0.75 | 0.750 | 0.12 | {'3:tilt (Pi rule)': 5, '1:tilt (Pi rule)': 2, 'sequence:ended early': 1, 'turn L:heading': 1, 'turn L:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c7_J293 | LATE_SLOW6 | 0.812 | 0.688 | 0.719 | 0.75 | 0.750 | 0.12 | {'3:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'turn L:heading miss': 2, 'turn R:heading miss': 1, 'sequence:ended early': 1, 'turn R:heading': 1, '0:tilt (Pi rule)': 1} |
| c8_L268 | LATE_SLOW4 | 0.844 | 0.656 | 0.698 | 0.71 | 0.750 | 0.14 | {'3:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 3, 'turn L:heading miss': 2, '2:tilt (Pi rule)': 2, 'turn R:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c2_R365 | LATE_SLOW6 | 0.812 | 0.729 | 0.656 | 0.62 | 0.771 | 0.17 | {'turn L:heading': 3, '1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'sequence:ended early': 2, 'turn R:heading': 2, '3:tilt (Pi rule)': 1, '0:tilt (Pi rule)': 1} |
| c7_L1045 | LATE_SLOW6 | 0.844 | 0.635 | 0.667 | 0.71 | 0.740 | 0.14 | {'3:tilt (Pi rule)': 4, '2:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 2, 'turn R:heading': 2, 'turn L:hold': 1, 'turn L:heading miss': 1, '0:tilt (Pi rule)': 1} |
| c6_J1728 | LATE_SLOW6 | 0.792 | 0.677 | 0.646 | 0.67 | 0.734 | 0.14 | {'3:tilt (Pi rule)': 4, '1:tilt (Pi rule)': 3, 'sequence:ended early': 2, 'turn L:heading': 1, 'turn R:heading': 1, 'turn L:heading miss': 1, 'turn R:heading miss': 1, '0:tilt (Pi rule)': 1} |
| V3_deployed | LATE_SLOW6 | 0.812 | 0.698 | 0.604 | 0.58 | 0.755 | 0.16 | {'turn L:heading': 4, '2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 3, 'turn L:heading miss': 2, 'turn R:heading': 1, 'sequence:ended early': 1, 'turn L:hold': 1, '0:tilt (Pi rule)': 1} |
| c2_R365 | LATE_SLOW4 | 0.771 | 0.698 | 0.604 | 0.58 | 0.734 | 0.19 | {'turn L:heading': 4, '1:tilt (Pi rule)': 3, 'turn R:heading': 3, '2:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 2, 'turn L:hold': 1, '0:tilt (Pi rule)': 1} |
| V3_deployed | LATE_SLOW4 | 0.792 | 0.635 | 0.458 | 0.42 | 0.714 | 0.17 | {'turn L:heading': 9, '1:tilt (Pi rule)': 4, '2:tilt (Pi rule)': 3, 'turn R:heading': 2, 'turn L:heading miss': 1, 'turn L:hold': 1, 'turn R:heading miss': 1, '0:tilt (Pi rule)': 1} |
