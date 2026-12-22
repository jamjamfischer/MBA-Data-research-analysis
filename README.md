# GenAI Adoption and Employee Productivity in South African Banking

Analysis code and output for an MBA dissertation examining the relationship between
generative AI (GenAI) adoption and self-reported employee productivity in the South
African banking sector.

**Dissertation** — *Examining the Relationship Between Generative Artificial Intelligence
Adoption and Employee Productivity: A Study of the South African Banking Sector*
**Author** — Jamie Fischer
**Module** — BUAM05, Strategic Management Project
**Institution** — Exeed College, in collaboration with Plymouth Marjon University
**Submitted** — December 2026

---

## What is in this repository

| File | Description |
|---|---|
| `genai_analysis.py` | The analysis script. Performs every calculation reported in Chapter 4 and Section 4.5. |
| `output.txt` | The script's console output, reproduced in the dissertation as Appendix E. |

The script is reproduced in the dissertation as Appendix F, so this repository and the
submitted document contain the same code.

## The survey data is not included

`GenAI_analysis_ready.csv` is deliberately absent from this repository.

Participants were told that responses were anonymous and that no identifying information
would be collected, and the study was approved on that basis. Although the dataset holds no
names, email addresses or IP addresses, it does hold combinations of employer type, role,
tenure, education and age band. A re-identification check found 78 distinct demographic
combinations across the 87 respondents, of which 71 are unique to a single person, so
publishing the file would weaken the anonymity undertaking given to participants and would
sit poorly with the Protection of Personal Information Act 4 of 2013.

Appendix B of the dissertation documents how every variable was constructed and Appendix C
records the data-cleaning and analysis decision rules, so the analysis can be followed in
full without the raw file. The dataset can be made available to examiners on request.

## Running the analysis

```bash
pip install pandas numpy scipy
python genai_analysis.py GenAI_analysis_ready.csv
```

The script takes the path to the cleaned dataset as its single argument and defaults to
`GenAI_analysis_ready.csv` in the working directory. It writes nothing to disk, printing
everything to standard output, so redirect it to capture a transcript.

```bash
python genai_analysis.py GenAI_analysis_ready.csv > output.txt
```

**Environment** — the results in `output.txt` were produced under Python 3.13 with
pandas 3.1.2, NumPy 2.5.5 and SciPy 1.18.1. The script prints the interpreter and library
versions as its first line, so any run records the environment that produced it. No other
dependencies are required and nothing beyond the standard library is imported apart from
those three packages.

## What the script computes

Each block of output is labelled with the Chapter 4 table it supports.

- **Sample and adoption profile** — response accounting, tool access, usage frequency,
  training provision and activity counts (Tables 4.1 and 4.2)
- **Reliability** — Cronbach's alpha and corrected item-total correlations for each
  multi-item scale, with Spearman-Brown for the two-item adoption index (Table 4.3)
- **Descriptive statistics** — means, standard deviations and ranges for every
  constructed variable (Table 4.4)
- **Correlations** — Pearson correlations between the predictors and productivity, and
  between adoption and each productivity dimension (Table 4.5)
- **Regression** — ordinary least squares with four predictors, reported alongside HC3
  heteroscedasticity-consistent standard errors and confidence intervals (Table 4.6)
- **Diagnostics** — variance inflation factors, tolerance, Durbin-Watson, Shapiro-Wilk,
  Breusch-Pagan in both the original and studentised forms, and residual spread by
  quartile of fitted values (Section 4.5)
- **Supplementary tests** — a Welch t-test comparing users and non-users, and a
  sensitivity analysis substituting the ordinal frequency item for the adoption index
  (Table 4.7)

The regression is implemented directly with `numpy.linalg.lstsq` rather than through a
modelling library, and the HC3 standard errors are computed from the leverage values, so
every step of the estimation is visible in the source rather than delegated.

## Headline results

Based on 87 analysable responses from 97 received.

- The model explains 36.3% of the variance in self-reported productivity, adjusted
  R² = .332, F(4, 82) = 11.68, p < .001
- AI knowledge is the only significant predictor, β = .512, p < .001, and remains
  significant under robust standard errors at p = .001
- Adoption, training provision and trust in AI are not significant, either in the
  ordinary or the robust estimation
- Adoption correlates with productivity on its own, r = .374, p < .001, but is no longer
  significant once AI knowledge enters the model
- All multi-item scales reached acceptable internal consistency, with alpha between .758
  and .867

**A note on the diagnostics.** The Breusch-Pagan test is significant, so the homoscedasticity
assumption does not hold and the residual spread narrows as fitted values rise. The
coefficients are therefore reported with HC3 robust standard errors throughout. No
conclusion changes under the robust estimation, but the ordinary standard errors on their
own would overstate the precision of the estimates. Section 4.5 of the dissertation sets
this out in full.

Organisational support, one of the five constructs the study set out to test, could not be
examined. A configuration error in the questionnaire prevented the Section H items from
being displayed to respondents. This is disclosed in Section 4.2 and treated as a limitation
rather than a finding.

## Citation

```
Fischer, J. (2026) Examining the relationship between generative artificial intelligence
adoption and employee productivity: a study of the South African banking sector.
MBA dissertation. Exeed College in collaboration with Plymouth Marjon University.
```

## Licence

No licence has been applied. The code is published for examination and reproducibility and
all rights are reserved. Please ask before reusing it.
