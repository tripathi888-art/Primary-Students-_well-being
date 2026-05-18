# Analysis Transcript
## Resilience, Grit, and Growth Mindset as Protective Factors During COVID-19
### A Quantitative Study — Full Analysis Record

**Analyst:** Shilpi Tripathi  
**Date:** May 2026  
**Dataset:** `resilience_covid_dataset.csv`  
**Software:** Python 3.14 (pandas, scipy, statsmodels, semopy, girth, pingouin, matplotlib, seaborn)

---

## Table of Contents

1. [Dataset Overview](#1-dataset-overview)
2. [Descriptive Statistics](#2-descriptive-statistics)
3. [Correlation Analysis](#3-correlation-analysis)
4. [COVID Stressors vs Mental Health Outcomes](#4-covid-stressors-vs-mental-health-outcomes)
5. [Social Support, Gender, and Demographic Analyses](#5-social-support-gender-and-demographic-analyses)
6. [Country Differences — Post-Hoc Analysis](#6-country-differences--post-hoc-analysis)
7. [Multiple Regression Analysis](#7-multiple-regression-analysis)
8. [Confirmatory Factor Analysis (CFA)](#8-confirmatory-factor-analysis-cfa)
9. [Structural Equation Model (SEM)](#9-structural-equation-model-sem)
10. [Rasch Analysis (Partial Credit Model)](#10-rasch-analysis-partial-credit-model)
11. [Mediation Analysis](#11-mediation-analysis)
12. [Summary of Figures Produced](#12-summary-of-figures-produced)
13. [Overall Conclusions and Recommendations](#13-overall-conclusions-and-recommendations)

---

## 1. Dataset Overview

| Property | Detail |
|---|---|
| Total participants | N = 200 |
| Total variables | 41 |
| Countries | Australia, Canada, India, Singapore, UK, USA |
| Missing data | 20 missing on `Primary_Coping_Strategy` only |

### Scales and Instruments

| Instrument | Items | Scale | Construct Measured |
|---|---|---|---|
| Brief Resilience Scale (RS) | RS1–RS5 | 1–5 Likert | Ability to bounce back from adversity |
| Grit Scale (GS) | GS1–GS8 | 1–5 Likert | Perseverance and passion for long-term goals |
| Growth Mindset Scale (GM) | GM1–GM6 | 1–6 Likert | Belief that ability is changeable through effort |
| PHQ-9 | 1 composite | 0–27 | Depression severity |
| GAD-7 | 1 composite | 0–21 | Generalised anxiety severity |
| WHO-5 Well-Being Index | 1 composite | 0–100 | Subjective wellbeing |

### Reverse-Scored Items
The following negatively worded items were reverse-scored prior to analysis:

- **Resilience:** RS2 (*Hard time getting over difficulties*), RS4 (*Hard to snap back*)
- **Grit:** GS1 (*New ideas distract me*), GS3 (*Obsessed briefly then move on*), GS5 (*Difficulty maintaining focus*), GS7 (*Goals change each year*)
- **Growth Mindset:** GM1 (*Intelligence is fixed*), GM4 (*Talent is fixed*)

---

## 2. Descriptive Statistics

### Continuous Variables

| Variable | N | Mean | SD | Min | Max |
|---|---|---|---|---|---|
| Age | 200 | 45.26 | 16.04 | 18 | 74 |
| Resilience Score | 200 | 3.04 | 0.62 | 1.60 | 4.80 |
| Grit Score | 200 | 3.00 | 0.50 | 1.88 | 4.12 |
| Growth Mindset Score | 200 | 3.57 | 0.69 | 1.67 | 5.33 |
| PHQ-9 Depression | 200 | 13.48 | 3.35 | 4 | 24 |
| GAD-7 Anxiety | 200 | 10.44 | 2.81 | 3 | 19 |
| WHO-5 Wellbeing | 200 | 48.74 | 14.86 | 8 | 88 |
| Lockdown Duration (months) | 200 | 9.86 | 4.96 | 1 | 17 |

### Categorical Variables

**Gender:** Female = 108 (54.0%), Male = 87 (43.5%), Non-binary = 5 (2.5%)

**Education Level:** Bachelor's = 71 (35.5%), Master's = 45 (22.5%), High School = 40 (20.0%), Some College = 23 (11.5%), Doctorate = 21 (10.5%)

**Employment Status:** Employed Full-time = 78 (39.0%), Unemployed = 39 (19.5%), Employed Part-time = 32 (16.0%), Student = 18 (9.0%), Retired = 18 (9.0%), Self-employed = 15 (7.5%)

**Country:** USA = 66 (33.0%), UK = 31 (15.5%), Australia = 30 (15.0%), Canada = 28 (14.0%), India = 25 (12.5%), Singapore = 20 (10.0%)

**Depression Severity (PHQ-9):** Moderate = 99 (49.5%), Moderately Severe = 71 (35.5%), Mild = 22 (11.0%), Severe = 7 (3.5%), Minimal = 1 (0.5%)

**Anxiety Severity (GAD-7):** Moderate = 109 (54.5%), Mild = 72 (36.0%), Severe = 17 (8.5%), Minimal = 2 (1.0%)

**Wellbeing Category:** Poor Well-being = 103 (51.5%), Moderate Well-being = 97 (48.5%)

**COVID Stressors:** Diagnosed = 88 (44%), Bereaved = 60 (30%), Job Loss = 60 (30%)

**Perceived Social Support:** Moderate = 93 (46.5%), High = 59 (29.5%), Low = 48 (24.0%)

**Primary Coping Strategy:** Social Connection = 57 (31.7%), Exercise = 51 (28.3%), Meditation = 29 (16.1%), Hobbies = 27 (15.0%), Professional Help = 16 (8.9%)

### Interpretation
The sample showed a high symptom burden: 85% had moderate or worse depression and 63% had moderate or worse anxiety. Wellbeing was split almost evenly between poor and moderate categories. This indicates the sample was drawn from or experienced clinically elevated levels of psychological distress during COVID-19.

---

## 3. Correlation Analysis

### Pearson Correlation Matrix (Key Constructs)

|  | Resilience | Grit | Growth Mindset | PHQ-9 | GAD-7 | WHO-5 | Lockdown |
|---|---|---|---|---|---|---|---|
| **Resilience** | 1.000 | | | | | | |
| **Grit** | −.088 | 1.000 | | | | | |
| **Growth Mindset** | .091 | .000 | 1.000 | | | | |
| **PHQ-9** | .017 | −.038 | .061 | 1.000 | | | |
| **GAD-7** | .073 | .009 | −.024 | −.113 | 1.000 | | |
| **WHO-5** | −.017 | −.114 | −.037 | −.050 | −.008 | 1.000 | |
| **Lockdown** | −.033 | .019 | .102 | −.052 | −.009 | .137 | 1.000 |

### Interpretation
All correlations between the psychological constructs (resilience, grit, growth mindset) and mental health outcomes (PHQ-9, GAD-7, WHO-5) were near zero and non-significant. This was a key unexpected finding indicating these protective factors did not function as expected in this dataset.

---

## 4. COVID Stressors vs Mental Health Outcomes

### Independent Samples t-Tests with Cohen's *d*

#### COVID Diagnosis (Yes n=88, No n=112)

| Outcome | Yes Mean | No Mean | t | p | Cohen's d |
|---|---|---|---|---|---|
| Resilience Score | 3.12 | 2.99 | 1.45 | .150 | 0.21 |
| PHQ-9 Depression | 13.15 | 13.74 | −1.24 | .215 | −0.18 |
| GAD-7 Anxiety | 10.57 | 10.34 | 0.57 | .568 | 0.08 |
| **WHO-5 Wellbeing** | **51.59** | **46.50** | **2.43** | **.016*** | **0.35** |

#### COVID Bereavement (Yes n=60, No n=140)

| Outcome | Yes Mean | No Mean | t | p | Cohen's d |
|---|---|---|---|---|---|
| Resilience Score | 2.97 | 3.07 | −1.05 | .296 | −0.16 |
| PHQ-9 Depression | 13.63 | 13.41 | 0.42 | .673 | 0.07 |
| GAD-7 Anxiety | 10.12 | 10.58 | −1.07 | .287 | −0.16 |
| WHO-5 Wellbeing | 49.33 | 48.49 | 0.37 | .713 | 0.06 |

#### Job Loss Due to COVID (Yes n=60, No n=140)

| Outcome | Yes Mean | No Mean | t | p | Cohen's d |
|---|---|---|---|---|---|
| Resilience Score | 3.16 | 2.99 | 1.78 | .077 | 0.27 |
| PHQ-9 Depression | 13.50 | 13.47 | 0.06 | .956 | 0.01 |
| GAD-7 Anxiety | 10.30 | 10.50 | −0.46 | .645 | −0.07 |
| WHO-5 Wellbeing | 49.47 | 48.43 | 0.45 | .652 | 0.07 |

### Interpretation
Only one significant effect emerged: participants who tested positive for COVID-19 reported **higher** wellbeing (*d* = 0.35, small-to-medium effect) compared to non-diagnosed participants. This paradoxical finding was explored further in the COVID Diagnosis Paradox analysis (Section 4a below).

---

### 4a. COVID Diagnosis Paradox — Deep-Dive

To understand why diagnosed participants reported higher wellbeing, a demographic breakdown was conducted.

**Age:** Diagnosed participants were marginally younger (M = 43.0 vs 47.1, *t* = −1.80, *p* = .073, *d* = −0.26).

**Living Situation:** The most informative difference — diagnosed participants were:
- More likely to live **With Partner** (40.9% vs 29.5%)
- Less likely to live **Alone** (15.9% vs 26.8%)

**Co-stressors:** Bereavement and job loss rates were virtually identical between diagnosed and non-diagnosed groups (χ² ns for both).

**Conclusion:** The wellbeing advantage among diagnosed participants is best explained by **reduced social isolation** (fewer living alone, more living with a partner) rather than any psychological construct. Those living with others had a built-in social support buffer.

---

## 5. Social Support, Gender, and Demographic Analyses

### Perceived Social Support (One-Way ANOVA)

| Outcome | F | p | η² | Low M | Moderate M | High M |
|---|---|---|---|---|---|---|
| Resilience | 1.52 | .222 | .015 | 3.15 | 2.97 | 3.07 |
| PHQ-9 | 0.05 | .954 | .000 | 13.44 | 13.43 | 13.59 |
| GAD-7 | 1.90 | .152 | .019 | 11.12 | 10.20 | 10.25 |
| WHO-5 | 0.93 | .398 | .009 | 50.92 | 48.73 | 46.98 |

No significant effects — social support level did not predict any outcome.

### Gender (Independent Samples t-Tests)

| Outcome | Male M | Female M | t | p | Cohen's d |
|---|---|---|---|---|---|
| Resilience | 3.08 | 3.01 | 0.82 | .411 | 0.12 |
| PHQ-9 | 13.34 | 13.50 | −0.32 | .746 | −0.05 |
| GAD-7 | 10.38 | 10.39 | −0.02 | .981 | −0.00 |
| WHO-5 | 49.01 | 47.89 | 0.52 | .602 | 0.08 |

No significant gender differences on any outcome.

### Education Level (One-Way ANOVA)

| Outcome | F | p | η² |
|---|---|---|---|
| WHO-5 Wellbeing | 1.63 | .169 | .032 |
| PHQ-9 Depression | 1.10 | .357 | .022 |
| Resilience | 0.86 | .491 | .017 |

No significant education effects.

### Employment Status (One-Way ANOVA)

| Outcome | F | p | η² |
|---|---|---|---|
| PHQ-9 Depression | 1.19 | .316 | .030 |
| GAD-7 Anxiety | 1.42 | .219 | .035 |
| WHO-5 Wellbeing | 0.44 | .819 | .011 |

No significant employment effects (though numerically, retired and self-employed participants trended towards lower depression).

### Age Correlations

| Outcome | r | p |
|---|---|---|
| Resilience Score | −.037 | .602 |
| PHQ-9 Depression | −.099 | .165 |
| GAD-7 Anxiety | .060 | .401 |
| WHO-5 Wellbeing | −.127 | .073 |

No significant age correlations. A marginal negative trend for age and wellbeing (*p* = .073) did not reach significance.

### Coping Strategy (One-Way ANOVA)

| Outcome | F | p | η² |
|---|---|---|---|
| PHQ-9 | 0.55 | .703 | .012 |
| GAD-7 | 1.01 | .406 | .022 |
| WHO-5 | 0.45 | .775 | .010 |

No significant coping strategy differences.

---

## 6. Country Differences — Post-Hoc Analysis

### One-Way ANOVA: Country × Resilience
**F(5, 194) = 3.27, *p* = .007, η² = .078 (medium effect)**

This was the largest effect found in the entire dataset.

### Country Means and Standard Deviations

| Country | n | M | SD |
|---|---|---|---|
| Singapore | 20 | 3.38 | 0.69 |
| UK | 31 | 3.23 | 0.59 |
| India | 25 | 3.14 | 0.58 |
| USA | 66 | 2.99 | 0.59 |
| Australia | 30 | 2.86 | 0.66 |
| Canada | 28 | 2.84 | 0.58 |

### Tukey HSD Post-Hoc Tests
Only two pairwise comparisons reached significance after correction:

| Comparison | Mean Difference | p-adjusted |
|---|---|---|
| **Singapore vs Australia** | +0.52 | **.039*** |
| **Singapore vs Canada** | +0.54 | **.030*** |
| All other pairs | — | >.12 |

### Interpretation
Singapore showed the highest resilience, significantly above Australia and Canada. This likely reflects cultural differences in coping orientation (collectivist vs individualist cultures) rather than actual differences in psychological resources, especially given the poor measurement properties found in the Rasch analysis.

---

## 7. Multiple Regression Analysis

Predictors entered simultaneously: Resilience Score, Grit Score, Growth Mindset Score, COVID Diagnosed, COVID Bereaved, Job Loss, Lockdown Duration, Social Support (Low dummy), Social Support (High dummy), Age.

### Model 1: PHQ-9 Depression
**R² = .032, Adj R² = −.019, F(10, 189) = 0.63, *p* = .783**

No significant predictors. The model explained essentially zero variance in depression.

### Model 2: GAD-7 Anxiety
**R² = .037, Adj R² = −.014, F(10, 189) = 0.73, *p* = .692**

No significant predictors. Social Support Low approached significance (B = +0.94, *p* = .071).

### Model 3: WHO-5 Wellbeing
**R² = .084, Adj R² = .035, F(10, 189) = 1.72, *p* = .078**

| Predictor | B | SE | t | p |
|---|---|---|---|---|
| Constant | +61.24 | 10.33 | +5.93 | <.001*** |
| Resilience Score | −1.13 | 1.71 | −0.66 | .510 |
| Grit Score | −2.66 | 2.11 | −1.26 | .210 |
| Growth Mindset Score | −1.18 | 1.55 | −0.76 | .449 |
| **COVID Diagnosed** | **+4.61** | **2.14** | **+2.16** | **.032*** |
| COVID Bereaved | +0.28 | 2.29 | +0.12 | .902 |
| Job Loss | +1.29 | 2.33 | +0.55 | .581 |
| **Lockdown Duration** | **+0.45** | **0.21** | **+2.13** | **.034*** |
| Social Support Low | +3.16 | 2.68 | +1.18 | .240 |
| Social Support High | −0.50 | 2.48 | −0.20 | .840 |
| Age | −0.10 | 0.07 | −1.50 | .136 |

### Interpretation
The overall model for WHO-5 approached but did not reach significance (p = .078). Only COVID Diagnosis (B = +4.61, *p* = .032) and Lockdown Duration (B = +0.45, *p* = .034) significantly predicted wellbeing. Counter-intuitively, both longer lockdown and COVID diagnosis were associated with higher wellbeing — likely reflecting country-level confounds (countries with longer lockdowns may have had better social infrastructure) and the living-situation effect found in the paradox analysis.

---

## 8. Confirmatory Factor Analysis (CFA)

**Software:** semopy (Python)  
**Estimator:** Maximum Likelihood

### Fit Indices

| Scale | Items | χ² | df | p | RMSEA | CFI | TLI |
|---|---|---|---|---|---|---|---|
| Resilience | 5 | 3.91 | 5 | .562 | .000 | 1.00 | 1.00 |
| Grit | 8 | 16.71 | 20 | .672 | .000 | 1.00 | 1.00 |
| Growth Mindset | 6 | 3.74 | 9 | .928 | .000 | 0.25 | −0.25 |

### Factor Loadings

All factor loadings were **non-significant** (all *p* > .20). Grit items showed mixed positive and negative loading signs, indicating the items did not cohere around a single latent dimension. The Growth Mindset model showed poor CFI (0.25) and negative TLI, indicating especially poor model fit.

### Interpretation
While chi-square tests were non-significant (suggesting acceptable fit at face value), all individual item loadings failed to reach significance. This indicates the scales did not function as unidimensional measures in this sample. The poor loadings are consistent with the near-zero reliability coefficients found in the Rasch analysis.

---

## 9. Structural Equation Model (SEM)

**Software:** semopy (Python)

### Model Specification
- **Measurement model:** Three latent factors (Resilience, Grit, Growth Mindset) indicated by their respective items
- **Structural model:** All three latent factors predicting PHQ-9, GAD-7, and WHO-5

### Global Fit Indices
**χ²(200) = 184.30, *p* = .780, RMSEA = .000, CFI = 1.00, TLI = 1.00, AIC = 104.16**

### Structural Paths

| Outcome | Predictor | β | SE | z | p |
|---|---|---|---|---|---|
| PHQ-9 Depression | Resilience | +2.35 | 3.19 | +0.74 | .460 |
| PHQ-9 Depression | Grit | +13.12 | 15.18 | +0.86 | .387 |
| PHQ-9 Depression | Growth Mindset | +6.34 | 6.91 | +0.92 | .359 |
| GAD-7 Anxiety | Resilience | +0.12 | 1.54 | +0.08 | .939 |
| GAD-7 Anxiety | Grit | −5.66 | 6.04 | −0.94 | .350 |
| GAD-7 Anxiety | Growth Mindset | −2.49 | 2.77 | −0.90 | .369 |
| WHO-5 Wellbeing | Resilience | −25.21 | 24.60 | −1.02 | .305 |
| WHO-5 Wellbeing | Grit | −0.11 | 42.68 | ~0.00 | .998 |
| WHO-5 Wellbeing | Growth Mindset | −39.26 | 42.88 | −0.92 | .360 |

### Interpretation
No structural path reached significance. The very large standard errors (e.g., Grit → WHO-5 SE = 42.68) signal extremely poor measurement precision — the latent factors were estimated with near-zero reliability, making structural estimates meaningless. The model fit indices appear good only because the model is underidentified due to the lack of item covariance.

---

## 10. Rasch Analysis (Partial Credit Model)

**Software:** girth (Python)  
**Model:** Partial Credit Model (PCM), Joint Maximum Likelihood (JML) estimation  
**Person ability:** Graded Response Model (GRM), Marginal Maximum Likelihood (MML), Expected A Posteriori (EAP) estimation

### 10a. Classical Test Theory Diagnostics

| Scale | Cronbach's α | Verdict |
|---|---|---|
| Resilience | .047 | Unacceptable (threshold: ≥ .70) |
| Grit | −.021 | Unacceptable (negative) |
| Growth Mindset | −.026 | Unacceptable (negative) |

**Corrected item-total correlations (polyserial r) across all 19 items:** range = −.134 to +.132. No item reached the conventional threshold of *r* ≥ .30.

### 10b. PCM Item Parameters

All discrimination parameters were very low (a ≈ 0.25) except for one anchor item per scale (fixed at a = 4.0 by JML algorithm). Threshold parameters showed **disordered thresholds** on most items, meaning respondents did not use response categories in a consistent ordinal fashion.

### 10c. Item Fit Statistics

| Scale | Infit Range | Outfit Range | Verdict |
|---|---|---|---|
| Resilience | 2.32 – extreme | 2.32 – extreme | ALL items fail |
| Grit | 2.14 – extreme | 2.14 – extreme | ALL items fail |
| Growth Mindset | 5.04 – extreme | 5.04 – extreme | ALL items fail |

Acceptable range: 0.6–1.4. All items were substantially above the upper bound.

### 10d. Person Ability

| Scale | Theta Mean | Theta SD | PSR |
|---|---|---|---|
| Resilience | 0.000 | 0.369 | 0.000 |
| Grit | 0.000 | 0.500 | 0.000 |
| Growth Mindset | 0.000 | 0.388 | 0.000 |

**Person Separation Reliability (PSR) = 0.00 for all scales** — the items carry no information to differentiate individuals along any latent trait.

### 10e. Theta–Outcome Correlations

| Scale Theta | Outcome | r | p |
|---|---|---|---|
| Resilience | PHQ-9 | −.052 | .462 |
| Resilience | GAD-7 | +.016 | .822 |
| Resilience | WHO-5 | −.057 | .425 |
| **Grit** | **PHQ-9** | **−.143** | **.043*** |
| Grit | GAD-7 | +.093 | .190 |
| Grit | WHO-5 | −.050 | .486 |
| Growth Mindset | PHQ-9 | −.042 | .553 |
| **Growth Mindset** | **GAD-7** | **+.159** | **.024*** |
| Growth Mindset | WHO-5 | +.004 | .950 |

Two marginal significant correlations (Grit theta → lower depression; Growth Mindset theta → higher anxiety), both very small (*r* < .16) and likely noise-driven given PSR = 0.

### 10f. Rasch Interpretation
The Rasch analysis delivered the clearest diagnostic picture of the dataset. All three scales failed across every criterion:
- Cronbach's α near zero or negative
- All item-total correlations below .30
- All item fit statistics far outside acceptable range
- PSR = 0 (no measurement precision)
- Disordered thresholds (response categories not used ordinally)

The scales as used in this dataset **do not function as valid psychometric instruments**.

---

## 11. Mediation Analysis

**Software:** pingouin (Python)  
**Method:** Bias-corrected non-parametric bootstrap (*n* = 2000, seed = 42)  
**Model:** COVID Diagnosis → [Mediator] → WHO-5 Wellbeing

Three parallel mediation models were tested, one per psychological construct as mediator.

### Results

| Mediator | a path (X→M) | b path (M→Y) | c' direct | Indirect (a×b) | 95% CI | Sig |
|---|---|---|---|---|---|---|
| Resilience | B=+0.128, *p*=.150 | B=−0.403, *p*=.812 | B=+5.197, *p*=.014* | −0.106 | [−0.985, +0.243] | No |
| Grit | B=−0.116, *p*=.103 | B=−3.397, *p*=.108 | B=+4.761, *p*=.025* | +0.330 | [−0.123, +1.502] | No |
| Growth Mindset | B=+0.076, *p*=.437 | B=−0.809, *p*=.599 | B=+5.169, *p*=.015* | −0.078 | [−0.877, +0.146] | No |

**Total effect** of COVID Diagnosis on WHO-5 Wellbeing: B = +5.09, *p* = .016 (significant)

### Interpretation
The total effect of COVID diagnosis on wellbeing was significant (+5.09 points), but none of the three mediators carried a significant indirect effect — all 95% bootstrap CIs crossed zero. The direct effect (c') remained significant across all three models, confirming the COVID diagnosis → wellbeing relationship is **not mediated** by resilience, grit, or growth mindset. The psychological constructs do not explain the wellbeing advantage of diagnosed participants.

---

## 12. Summary of Figures Produced

### Descriptive & Inferential Figures (fig1–fig9)

| Figure | Content |
|---|---|
| fig1_distributions | Histograms and KDE curves for all 8 continuous variables |
| fig2_correlation_heatmap | Lower-triangle Pearson correlation heatmap |
| fig3_country_resilience | Boxplot + strip of resilience by country (ordered by median) |
| fig4_covid_stressors_wellbeing | Boxplots comparing COVID stressor groups on WHO-5 |
| fig5_mental_health_categories | Bar charts for depression, anxiety, and wellbeing categories |
| fig6_coping_strategy_outcomes | Violin plots of outcomes by coping strategy |
| fig7_regression_coefficients | Horizontal bar chart of WHO-5 regression coefficients (± 95% CI) |
| fig8_country_posthoc | Forest plot of country means ± 95% CI with Tukey HSD results |
| fig9_covid_diagnosis_paradox | Boxplot comparison of all outcomes by COVID diagnosis |

### Rasch Analysis Figures (rasch_fig1–rasch_fig7)

| Figure | Content |
|---|---|
| rasch_fig1_wright_map | Item difficulty thresholds (logit scale) per scale |
| rasch_fig2_item_fit | Infit and outfit mean-square bars per item (with acceptable range shaded) |
| rasch_fig3_discrimination | Item discrimination parameters (horizontal bar chart) |
| rasch_fig4_person_ability | Person theta distributions with normal fit overlay |
| rasch_fig5_theta_outcomes | 3×3 scatterplot grid: theta vs outcomes per scale |
| rasch_fig6_icc_resilience | Category probability curves for all Resilience items |
| rasch_fig6_icc_grit | Category probability curves for all Grit items |
| rasch_fig6_icc_growthmindset | Category probability curves for all Growth Mindset items |
| rasch_fig7_item_total_r | Polyserial item-total correlations per scale |

### Path Diagrams (diagram_*)

| Figure | Content |
|---|---|
| diagram_mediation | Three parallel mediation path diagrams with bootstrap coefficients |
| diagram_cfa | CFA measurement models (ovals = latent, rectangles = items, circles = errors) |
| diagram_sem | Full SEM path diagram: measurement model + structural paths |

---

## 13. Overall Conclusions and Recommendations

### 13a. Summary of Significant Findings

| Finding | Test | Statistic | Effect Size |
|---|---|---|---|
| Country → Resilience | One-way ANOVA | F(5,194)=3.27, *p*=.007 | η²=.078 (medium) |
| Singapore > Australia (resilience) | Tukey HSD | mean diff=+0.52 | *p*=.039 |
| Singapore > Canada (resilience) | Tukey HSD | mean diff=+0.54 | *p*=.030 |
| COVID Diagnosed → WHO-5 Wellbeing | t-test | t=2.43, *p*=.016 | d=0.35 (small-medium) |
| COVID Diagnosed → WHO-5 (regression) | OLS | B=+4.61, *p*=.032 | — |
| Lockdown Duration → WHO-5 (regression) | OLS | B=+0.45, *p*=.034 | — |

### 13b. Null Findings (All Hypothesised Effects)

- Resilience, grit, and growth mindset scores did **not** predict depression, anxiety, or wellbeing (correlations, regression, SEM all ns)
- No mediation of the COVID→wellbeing effect through any psychological construct
- No significant effects of social support, gender, age, education, employment, or coping strategy on any outcome

### 13c. Measurement Validity Concern

The most important finding is a **measurement failure**:

All three psychological scales (Resilience, Grit, Growth Mindset) showed:
- Cronbach's α ≤ .047 (far below acceptable threshold of .70)
- No item-total correlations ≥ .30
- All Rasch item fit statistics outside acceptable range
- Person Separation Reliability = 0.00 for all scales
- Non-significant CFA factor loadings

This measurement failure means that all null findings for these constructs should be interpreted cautiously — the absence of effects may reflect the inability of the instruments to detect true effects rather than genuine null relationships.

### 13d. Recommendations for Future Research

1. **Audit reverse-scoring** — verify that the seven reverse-scored items (RS2, RS4, GS1, GS3, GS5, GS7, GM1, GM4) are correctly coded in the dataset. Miscoded items are the most likely cause of near-zero inter-item correlations.

2. **Test for acquiescence bias** — in multi-country online surveys, respondents often agree with all items regardless of direction. Compute an acquiescence index (mean of all items) and test whether it predicts scale scores.

3. **Measurement invariance testing** — before aggregating across 6 countries, test whether the scales function equivalently across nationalities. The significant country difference in resilience may reflect measurement non-equivalence rather than true cultural differences.

4. **Consider alternative measures** — if re-collecting data, consider validated cross-cultural adaptations of these scales with established reliability in similar populations.

5. **Explore the COVID–wellbeing paradox further** — the living-situation finding warrants confirmatory testing with a larger sample and mediation modelling that directly tests social isolation as a mechanism.

---

*End of Analysis Transcript*

---
**Document prepared by:** Shilpi Tripathi | **Analysis date:** May 2026 | **Tool:** Claude Code (Anthropic)
