import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
import warnings
warnings.filterwarnings('ignore')

# ── Load & clean ──────────────────────────────────────────────────────────────
raw = pd.read_csv(
    r"c:\Users\tripa\OneDrive\Desktop\primary_school_mental_wellbeing_dataset.csv",
    header=1          # row-index 1 has the real column names
)

# Rename columns to shorter aliases
rename = {
    "Resilience EmotionalRegulation": "Res_EmotReg",
    "Resilience BounceBack":          "Res_Bounce",
    "Resilience Adaptability":        "Res_Adapt",
    "Resilience ProblemSolving":      "Res_ProbSolv",
    "Resilience Total":               "Resilience",
    "Grit ConsistencyOfInterest":     "Grit_Consist",
    "Grit PerseveranceOfEffort":      "Grit_Persev",
    "Grit LongTermGoals":             "Grit_LongTerm",
    "Grit Total":                     "Grit",
    "GrowthMindset BeliefInImprovement": "GM_Belief",
    "GrowthMindset EmbraceChallenges":   "GM_Embrace",
    "GrowthMindset LearnFromFailure":    "GM_Learn",
    "GrowthMindset EffortValue":         "GM_Effort",
    "GrowthMindset Total":               "GrowthMindset",
    "Creativity DivergentThinking":      "Cr_Diverg",
    "Creativity OpennessToExperience":   "Cr_Open",
    "Creativity ImaginativePlay":        "Cr_Imag",
    "Creativity CreativeConfidence":     "Cr_Conf",
    "Creativity Total":                  "Creativity",
    "Wellbeing LifeSatisfaction":        "WB_LifeSat",
    "Wellbeing AnxietyLevel":            "WB_Anxiety",
    "Wellbeing SelfEfficacy":            "WB_SelfEff",
    "Wellbeing SocialConnection":        "WB_Social",
    "Wellbeing Overall":                 "Wellbeing",
    "Teacher Support":                   "TeacherSupport",
    "Parental Involvement":              "ParentalInvolv",
    "Extracurricular Activities":        "Extracurricular",
    "Daily ScreenTime Hrs":              "ScreenTime",
    "Daily Sleep Hrs":                   "SleepHrs",
    "Academic Performance":              "AcadPerf",
    "SES Background":                    "SES",
    "Student ID":                        "StudentID",
}
df = raw.rename(columns=rename)

# Ordinal encodings
ses_order    = {"Low": 0, "Middle": 1, "High": 2}
support_order = {"Low": 0, "Moderate": 1, "High": 2}
df["SES_num"]          = df["SES"].map(ses_order)
df["TeacherSupport_num"] = df["TeacherSupport"].map(support_order)
df["ParentalInvolv_num"] = df["ParentalInvolv"].map(support_order)
extra_order = {"None": 0, "1 Activity": 1, "2 Activities": 2, "3+ Activities": 3}
df["Extra_num"] = df["Extracurricular"].map(extra_order)

numeric_scales = ["Resilience","Grit","GrowthMindset","Creativity","Wellbeing",
                  "AcadPerf","SleepHrs","ScreenTime"]
psycho_scales  = ["Resilience","Grit","GrowthMindset","Creativity"]

SEP = "=" * 70

# ── Helpers ───────────────────────────────────────────────────────────────────
def cohens_d(a, b):
    """Pooled-SD Cohen's d"""
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na-1)*a.std(ddof=1)**2 + (nb-1)*b.std(ddof=1)**2) / (na+nb-2))
    return (a.mean() - b.mean()) / pooled_std

def eta_sq(F, df_between, df_within):
    return (F * df_between) / (F * df_between + df_within)

def omega_sq(F, df_between, df_within, n):
    return (df_between*(F-1)) / (df_between*(F-1) + n)

def epsilon_sq(F, df_between, df_within):
    return (F - 1) / (F + (df_within + 1) / df_between) if F > 1 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
print(SEP)
print("1.  DATASET OVERVIEW")
print(SEP)
print(f"  N = {len(df)} students")
print(f"  Age  : {df['Age'].min()}–{df['Age'].max()} yrs  (M={df['Age'].mean():.2f}, SD={df['Age'].std():.2f})")
print(f"  Grades: {sorted(df['Grade'].unique())}")
print()
print("  Gender distribution:")
print(df["Gender"].value_counts().to_string(header=False))
print()
print("  Ethnicity distribution:")
print(df["Ethnicity"].value_counts().to_string(header=False))
print()
print("  SES distribution:")
print(df["SES"].value_counts().to_string(header=False))


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("2.  DESCRIPTIVE STATISTICS  (main scales)")
print(SEP)
desc = df[numeric_scales].describe().T[["mean","std","min","50%","max"]]
desc.columns = ["Mean","SD","Min","Median","Max"]
print(desc.round(3).to_string())


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("3.  NORMALITY  (Shapiro-Wilk, n=500)")
print(SEP)
for col in numeric_scales:
    stat, p = stats.shapiro(df[col].dropna())
    print(f"  {col:<18}  W={stat:.4f}  p={p:.4f}  {'NON-NORMAL *' if p<.05 else 'normal'}")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("4.  PEARSON CORRELATIONS  (with Wellbeing)")
print(SEP)
predictors = psycho_scales + ["AcadPerf","SleepHrs","ScreenTime",
                               "SES_num","TeacherSupport_num","ParentalInvolv_num","Extra_num"]
print(f"  {'Predictor':<24}  r        p       95% CI")
print(f"  {'-'*60}")
for pred in predictors:
    sub = df[["Wellbeing", pred]].dropna()
    r, p = stats.pearsonr(sub["Wellbeing"], sub[pred])
    n = len(sub)
    # Fisher-z CI
    z = np.arctanh(r)
    se = 1/np.sqrt(n-3)
    lo, hi = np.tanh(z - 1.96*se), np.tanh(z + 1.96*se)
    sig = "*" if p < .05 else " "
    print(f"  {pred:<24}  r={r:+.3f}  p={p:.4f}{sig}  [{lo:+.3f}, {hi:+.3f}]")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("5.  PEARSON CORRELATION MATRIX  (psycho-social scales)")
print(SEP)
mat_cols = psycho_scales + ["Wellbeing","AcadPerf"]
cm = df[mat_cols].corr().round(3)
print(cm.to_string())


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("6.  GROUP DIFFERENCES  (independent-samples t-tests + Cohen's d)")
print(SEP)

# 6a  Gender: Male vs Female (exclude non-binary due to small n)
male   = df[df["Gender"]=="Male"]["Wellbeing"].dropna()
female = df[df["Gender"]=="Female"]["Wellbeing"].dropna()
t, p   = stats.ttest_ind(male, female)
d      = cohens_d(male, female)
print(f"  Wellbeing by Gender (Male vs Female):")
print(f"    Male   M={male.mean():.3f} SD={male.std():.3f}  n={len(male)}")
print(f"    Female M={female.mean():.3f} SD={female.std():.3f}  n={len(female)}")
print(f"    t({len(male)+len(female)-2})={t:.3f}, p={p:.4f}  |  Cohen's d={d:.3f}")

print()
# 6b  SES: Low vs High
low_ses  = df[df["SES"]=="Low"]["Wellbeing"].dropna()
high_ses = df[df["SES"]=="High"]["Wellbeing"].dropna()
t2, p2   = stats.ttest_ind(low_ses, high_ses)
d2       = cohens_d(low_ses, high_ses)
print(f"  Wellbeing by SES (Low vs High):")
print(f"    Low  M={low_ses.mean():.3f} SD={low_ses.std():.3f}  n={len(low_ses)}")
print(f"    High M={high_ses.mean():.3f} SD={high_ses.std():.3f}  n={len(high_ses)}")
print(f"    t({len(low_ses)+len(high_ses)-2})={t2:.3f}, p={p2:.4f}  |  Cohen's d={d2:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("7.  ONE-WAY ANOVAs  (with eta2, omega2, epsilon2)")
print(SEP)

def run_anova(outcome, groupvar, label):
    groups = [g[outcome].dropna().values for _, g in df.groupby(groupvar)]
    F, p   = stats.f_oneway(*groups)
    k = len(groups)
    n_total = sum(len(g) for g in groups)
    df_b    = k - 1
    df_w    = n_total - k
    eta2    = eta_sq(F, df_b, df_w)
    ome2    = omega_sq(F, df_b, df_w, n_total)
    eps2    = epsilon_sq(F, df_b, df_w)
    sig     = "*" if p < .05 else ""
    print(f"  {label}")
    for name, g in df.groupby(groupvar):
        vals = g[outcome].dropna()
        print(f"    {str(name):<20} M={vals.mean():.3f}  SD={vals.std():.3f}  n={len(vals)}")
    print(f"    F({df_b},{df_w})={F:.3f}, p={p:.4f}{sig}  |  eta2={eta2:.3f}  omega2={ome2:.3f}  epsilon2={eps2:.3f}")
    print()

run_anova("Wellbeing", "Grade",         "Wellbeing by Grade")
run_anova("Wellbeing", "SES",           "Wellbeing by SES")
run_anova("Wellbeing", "Ethnicity",     "Wellbeing by Ethnicity")
run_anova("Wellbeing", "TeacherSupport","Wellbeing by Teacher Support")
run_anova("Wellbeing", "ParentalInvolv","Wellbeing by Parental Involvement")
run_anova("Wellbeing", "Extracurricular","Wellbeing by Extracurricular Activities")
run_anova("AcadPerf",  "SES",           "Academic Performance by SES")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("8.  MULTIPLE REGRESSION  predicting Wellbeing")
print(SEP)

reg_df = df[["Wellbeing","Resilience","Grit","GrowthMindset","Creativity",
             "AcadPerf","SleepHrs","ScreenTime",
             "SES_num","TeacherSupport_num","ParentalInvolv_num","Extra_num"]].dropna()

X = sm.add_constant(reg_df.drop(columns="Wellbeing"))
y = reg_df["Wellbeing"]
model = sm.OLS(y, X).fit()

print(f"  N={len(reg_df)}   R²={model.rsquared:.4f}   Adj-R²={model.rsquared_adj:.4f}")
print(f"  F({int(model.df_model)},{int(model.df_resid)})={model.fvalue:.3f}  p={model.f_pvalue:.4f}")
print()
print(f"  {'Predictor':<24}  β        SE       t        p       sig")
print(f"  {'-'*70}")
for name, coef, se, t_val, p_val in zip(
        model.params.index, model.params, model.bse, model.tvalues, model.pvalues):
    sig = "***" if p_val < .001 else ("**" if p_val < .01 else ("*" if p_val < .05 else ""))
    print(f"  {name:<24}  {coef:+.4f}  {se:.4f}  {t_val:+.4f}  {p_val:.4f}  {sig}")

# Standardised betas
X_z = reg_df.drop(columns="Wellbeing").apply(stats.zscore)
y_z = stats.zscore(reg_df["Wellbeing"])
X_z = sm.add_constant(X_z)
model_z = sm.OLS(y_z, X_z).fit()
print()
print(f"  Standardised β  (for relative importance):")
for name, b in model_z.params.items():
    if name != "const":
        print(f"    {name:<28}  β* = {b:+.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("9.  SLEEP & SCREEN TIME  (Spearman ρ — non-parametric)")
print(SEP)
for pred in ["SleepHrs","ScreenTime"]:
    rho, p = stats.spearmanr(df["Wellbeing"].dropna(), df[pred].dropna())
    print(f"  Wellbeing ~ {pred:<14}  ρ={rho:+.3f}  p={p:.4f}{'*' if p<.05 else ''}")

print()
print(f"  SleepHrs  M={df['SleepHrs'].mean():.2f} SD={df['SleepHrs'].std():.2f}  "
      f"range [{df['SleepHrs'].min()},{df['SleepHrs'].max()}]")
print(f"  ScreenTime M={df['ScreenTime'].mean():.2f} SD={df['ScreenTime'].std():.2f}  "
      f"range [{df['ScreenTime'].min()},{df['ScreenTime'].max()}]")


# ═══════════════════════════════════════════════════════════════════════════════
print()
print(SEP)
print("10. WELLBEING SUB-SCALE DESCRIPTIVES")
print(SEP)
wb_subs = ["WB_LifeSat","WB_Anxiety","WB_SelfEff","WB_Social"]
desc2 = df[wb_subs].describe().T[["mean","std","min","50%","max"]]
desc2.columns = ["Mean","SD","Min","Median","Max"]
print(desc2.round(3).to_string())


print()
print(SEP)
print("DONE")
print(SEP)
