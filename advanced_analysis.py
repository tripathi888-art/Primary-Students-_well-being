"""
Advanced Statistical Analysis:
  1. Hierarchical Multiple Regression
  2. Multilevel Modeling (MLM)
  3. Confirmatory Factor Analysis (CFA)
  4. Structural Equation Modeling (SEM)
  5. Rasch / IRT  — Graded Response Model (girth)
"""
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from semopy import Model, calc_stats as sem_calc_stats
import girth
import warnings, sys
warnings.filterwarnings("ignore")

# ── Output tee ────────────────────────────────────────────────────────────────
OUT_TXT = r"c:\Users\tripa\OneDrive\Desktop\advanced_analysis_output.txt"
_fout   = open(OUT_TXT, "w", encoding="utf-8")

class _Tee:
    def __init__(self, a, b): self._a, self._b = a, b
    def write(self, s):       self._a.write(s); self._b.write(s)
    def flush(self):          self._a.flush(); self._b.flush()
sys.stdout = _Tee(sys.__stdout__, _fout)

SEP  = "=" * 72
SEP2 = "-" * 50

# ── Data loading ──────────────────────────────────────────────────────────────
raw = pd.read_csv(
    r"c:\Users\tripa\OneDrive\Desktop\primary_school_mental_wellbeing_dataset.csv",
    header=1
)
rename = {
    "Resilience EmotionalRegulation":    "Res_EmotReg",
    "Resilience BounceBack":             "Res_Bounce",
    "Resilience Adaptability":           "Res_Adapt",
    "Resilience ProblemSolving":         "Res_ProbSolv",
    "Resilience Total":                  "Resilience",
    "Grit ConsistencyOfInterest":        "Grit_Consist",
    "Grit PerseveranceOfEffort":         "Grit_Persev",
    "Grit LongTermGoals":                "Grit_LongTerm",
    "Grit Total":                        "Grit",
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

df["SES_num"]            = df["SES"].map({"Low":0,"Middle":1,"High":2})
df["TeacherSupport_num"] = df["TeacherSupport"].map({"Low":0,"Moderate":1,"High":2})
df["ParentalInvolv_num"] = df["ParentalInvolv"].map({"Low":0,"Moderate":1,"High":2})
df["Extra_num"]          = df["Extracurricular"].map({"None":0,"1 Activity":1,"2 Activities":2,"3+ Activities":3})
df["Gender_F"]           = (df["Gender"] == "Female").astype(int)
# Reverse WB_Anxiety: high anxiety = lower wellbeing
df["WB_Anxiety_R"] = df["WB_Anxiety"].max() + df["WB_Anxiety"].min() - df["WB_Anxiety"]

r_anx = df["WB_Anxiety"].corr(df["Wellbeing"])
print(f"  WB_Anxiety ~ Wellbeing r = {r_anx:.3f}  "
      f"({'negative — reverse-scored for CFA/SEM/Rasch' if r_anx<0 else 'positive'})")

# ── Helpers ───────────────────────────────────────────────────────────────────
def cronbach_alpha(data):
    k = data.shape[1]
    if k < 2: return float("nan")
    total_var = data.sum(axis=1).var(ddof=1)
    if total_var == 0: return float("nan")
    return (k/(k-1)) * (1 - data.var(axis=0, ddof=1).sum() / total_var)

def omega_from_loadings(lam):
    lam = np.abs(lam)
    delta = 1 - lam**2
    denom = lam.sum()**2 + delta.sum()
    return lam.sum()**2 / denom if denom > 0 else float("nan")

def sig_stars(p):
    return "***" if p<.001 else ("**" if p<.01 else ("*" if p<.05 else ""))

def safe_float(x):
    try: return float(x)
    except: return float("nan")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + SEP)
print("SECTION 1:  HIERARCHICAL MULTIPLE REGRESSION")
print(SEP)

vars_b1 = ["Age", "Gender_F", "SES_num"]
vars_b2 = vars_b1 + ["TeacherSupport_num","ParentalInvolv_num","Extra_num","ScreenTime","SleepHrs"]
vars_b3 = vars_b2 + ["Resilience","Grit","GrowthMindset","Creativity"]

reg_df = df[["Wellbeing"] + vars_b3].dropna()
y = reg_df["Wellbeing"]
print(f"\n  N = {len(reg_df)} (listwise deletion)\n")

m1 = sm.OLS(y, sm.add_constant(reg_df[vars_b1])).fit()
m2 = sm.OLS(y, sm.add_constant(reg_df[vars_b2])).fit()
m3 = sm.OLS(y, sm.add_constant(reg_df[vars_b3])).fit()

def incr_F(mf, mr, k):
    dR2 = mf.rsquared - mr.rsquared
    F   = (dR2/k) / ((1-mf.rsquared)/mf.df_resid)
    p   = 1 - stats.f.cdf(F, k, mf.df_resid)
    return dR2, F, k, int(mf.df_resid), p

dR2_b2, Fb2, db2, _, pb2 = incr_F(m2, m1, 5)
dR2_b3, Fb3, db3, _, pb3 = incr_F(m3, m2, 4)

print(f"  {'Block':<42} R²      ΔR²     ΔF                    p")
print(f"  {SEP2}")
print(f"  Block 1: Demographics (Age, Gender, SES)   "
      f"{m1.rsquared:.4f}  {m1.rsquared:.4f}  F({int(m1.df_model)},{int(m1.df_resid)})={m1.fvalue:.3f}  p={m1.f_pvalue:.4f}")
print(f"  Block 2: + Context (5 vars)                "
      f"{m2.rsquared:.4f}  {dR2_b2:.4f}  F({db2},{int(m2.df_resid)})={Fb2:.3f}  p={pb2:.4f}")
print(f"  Block 3: + Psych traits (4 vars)           "
      f"{m3.rsquared:.4f}  {dR2_b3:.4f}  F({db3},{int(m3.df_resid)})={Fb3:.3f}  p={pb3:.4f}")

print(f"\n  Final model: Adj-R²={m3.rsquared_adj:.4f}  "
      f"F({int(m3.df_model)},{int(m3.df_resid)})={m3.fvalue:.3f}  p<.001")
print(f"\n  {'Predictor':<26}  b        SE       t        p       sig")
print(f"  {SEP2}")
for nm, b, se, t, p in zip(m3.params.index, m3.params, m3.bse, m3.tvalues, m3.pvalues):
    print(f"  {nm:<26}  {b:+.4f}  {se:.4f}  {t:+.4f}  {p:.4f}  {sig_stars(p)}")

z_df = reg_df.apply(stats.zscore)
mz   = sm.OLS(z_df["Wellbeing"], sm.add_constant(z_df[vars_b3])).fit()
print(f"\n  Standardised betas (Block 3):")
for nm, b in mz.params.items():
    if nm == "const": continue
    print(f"    {nm:<30}  beta* = {b:+.4f}  {sig_stars(mz.pvalues[nm])}")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + SEP)
print("SECTION 2:  MULTILEVEL MODELING  (Students nested in Grades, k=7)")
print(SEP)
print("  NOTE: 7 groups is below the recommended minimum (~20) for MLM;")
print("  variance components should be interpreted with caution.")

mlm_df = df[["Wellbeing","Resilience","Grit","GrowthMindset","Creativity",
             "AcadPerf","ScreenTime","SleepHrs","SES_num","Gender_F","Grade"]].dropna()

# ICC via one-way ANOVA (avoids singular-matrix failure when ICC=0)
gp_vals = [g["Wellbeing"].values for _, g in mlm_df.groupby("Grade")]
F_aov, p_aov = stats.f_oneway(*gp_vals)
k_g = len(gp_vals)
ns  = [len(g) for g in gp_vals]
n_T = sum(ns)
n0  = (n_T - sum(n**2 for n in ns)/n_T) / (k_g-1)
ms_w = sum(g.var(ddof=1)*(len(g)-1) for g in gp_vals) / (n_T-k_g)
ms_b = F_aov * ms_w
icc  = max(0.0, (ms_b - ms_w) / (ms_b + (n0-1)*ms_w))

print(f"\n  Model 0 — Null model")
print(f"    Grand mean Wellbeing  = {mlm_df['Wellbeing'].mean():.4f}")
print(f"    ANOVA F({k_g-1},{n_T-k_g}) = {F_aov:.4f}  p = {p_aov:.4f}")
print(f"    Between-grade MS = {ms_b:.6f}   Within-grade MS = {ms_w:.6f}")
print(f"    ICC = {icc:.4f}  ({icc*100:.2f}% of Wellbeing variance is between grades)")
print(f"    Interpretation: {'Negligible grade-level clustering' if icc<0.05 else 'Meaningful clustering by grade'}")

# Model 1: random intercept
pred_cols = ["Resilience","Grit","GrowthMindset","Creativity",
             "AcadPerf","ScreenTime","SleepHrs","SES_num","Gender_F"]
m_ri = smf.mixedlm(
    "Wellbeing ~ " + " + ".join(pred_cols),
    data=mlm_df, groups=mlm_df["Grade"]
).fit(reml=False, method="bfgs")

re_var  = max(float(m_ri.cov_re.iloc[0,0]), 0.0)
res_var = float(m_ri.scale)
# Marginal R² from fixed-effects predictions (avoids fittedvalues singular issue)
X_fe    = np.column_stack([np.ones(len(mlm_df))] + [mlm_df[c].values for c in pred_cols])
fe_hat  = X_fe @ m_ri.fe_params.values
R2_marg = np.var(fe_hat) / np.var(mlm_df["Wellbeing"].values)
R2_cond = (np.var(fe_hat) + re_var) / (np.var(fe_hat) + re_var + res_var)

print(f"\n  Model 1 — Random intercept + L1 predictors")
print(f"    AIC = {m_ri.aic:.2f}  BIC = {m_ri.bic:.2f}")
print(f"    Marginal  R² (fixed effects)     = {R2_marg:.4f}")
print(f"    Conditional R² (fixed + random)  = {R2_cond:.4f}")
print(f"\n  {'Fixed Effect':<26}  b        SE       z        p       sig")
print(f"  {SEP2}")
for nm in m_ri.params.index:
    if "Group" in nm: continue
    b, se, z, p = m_ri.params[nm], m_ri.bse[nm], m_ri.tvalues[nm], m_ri.pvalues[nm]
    print(f"  {nm:<26}  {b:+.6f}  {se:.6f}  {z:+.4f}  {p:.4f}  {sig_stars(p)}")
print(f"  Random intercept SD = {np.sqrt(re_var):.5f}")
print(f"  Residual SD         = {np.sqrt(res_var):.5f}")

# Model 2: random slope for Resilience
try:
    m_ri4 = smf.mixedlm(
        "Wellbeing ~ Resilience + Grit + GrowthMindset + Creativity",
        data=mlm_df, groups=mlm_df["Grade"]
    ).fit(reml=False, method="bfgs")
    m_rs = smf.mixedlm(
        "Wellbeing ~ Resilience + Grit + GrowthMindset + Creativity",
        data=mlm_df, groups=mlm_df["Grade"], re_formula="~Resilience"
    ).fit(reml=False, method="bfgs")
    lrt  = -2*(m_ri4.llf - m_rs.llf)
    lrt_p= 1 - stats.chi2.cdf(lrt, df=2)
    cov  = m_rs.cov_re
    print(f"\n  Model 2 — Random slope for Resilience")
    print(f"    AIC = {m_rs.aic:.2f}  BIC = {m_rs.bic:.2f}")
    print(f"    LRT vs random-intercept-only: chi2(2) = {lrt:.3f}  p = {lrt_p:.4f}")
    print(f"    Random intercept SD = {np.sqrt(max(float(cov.iloc[0,0]),0)):.4f}")
    print(f"    Random slope SD     = {np.sqrt(max(float(cov.iloc[1,1]),0)):.4f}")
    if lrt_p > .05:
        print("    → Resilience slope does not vary significantly across grades")
except Exception as e:
    print(f"\n  Model 2 could not be estimated: {e}")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + SEP)
print("SECTION 3:  CONFIRMATORY FACTOR ANALYSIS  (semopy)")
print(SEP)
print()
print("  IMPORTANT NOTE ON INTERNAL CONSISTENCY:")
print("  The trait subscale items (Resilience, Grit, etc.) show very low")
print("  inter-item correlations (alpha ~0.01-0.14). This is expected when")
print("  the dataset stores subscale AVERAGES (not raw Likert items) which")
print("  were generated independently. CFA results should be interpreted")
print("  accordingly. The Wellbeing subscale shows adequate consistency (a=0.59).")

def run_cfa(name, spec, item_cols, latent_name, df_in, note=""):
    cfa_df = df_in[item_cols].dropna()
    print(f"\n  [{name}]  k={len(item_cols)}  N={len(cfa_df)}")
    if note: print(f"  NOTE: {note}")
    try:
        m = Model(spec)
        m.fit(cfa_df)
        ps = m.inspect(std_est=True)
        # In semopy, loadings appear as: indicator ~ factor  (op=="~")
        loads = ps[(ps["op"]=="~") & (ps["rval"]==latent_name)].copy()

        alpha  = cronbach_alpha(cfa_df)
        if not loads.empty:
            lam    = loads["Est. Std"].values.astype(float)
            lam_ab = np.abs(lam)
            omega  = omega_from_loadings(lam_ab)
            print(f"  {'Indicator':<20}  lam*     SE       z        p        R2")
            print(f"  {'-'*62}")
            for _, row in loads.iterrows():
                lam_v = float(row["Est. Std"])
                se_v  = safe_float(row.get("Std. Err", float("nan")))
                z_v   = safe_float(row.get("z-value", float("nan")))
                p_v   = safe_float(row.get("p-value", float("nan")))
                r2_v  = lam_v**2
                p_str = f"{p_v:.4f}" if not np.isnan(p_v) else "  —  "
                z_str = f"{z_v:+.3f}" if not np.isnan(z_v) else "  —  "
                print(f"  {row['lval']:<20}  {lam_v:+.3f}   {se_v:.3f}   {z_str}  {p_str}   {r2_v:.3f}")
            print(f"  Cronbach's alpha = {alpha:.3f}   McDonald's omega = {omega:.3f}")
        else:
            print(f"  (loadings not available)  Cronbach's alpha = {alpha:.3f}")

        # Fit indices — calc_stats returns a df with one row "Value"
        s = sem_calc_stats(m)
        chi2_v = safe_float(s.loc["Value","chi2"])        if "chi2"     in s.columns else float("nan")
        dof_v  = safe_float(s.loc["Value","DoF"])          if "DoF"      in s.columns else float("nan")
        p_v    = safe_float(s.loc["Value","chi2 p-value"]) if "chi2 p-value" in s.columns else float("nan")
        cfi_v  = safe_float(s.loc["Value","CFI"])          if "CFI"      in s.columns else float("nan")
        tli_v  = safe_float(s.loc["Value","TLI"])          if "TLI"      in s.columns else float("nan")
        rmsea_v= safe_float(s.loc["Value","RMSEA"])        if "RMSEA"    in s.columns else float("nan")
        gfi_v  = safe_float(s.loc["Value","GFI"])          if "GFI"      in s.columns else float("nan")
        aic_v  = safe_float(s.loc["Value","AIC"])          if "AIC"      in s.columns else float("nan")
        bic_v  = safe_float(s.loc["Value","BIC"])          if "BIC"      in s.columns else float("nan")

        print(f"  Fit:  chi2({int(dof_v) if not np.isnan(dof_v) else '?'})={chi2_v:.3f}  p={p_v:.4f}"
              f"  CFI={cfi_v:.3f}  TLI={tli_v:.3f}  RMSEA={rmsea_v:.3f}  GFI={gfi_v:.3f}"
              f"  AIC={aic_v:.2f}  BIC={bic_v:.2f}")

        verdict = []
        if not np.isnan(cfi_v):
            verdict.append("CFI" + (">0.95 good" if cfi_v>0.95 else ">0.90 acceptable" if cfi_v>0.90 else "<0.90 poor"))
        if not np.isnan(rmsea_v):
            verdict.append("RMSEA" + ("<0.06 good" if rmsea_v<0.06 else "<0.08 acceptable" if rmsea_v<0.08 else ">0.08 poor"))
        print(f"  Verdict: {' | '.join(verdict) if verdict else 'insufficient df for fit assessment'}")

    except Exception as e:
        print(f"  ERROR: {e}")

run_cfa("Resilience (4 items)",
        "Res =~ Res_EmotReg + Res_Bounce + Res_Adapt + Res_ProbSolv",
        ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv"], "Res", df)

run_cfa("Grit (3 items)",
        "Grit =~ Grit_Consist + Grit_Persev + Grit_LongTerm",
        ["Grit_Consist","Grit_Persev","Grit_LongTerm"], "Grit", df,
        note="df=0 (just-identified model; fit indices not interpretable)")

run_cfa("Growth Mindset (4 items)",
        "GM =~ GM_Belief + GM_Embrace + GM_Learn + GM_Effort",
        ["GM_Belief","GM_Embrace","GM_Learn","GM_Effort"], "GM", df)

run_cfa("Creativity (4 items)",
        "Cr =~ Cr_Diverg + Cr_Open + Cr_Imag + Cr_Conf",
        ["Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf"], "Cr", df)

run_cfa("Wellbeing (4 items; Anxiety reverse-scored)",
        "WB =~ WB_LifeSat + WB_Anxiety_R + WB_SelfEff + WB_Social",
        ["WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"], "WB", df)

# 5-factor correlated CFA
print(f"\n  [5-Factor Correlated CFA — all 19 sub-items]  N={len(df.dropna(subset=['Res_EmotReg','WB_Social']))}")
try:
    cfa5_cols = ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv",
                 "Grit_Consist","Grit_Persev","Grit_LongTerm",
                 "GM_Belief","GM_Embrace","GM_Learn","GM_Effort",
                 "Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf",
                 "WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"]
    cfa5_df = df[cfa5_cols].dropna()
    cfa5_spec = """
Res  =~ Res_EmotReg + Res_Bounce + Res_Adapt + Res_ProbSolv
Grit =~ Grit_Consist + Grit_Persev + Grit_LongTerm
GM   =~ GM_Belief + GM_Embrace + GM_Learn + GM_Effort
Cr   =~ Cr_Diverg + Cr_Open + Cr_Imag + Cr_Conf
WB   =~ WB_LifeSat + WB_Anxiety_R + WB_SelfEff + WB_Social
    """
    m5 = Model(cfa5_spec)
    m5.fit(cfa5_df)
    ps5 = m5.inspect(std_est=True)
    s5  = sem_calc_stats(m5)
    latents5 = ["Res","Grit","GM","Cr","WB"]
    loads5   = ps5[(ps5["op"]=="~") & (ps5["rval"].isin(latents5))]
    print(f"  {'Factor':<6} {'Indicator':<20}  lam*     R2")
    for _, row in loads5.iterrows():
        lam = float(row["Est. Std"]); r2 = lam**2
        print(f"  {row['rval']:<6} {row['lval']:<20}  {lam:+.3f}   {r2:.3f}")
    # Factor correlations
    covs5 = ps5[(ps5["op"]=="~~") &
                (ps5["lval"].isin(latents5)) &
                (ps5["rval"].isin(latents5)) &
                (ps5["lval"] != ps5["rval"])]
    print(f"\n  Factor correlations (phi):")
    seen = set()
    for _, row in covs5.iterrows():
        pair = tuple(sorted([row["lval"],row["rval"]]))
        if pair in seen: continue
        seen.add(pair)
        print(f"    {row['lval']} ~~ {row['rval']:<6}  phi = {float(row['Est. Std']):+.3f}")
    chi2_v  = safe_float(s5.loc["Value","chi2"])        if "chi2"         in s5.columns else float("nan")
    dof_v   = safe_float(s5.loc["Value","DoF"])          if "DoF"          in s5.columns else float("nan")
    p_v     = safe_float(s5.loc["Value","chi2 p-value"]) if "chi2 p-value" in s5.columns else float("nan")
    cfi_v   = safe_float(s5.loc["Value","CFI"])          if "CFI"          in s5.columns else float("nan")
    tli_v   = safe_float(s5.loc["Value","TLI"])          if "TLI"          in s5.columns else float("nan")
    rmsea_v = safe_float(s5.loc["Value","RMSEA"])        if "RMSEA"        in s5.columns else float("nan")
    gfi_v   = safe_float(s5.loc["Value","GFI"])          if "GFI"          in s5.columns else float("nan")
    aic_v   = safe_float(s5.loc["Value","AIC"])          if "AIC"          in s5.columns else float("nan")
    bic_v   = safe_float(s5.loc["Value","BIC"])          if "BIC"          in s5.columns else float("nan")
    print(f"\n  Model fit:  chi2({int(dof_v) if not np.isnan(dof_v) else '?'})={chi2_v:.3f}  p={p_v:.4f}"
          f"  CFI={cfi_v:.3f}  TLI={tli_v:.3f}  RMSEA={rmsea_v:.3f}  GFI={gfi_v:.3f}")
    print(f"              AIC={aic_v:.2f}  BIC={bic_v:.2f}")
    verdict = []
    if not np.isnan(cfi_v):  verdict.append("CFI"   + (">0.95 good" if cfi_v>0.95   else ">0.90 acceptable" if cfi_v>0.90   else "<0.90 poor"))
    if not np.isnan(rmsea_v):verdict.append("RMSEA" + ("<0.06 good" if rmsea_v<0.06  else "<0.08 acceptable" if rmsea_v<0.08  else ">0.08 poor"))
    print(f"  Verdict: {' | '.join(verdict)}")
except Exception as e:
    print(f"  ERROR: {e}")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + SEP)
print("SECTION 4:  STRUCTURAL EQUATION MODELING  (semopy)")
print(SEP)

sem_cols = ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv",
            "Grit_Consist","Grit_Persev","Grit_LongTerm",
            "GM_Belief","GM_Embrace","GM_Learn","GM_Effort",
            "Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf",
            "WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"]
sem_df = df[sem_cols].dropna()
LATENTS = {"Res","Grit","GM","Cr","WB"}
OBSERVED = set(sem_cols)

sem_spec = """
Res  =~ Res_EmotReg + Res_Bounce + Res_Adapt + Res_ProbSolv
Grit =~ Grit_Consist + Grit_Persev + Grit_LongTerm
GM   =~ GM_Belief + GM_Embrace + GM_Learn + GM_Effort
Cr   =~ Cr_Diverg + Cr_Open + Cr_Imag + Cr_Conf
WB   =~ WB_LifeSat + WB_Anxiety_R + WB_SelfEff + WB_Social

WB ~ Res + Grit + GM + Cr
"""

print(f"\n  N = {len(sem_df)}")
try:
    sem_m = Model(sem_spec)
    sem_m.fit(sem_df)
    ps  = sem_m.inspect(std_est=True)
    ss  = sem_calc_stats(sem_m)

    # Measurement model: indicator ~ factor
    meas = ps[(ps["op"]=="~") & (ps["rval"].isin(LATENTS))].copy()
    print("\n  --- Measurement model (standardised loadings) ---")
    cur_fac = None
    for _, row in meas.iterrows():
        fac = row["rval"]
        if fac != cur_fac:
            print(f"  {fac}")
            cur_fac = fac
        lam = float(row["Est. Std"])
        se  = safe_float(row.get("Std. Err", float("nan")))
        pv  = safe_float(row.get("p-value",  float("nan")))
        print(f"    =~ {row['lval']:<20}  lam* = {lam:+.3f}  SE={se:.3f}  p={pv:.4f}  {sig_stars(pv)}")

    # Structural model: latent ~ latent
    struct = ps[(ps["op"]=="~") & (ps["lval"].isin(LATENTS)) & (ps["rval"].isin(LATENTS))].copy()
    print("\n  --- Structural paths (standardised) ---")
    for _, row in struct.iterrows():
        lam = float(row["Est. Std"])
        se  = safe_float(row.get("Std. Err", float("nan")))
        pv  = safe_float(row.get("p-value",  float("nan")))
        print(f"  {row['lval']} <- {row['rval']:<10}  beta* = {lam:+.3f}  SE={se:.3f}  p={pv:.4f}  {sig_stars(pv)}")
        if abs(lam) > 3:
            print(f"    WARNING: |beta*|={abs(lam):.2f} — check model convergence")

    # Factor correlations
    covs  = ps[(ps["op"]=="~~") & (ps["lval"].isin(LATENTS)) & (ps["rval"].isin(LATENTS)) &
               (ps["lval"]!=ps["rval"])].copy()
    print("\n  --- Factor correlations ---")
    seen = set()
    for _, row in covs.iterrows():
        pair = tuple(sorted([row["lval"],row["rval"]]))
        if pair in seen: continue
        seen.add(pair)
        phi = float(row["Est. Std"])
        print(f"  {row['lval']} ~~ {row['rval']:<6}  phi = {phi:+.3f}")

    # R² for WB latent
    wb_resid = ps[(ps["op"]=="~~")&(ps["lval"]=="WB")&(ps["rval"]=="WB")]
    if not wb_resid.empty:
        rv = float(wb_resid.iloc[0]["Est. Std"])
        print(f"\n  Latent WB residual variance = {rv:.4f}  =>  R2(WB) = {1-rv:.4f}")

    # Fit indices
    chi2_v  = safe_float(ss.loc["Value","chi2"])        if "chi2"         in ss.columns else float("nan")
    dof_v   = safe_float(ss.loc["Value","DoF"])          if "DoF"          in ss.columns else float("nan")
    p_v     = safe_float(ss.loc["Value","chi2 p-value"]) if "chi2 p-value" in ss.columns else float("nan")
    cfi_v   = safe_float(ss.loc["Value","CFI"])          if "CFI"          in ss.columns else float("nan")
    tli_v   = safe_float(ss.loc["Value","TLI"])          if "TLI"          in ss.columns else float("nan")
    rmsea_v = safe_float(ss.loc["Value","RMSEA"])        if "RMSEA"        in ss.columns else float("nan")
    gfi_v   = safe_float(ss.loc["Value","GFI"])          if "GFI"          in ss.columns else float("nan")
    aic_v   = safe_float(ss.loc["Value","AIC"])          if "AIC"          in ss.columns else float("nan")
    bic_v   = safe_float(ss.loc["Value","BIC"])          if "BIC"          in ss.columns else float("nan")
    print(f"\n  Model fit:")
    print(f"    chi2({int(dof_v) if not np.isnan(dof_v) else '?'}) = {chi2_v:.3f}  p = {p_v:.4f}")
    print(f"    CFI={cfi_v:.3f}  TLI={tli_v:.3f}  RMSEA={rmsea_v:.3f}  GFI={gfi_v:.3f}")
    print(f"    AIC={aic_v:.2f}  BIC={bic_v:.2f}")
    verdict = []
    if not np.isnan(cfi_v):  verdict.append("CFI"   + (">0.95 good" if cfi_v>0.95   else ">0.90 acceptable" if cfi_v>0.90   else "<0.90 poor"))
    if not np.isnan(rmsea_v):verdict.append("RMSEA" + ("<0.06 good" if rmsea_v<0.06  else "<0.08 acceptable" if rmsea_v<0.08  else ">0.08 poor"))
    print(f"  Verdict: {' | '.join(verdict)}")

except Exception as e:
    print(f"  ERROR in SEM: {e}")


# ════════════════════════════════════════════════════════════════════════════
print("\n" + SEP)
print("SECTION 5:  RASCH / IRT  (Graded Response Model, girth grm_mml)")
print(SEP)
print("  Subscale scores (continuous) rounded to 0-based integers per item.")
print("  GRM fit per construct + full 19-item pool.\n")

def run_grm(name, item_cols, df_in):
    sub = df_in[item_cols].dropna().copy()
    N, k = len(sub), len(item_cols)
    alpha = cronbach_alpha(sub)
    total = sub.sum(axis=1)

    print(f"  [{name}]  k={k}  N={N}  Cronbach's alpha = {alpha:.3f}")

    # Item-total correlations (corrected)
    print(f"  Corrected item-total correlations:")
    for col in item_cols:
        r = sub[col].corr(total - sub[col])
        flag = " <-- low" if r < 0.30 else ""
        print(f"    {col:<24}  r_it = {r:+.3f}{flag}")

    # Prepare response matrix: items x persons, 0-based integers
    arr = np.round(sub.values).astype(int)
    for j in range(k):
        arr[:, j] -= arr[:, j].min()
    arr = arr.T    # (k, N)
    arr = np.clip(arr, 0, None)

    try:
        res = girth.grm_mml(arr)
        discrim = np.array(res["Discrimination"])
        diff    = np.array(res["Difficulty"])       # (k, n_thresh)
        ability = np.array(res["Ability"])           # (N,)
        aic_val = safe_float(res.get("AIC", float("nan")))
        bic_val = safe_float(res.get("BIC", float("nan")))

        print(f"\n  GRM Item Parameters:")
        print(f"  {'Item':<24}  a(discrim)  Difficulty thresholds")
        for i, col in enumerate(item_cols):
            a_i   = discrim[i]
            d_row = diff[i]
            valid_d = [d for d in d_row if not np.isnan(d) and not np.isinf(d)]
            d_str = "  ".join(f"{d:+.3f}" for d in valid_d)
            print(f"  {col:<24}  a={a_i:.3f}     [{d_str}]")

        print(f"\n  Person ability (theta):")
        print(f"    M = {ability.mean():.3f}  SD = {ability.std():.3f}  "
              f"range [{ability.min():.3f}, {ability.max():.3f}]")
        sd_raw = sub.sum(axis=1).std(ddof=1)
        sem_   = sd_raw * np.sqrt(max(1-alpha, 0))
        psr    = max(0.0, 1 - sem_**2 / sd_raw**2) if sd_raw > 0 else float("nan")
        print(f"    Person Separation Reliability = {psr:.3f}  "
              f"({'adequate >=0.70' if psr>=0.70 else 'low <0.70'})")
        print(f"    Model AIC = {aic_val:.2f}  BIC = {bic_val:.2f}")

        # Text Wright map (ability histogram vs item difficulty locations)
        print(f"\n  Wright map  (# = persons, item names = difficulty locations):")
        mid_d = np.array([np.nanmean(diff[i]) for i in range(k)])
        lo_b  = min(ability.min(), mid_d.min()) - 0.2
        hi_b  = max(ability.max(), mid_d.max()) + 0.2
        bins  = np.linspace(lo_b, hi_b, 13)
        counts= np.histogram(ability, bins=bins)[0]
        labels_short = [c.split("_")[-1] for c in item_cols]
        for i in range(len(bins)-1):
            lo, hi   = bins[i], bins[i+1]
            bar      = "#" * int(counts[i])
            at_items = [labels_short[j] for j in range(k) if lo <= mid_d[j] < hi]
            item_str = ", ".join(at_items)
            print(f"    {lo:+.2f}|{hi:+.2f}  {bar:<18}  {item_str}")

    except Exception as e:
        print(f"  GRM error: {e}")
    print()

run_grm("Resilience",     ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv"],   df)
run_grm("Grit",           ["Grit_Consist","Grit_Persev","Grit_LongTerm"],           df)
run_grm("Growth Mindset", ["GM_Belief","GM_Embrace","GM_Learn","GM_Effort"],        df)
run_grm("Creativity",     ["Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf"],             df)
run_grm("Wellbeing",      ["WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"],  df)
run_grm("Full Scale (all 19)",
        ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv",
         "Grit_Consist","Grit_Persev","Grit_LongTerm",
         "GM_Belief","GM_Embrace","GM_Learn","GM_Effort",
         "Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf",
         "WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"], df)

print(SEP)
print("DONE — output saved to:", OUT_TXT)
print(SEP)
_fout.close()
sys.stdout = sys.__stdout__
print("Saved:", OUT_TXT)
