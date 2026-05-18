"""
Advanced Analysis Visualizations
Covers: Hierarchical Regression, MLM, CFA, SEM, Rasch/GRM
"""
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from semopy import Model, calc_stats as sem_calc_stats
import girth
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", font_scale=1.0)
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#4C72B0","#DD8452","#55A868","#C44E52","#8172B2","#8C8C8C"
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]

OUT = r"c:\Users\tripa\OneDrive\Desktop\wellbeing_figures_advanced"
os.makedirs(OUT, exist_ok=True)

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {OUT}/{name}.png")

# ── Data ──────────────────────────────────────────────────────────────────────
raw = pd.read_csv(
    r"c:\Users\tripa\OneDrive\Desktop\primary_school_mental_wellbeing_dataset.csv", header=1)
rename = {
    "Resilience EmotionalRegulation":"Res_EmotReg","Resilience BounceBack":"Res_Bounce",
    "Resilience Adaptability":"Res_Adapt","Resilience ProblemSolving":"Res_ProbSolv",
    "Resilience Total":"Resilience","Grit ConsistencyOfInterest":"Grit_Consist",
    "Grit PerseveranceOfEffort":"Grit_Persev","Grit LongTermGoals":"Grit_LongTerm",
    "Grit Total":"Grit","GrowthMindset BeliefInImprovement":"GM_Belief",
    "GrowthMindset EmbraceChallenges":"GM_Embrace","GrowthMindset LearnFromFailure":"GM_Learn",
    "GrowthMindset EffortValue":"GM_Effort","GrowthMindset Total":"GrowthMindset",
    "Creativity DivergentThinking":"Cr_Diverg","Creativity OpennessToExperience":"Cr_Open",
    "Creativity ImaginativePlay":"Cr_Imag","Creativity CreativeConfidence":"Cr_Conf",
    "Creativity Total":"Creativity","Wellbeing LifeSatisfaction":"WB_LifeSat",
    "Wellbeing AnxietyLevel":"WB_Anxiety","Wellbeing SelfEfficacy":"WB_SelfEff",
    "Wellbeing SocialConnection":"WB_Social","Wellbeing Overall":"Wellbeing",
    "Teacher Support":"TeacherSupport","Parental Involvement":"ParentalInvolv",
    "Extracurricular Activities":"Extracurricular","Daily ScreenTime Hrs":"ScreenTime",
    "Daily Sleep Hrs":"SleepHrs","Academic Performance":"AcadPerf",
    "SES Background":"SES","Student ID":"StudentID",
}
df = raw.rename(columns=rename)
df["SES_num"]            = df["SES"].map({"Low":0,"Middle":1,"High":2})
df["TeacherSupport_num"] = df["TeacherSupport"].map({"Low":0,"Moderate":1,"High":2})
df["ParentalInvolv_num"] = df["ParentalInvolv"].map({"Low":0,"Moderate":1,"High":2})
df["Extra_num"]          = df["Extracurricular"].map({"None":0,"1 Activity":1,"2 Activities":2,"3+ Activities":3})
df["Gender_F"]           = (df["Gender"]=="Female").astype(int)
df["WB_Anxiety_R"]       = df["WB_Anxiety"].max() + df["WB_Anxiety"].min() - df["WB_Anxiety"]

# ── Re-fit models ─────────────────────────────────────────────────────────────
vars_b1 = ["Age","Gender_F","SES_num"]
vars_b2 = vars_b1 + ["TeacherSupport_num","ParentalInvolv_num","Extra_num","ScreenTime","SleepHrs"]
vars_b3 = vars_b2 + ["Resilience","Grit","GrowthMindset","Creativity"]
reg_df  = df[["Wellbeing"]+vars_b3].dropna()
y       = reg_df["Wellbeing"]
m1 = sm.OLS(y, sm.add_constant(reg_df[vars_b1])).fit()
m2 = sm.OLS(y, sm.add_constant(reg_df[vars_b2])).fit()
m3 = sm.OLS(y, sm.add_constant(reg_df[vars_b3])).fit()
mz = sm.OLS(stats.zscore(y), sm.add_constant(reg_df[vars_b3].apply(stats.zscore))).fit()

mlm_df  = df[["Wellbeing","Resilience","Grit","GrowthMindset","Creativity",
              "AcadPerf","ScreenTime","SleepHrs","SES_num","Gender_F","Grade"]].dropna()
pred_cols = ["Resilience","Grit","GrowthMindset","Creativity",
             "AcadPerf","ScreenTime","SleepHrs","SES_num","Gender_F"]
m_ri = smf.mixedlm("Wellbeing ~ "+" + ".join(pred_cols),
                    data=mlm_df, groups=mlm_df["Grade"]).fit(reml=False, method="bfgs")

# Wellbeing CFA
wb_cols  = ["WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"]
wb_cfa_df = df[wb_cols].dropna()
wb_cfa_m  = Model("WB =~ WB_LifeSat + WB_Anxiety_R + WB_SelfEff + WB_Social")
wb_cfa_m.fit(wb_cfa_df)
wb_params = wb_cfa_m.inspect(std_est=True)
wb_loads  = wb_params[(wb_params["op"]=="~") & (wb_params["rval"]=="WB")]

def cronbach(data):
    k = data.shape[1]
    if k<2: return float("nan")
    tv = data.sum(axis=1).var(ddof=1)
    return (k/(k-1))*(1-data.var(axis=0,ddof=1).sum()/tv) if tv>0 else float("nan")

def grm_cat_probs(theta, a, thresholds):
    """GRM category probabilities."""
    valid_b = [b for b in thresholds if not np.isnan(b) and not np.isinf(b) and abs(b)<10]
    K = len(valid_b)
    cum = np.zeros((len(theta), K))
    for k, b in enumerate(valid_b):
        cum[:, k] = 1/(1+np.exp(-a*(theta-b)))
    cat = np.zeros((len(theta), K+1))
    cat[:, 0] = 1 - cum[:, 0]
    for k in range(1, K):
        cat[:, k] = cum[:, k-1] - cum[:, k]
    cat[:, K] = cum[:, K-1]
    return cat

def grm_item_info(theta, a, thresholds):
    """GRM item information function."""
    valid_b = [b for b in thresholds if not np.isnan(b) and not np.isinf(b) and abs(b)<10]
    K = len(valid_b)
    cum = np.zeros((len(theta), K))
    for k, b in enumerate(valid_b):
        cum[:, k] = 1/(1+np.exp(-a*(theta-b)))
    return a**2 * np.sum(cum*(1-cum), axis=1)

# GRM fit for Wellbeing
wb_int   = np.round(df[wb_cols].dropna().values).astype(int)
wb_arr   = wb_int - wb_int.min(axis=0)
wb_arr   = np.clip(wb_arr, 0, None).T
wb_grm   = girth.grm_mml(wb_arr)
wb_a     = np.array(wb_grm["Discrimination"])
wb_d     = np.array(wb_grm["Difficulty"])
wb_theta = np.array(wb_grm["Ability"])

# Full-scale GRM
all_items = ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv",
             "Grit_Consist","Grit_Persev","Grit_LongTerm",
             "GM_Belief","GM_Embrace","GM_Learn","GM_Effort",
             "Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf",
             "WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"]
full_sub  = df[all_items].dropna()
full_int  = np.round(full_sub.values).astype(int)
full_arr  = full_int - full_int.min(axis=0)
full_arr  = np.clip(full_arr, 0, None).T
full_grm  = girth.grm_mml(full_arr)
full_a    = np.array(full_grm["Discrimination"])
full_d    = np.array(full_grm["Difficulty"])
full_theta= np.array(full_grm["Ability"])

# Per-scale GRM
scales_grm = {}
scale_items = {
    "Resilience":["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv"],
    "Grit":["Grit_Consist","Grit_Persev","Grit_LongTerm"],
    "GrowthMindset":["GM_Belief","GM_Embrace","GM_Learn","GM_Effort"],
    "Creativity":["Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf"],
    "Wellbeing":wb_cols,
}
for sname, scols in scale_items.items():
    sub = df[scols].dropna()
    arr = np.clip(np.round(sub.values).astype(int) - np.round(sub.values).astype(int).min(axis=0), 0, None).T
    res = girth.grm_mml(arr)
    scales_grm[sname] = {
        "a": np.array(res["Discrimination"]),
        "d": np.array(res["Difficulty"]),
        "theta": np.array(res["Ability"]),
        "alpha": cronbach(sub),
        "items": scols,
    }

print("Models fitted. Generating figures...")

# ══════════════════════════════════════════════════════════════════════════════
# A1 — Hierarchical R² progression
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig A1 · Hierarchical Regression — R² Progression", fontsize=13, fontweight="bold")

# Left: stacked bar
blocks  = ["Block 1\nDemographics", "Block 2\n+Context", "Block 3\n+Psych traits"]
r2s     = [m1.rsquared, m2.rsquared, m3.rsquared]
delta   = [m1.rsquared, m2.rsquared-m1.rsquared, m3.rsquared-m2.rsquared]
colors  = [RED, ORANGE, BLUE]
bottoms = [0, delta[0], delta[0]+delta[1]]
for i, (d, c, bot, lab) in enumerate(zip(delta, colors, bottoms,
    ["Baseline R²", "ΔR² Context", "ΔR² Traits"])):
    axes[0].bar(blocks, [0,0,0], bottom=[0,0,0], color=c, label=lab)  # legend only
    axes[0].bar([blocks[i]], [d], bottom=[bot], color=c, width=0.5, edgecolor="white")
    axes[0].text(i, bot+d/2, f"{d:.4f}", ha="center", va="center",
                 fontsize=11, fontweight="bold", color="white" if d>0.01 else "black")
for i, r2 in enumerate(r2s):
    axes[0].text(i, r2+0.01, f"R²={r2:.3f}", ha="center", fontsize=10, color="black")
axes[0].set_ylim(0, 0.75)
axes[0].set_ylabel("Cumulative R²")
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_title("R² by Block")
axes[0].axhline(0.60, ls="--", color="grey", lw=1, label="0.60")

# Right: ΔF significance
df_info = [(3, int(m1.df_resid), m1.fvalue, m1.f_pvalue),
           (5, int(m2.df_resid), (m2.rsquared-m1.rsquared)/5/((1-m2.rsquared)/m2.df_resid),
            1-stats.f.cdf((m2.rsquared-m1.rsquared)/5/((1-m2.rsquared)/m2.df_resid),5,m2.df_resid)),
           (4, int(m3.df_resid), (m3.rsquared-m2.rsquared)/4/((1-m3.rsquared)/m3.df_resid),
            1-stats.f.cdf((m3.rsquared-m2.rsquared)/4/((1-m3.rsquared)/m3.df_resid),4,m3.df_resid))]

y_pos  = [2, 1, 0]
labels = ["Block 1: Demographics\n(Age, Gender, SES)", "Block 2: + Context\n(Support, Screen, Sleep, etc.)",
          "Block 3: + Psych Traits\n(Res, Grit, GM, Creativity)"]
dR2s   = [delta[0], delta[1], delta[2]]
fvals  = [df_info[i][2] for i in range(3)]
pvals  = [df_info[i][3] for i in range(3)]

bar_cols = [GREEN if p<.05 else RED for p in pvals]
bars = axes[1].barh(y_pos, dR2s, color=bar_cols, alpha=0.8, height=0.5)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(labels, fontsize=9)
axes[1].set_xlabel("Delta R²")
axes[1].set_title("Incremental R² per Block")
for i, (bar, f, p, dr) in enumerate(zip(bars, fvals, pvals, dR2s)):
    sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"
    axes[1].text(dr+0.003, y_pos[i], f"ΔF={f:.1f}  {sig}", va="center", fontsize=9)
axes[1].set_xlim(0, 0.75)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=GREEN, label="p < .05"), Patch(color=RED, label="p ≥ .05")],
               loc="lower right")

save(fig, "A1_regression_r2_progression")


# ══════════════════════════════════════════════════════════════════════════════
# A2 — Forest plot: standardised betas + 95% CIs
# ══════════════════════════════════════════════════════════════════════════════
ci = m3.conf_int()
betas_std  = mz.params.drop("const")
pvals_std  = mz.pvalues.drop("const")
labels_nice = {
    "Age":"Age","Gender_F":"Gender (F)","SES_num":"SES",
    "TeacherSupport_num":"Teacher Support","ParentalInvolv_num":"Parental Involvement",
    "Extra_num":"Extracurricular","ScreenTime":"Screen Time","SleepHrs":"Sleep Hours",
    "Resilience":"Resilience","Grit":"Grit","GrowthMindset":"Growth Mindset","Creativity":"Creativity"
}
order = list(reversed(list(betas_std.index)))
betas_ord = betas_std[order]
pvals_ord = pvals_std[order]

# 95% CIs from standardised model
ci_std = mz.conf_int().drop("const")
ci_lo  = ci_std.loc[order, 0].values
ci_hi  = ci_std.loc[order, 1].values

fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("Fig A2 · Block 3 Standardised Betas with 95% CI", fontsize=13, fontweight="bold")
y_pos = np.arange(len(order))
colors_b = [BLUE if p<.05 else GREY for p in pvals_ord.values]
ax.barh(y_pos, betas_ord.values, color=colors_b, alpha=0.7, height=0.5)
ax.errorbar(betas_ord.values, y_pos,
            xerr=[betas_ord.values-ci_lo, ci_hi-betas_ord.values],
            fmt="none", color="black", capsize=4, lw=1.5)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([labels_nice.get(n, n) for n in order], fontsize=10)
ax.set_xlabel("Standardised Beta (beta*)", fontsize=11)
# Annotations
for i, (b, p) in enumerate(zip(betas_ord.values, pvals_ord.values)):
    sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
    ax.text(b+0.01 if b>=0 else b-0.01, i, f"{b:+.3f}{sig}",
            va="center", ha="left" if b>=0 else "right", fontsize=9)
ax.axvspan(0.3, 0.5, alpha=0.06, color="blue", label="Large effect")
ax.axvspan(0.1, 0.3, alpha=0.04, color="blue", label="Medium effect")
ax.legend(handles=[Patch(color=BLUE, alpha=0.7, label="p < .05"),
                   Patch(color=GREY, alpha=0.7, label="ns"),
                   Patch(color="blue", alpha=0.1, label="Large (>0.3)"),
                   Patch(color="blue", alpha=0.06, label="Medium (0.1-0.3)")],
          fontsize=9, loc="lower right")
ax.set_title(f"N={len(reg_df)},  R²={m3.rsquared:.3f},  Adj-R²={m3.rsquared_adj:.3f}")

save(fig, "A2_regression_forest_plot")


# ══════════════════════════════════════════════════════════════════════════════
# B1 — MLM variance decomposition
# ══════════════════════════════════════════════════════════════════════════════
gp_vals = [g["Wellbeing"].values for _, g in mlm_df.groupby("Grade")]
F_aov, _ = stats.f_oneway(*gp_vals)
ns  = [len(g) for g in gp_vals]
n_T = sum(ns)
k_g = len(gp_vals)
n0  = (n_T - sum(n**2 for n in ns)/n_T)/(k_g-1)
ms_w = sum(g.var(ddof=1)*(len(g)-1) for g in gp_vals)/(n_T-k_g)
ms_b = F_aov*ms_w
icc  = max(0.0,(ms_b-ms_w)/(ms_b+(n0-1)*ms_w))

re_var  = max(float(m_ri.cov_re.iloc[0,0]), 0.0)
res_var = float(m_ri.scale)
X_fe    = np.column_stack([np.ones(len(mlm_df))]+[mlm_df[c].values for c in pred_cols])
fe_hat  = X_fe @ m_ri.fe_params.values
fe_var  = np.var(fe_hat)
R2_marg = fe_var / np.var(mlm_df["Wellbeing"].values)
R2_cond = (fe_var+re_var)/(fe_var+re_var+res_var)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Fig B1 · MLM Variance Decomposition & ICC", fontsize=13, fontweight="bold")

# Donut: ICC
labels_donut  = [f"Between-grade\n({icc*100:.2f}%)", f"Within-grade\n({(1-icc)*100:.2f}%)"]
sizes_donut   = [icc, 1-icc]
axes[0].pie(sizes_donut, labels=labels_donut, colors=[ORANGE, BLUE],
            autopct="%.2f%%", startangle=90, pctdistance=0.6,
            wedgeprops=dict(width=0.5, edgecolor="white"))
axes[0].set_title(f"ICC = {icc:.4f}\n(Negligible grade clustering)", fontsize=11)

# Bar: variance partition from Model 1
parts  = [fe_var, re_var, res_var]
labels3= ["Fixed effects\n(predictors)", "Random intercept\n(grades)", "Residual"]
cols3  = [BLUE, ORANGE, GREY]
total  = fe_var + re_var + res_var
axes[1].bar(labels3, [p/total*100 for p in parts], color=cols3, edgecolor="white", width=0.5)
axes[1].set_ylabel("% of Total Variance")
axes[1].set_title("Variance Partition (Model 1)")
for i, (p, l) in enumerate(zip(parts, labels3)):
    axes[1].text(i, p/total*100+0.5, f"{p/total*100:.1f}%", ha="center", fontsize=10)

# R²: marginal vs conditional
axes[2].bar(["Marginal R²\n(Fixed effects)", "Conditional R²\n(Fixed+Random)"],
            [R2_marg, R2_cond], color=[BLUE, GREEN], width=0.4, edgecolor="white")
axes[2].set_ylim(0, 0.75)
axes[2].set_ylabel("R²")
axes[2].set_title("R² — MLM Model 1")
for i, r in enumerate([R2_marg, R2_cond]):
    axes[2].text(i, r+0.01, f"{r:.4f}", ha="center", fontsize=12, fontweight="bold")
axes[2].axhline(m3.rsquared, color=RED, ls="--", lw=1.5, label=f"OLS R²={m3.rsquared:.3f}")
axes[2].legend(fontsize=9)

save(fig, "B1_mlm_variance_decomposition")


# ══════════════════════════════════════════════════════════════════════════════
# B2 — Grade-level wellbeing means (caterpillar)
# ══════════════════════════════════════════════════════════════════════════════
grade_stats = mlm_df.groupby("Grade")["Wellbeing"].agg(["mean","sem","count"]).reset_index()
grade_stats = grade_stats.sort_values("mean")
grand_mean  = mlm_df["Wellbeing"].mean()

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle("Fig B2 · Grade-Level Wellbeing Means (95% CI)", fontsize=13, fontweight="bold")
y = np.arange(len(grade_stats))
ax.barh(y, grade_stats["mean"]-grand_mean, left=grand_mean, color=BLUE, alpha=0.6, height=0.5)
ax.errorbar(grade_stats["mean"], y,
            xerr=1.96*grade_stats["sem"], fmt="o", color="black", capsize=5, ms=6)
ax.axvline(grand_mean, color=RED, lw=2, ls="--", label=f"Grand mean = {grand_mean:.3f}")
ax.set_yticks(y)
ax.set_yticklabels(grade_stats["Grade"], fontsize=11)
ax.set_xlabel("Mean Wellbeing", fontsize=11)
ax.set_title(f"ICC = {icc:.4f} — differences are negligible")
ax.legend(fontsize=10)
for i, row in enumerate(grade_stats.itertuples()):
    ax.text(row.mean+0.001, i, f"n={row.count}", va="center", fontsize=9, color=GREY)

save(fig, "B2_mlm_grade_means")


# ══════════════════════════════════════════════════════════════════════════════
# B3 — Coefficient comparison: OLS Block3 vs MLM Model1
# ══════════════════════════════════════════════════════════════════════════════
shared_preds = ["Resilience","Grit","GrowthMindset","Creativity","AcadPerf","ScreenTime","SleepHrs","SES_num","Gender_F"]
ols_b  = {k: m3.params.get(k, np.nan)       for k in shared_preds}
ols_lo = {k: m3.conf_int().loc[k,0]         for k in shared_preds if k in m3.params}
ols_hi = {k: m3.conf_int().loc[k,1]         for k in shared_preds if k in m3.params}
mlm_b  = {k: m_ri.params.get(k, np.nan)     for k in shared_preds}
mlm_se = {k: m_ri.bse.get(k, np.nan)        for k in shared_preds}

nice = {"Resilience":"Resilience","Grit":"Grit","GrowthMindset":"Growth Mindset",
        "Creativity":"Creativity","AcadPerf":"Acad. Performance",
        "ScreenTime":"Screen Time","SleepHrs":"Sleep Hours",
        "SES_num":"SES","Gender_F":"Gender (F)"}

fig, ax = plt.subplots(figsize=(11, 7))
fig.suptitle("Fig B3 · Coefficient Comparison: OLS vs MLM", fontsize=13, fontweight="bold")
y = np.arange(len(shared_preds))
ols_vals = [ols_b[k] for k in shared_preds]
mlm_vals = [mlm_b[k] for k in shared_preds]
ols_lo_v = [ols_lo.get(k, np.nan) for k in shared_preds]
ols_hi_v = [ols_hi.get(k, np.nan) for k in shared_preds]
mlm_se_v = [mlm_se.get(k, np.nan) for k in shared_preds]

ax.barh(y+0.18, ols_vals, height=0.35, color=BLUE, alpha=0.75, label="OLS Block 3")
ax.barh(y-0.18, mlm_vals, height=0.35, color=ORANGE, alpha=0.75, label="MLM Model 1")
ax.errorbar(ols_vals, y+0.18, xerr=[np.array(ols_vals)-np.array(ols_lo_v),
             np.array(ols_hi_v)-np.array(ols_vals)], fmt="none", color="navy", capsize=3, lw=1.2)
ax.errorbar(mlm_vals, y-0.18, xerr=1.96*np.array(mlm_se_v),
            fmt="none", color="darkorange", capsize=3, lw=1.2)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(y)
ax.set_yticklabels([nice[k] for k in shared_preds], fontsize=10)
ax.set_xlabel("Unstandardised coefficient (b)", fontsize=11)
ax.legend(fontsize=10)
ax.set_title("Estimates are nearly identical — grade clustering adds no information")

save(fig, "B3_mlm_ols_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# C1 — CFA reliability comparison (alpha, omega)
# ══════════════════════════════════════════════════════════════════════════════
scale_items_cfa = {
    "Resilience":["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv"],
    "Grit":["Grit_Consist","Grit_Persev","Grit_LongTerm"],
    "Growth Mindset":["GM_Belief","GM_Embrace","GM_Learn","GM_Effort"],
    "Creativity":["Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf"],
    "Wellbeing":["WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"],
}
cfa_specs = {
    "Resilience": ("Res =~ Res_EmotReg + Res_Bounce + Res_Adapt + Res_ProbSolv","Res"),
    "Grit":       ("Grit =~ Grit_Consist + Grit_Persev + Grit_LongTerm","Grit"),
    "Growth Mindset":("GM =~ GM_Belief + GM_Embrace + GM_Learn + GM_Effort","GM"),
    "Creativity": ("Cr =~ Cr_Diverg + Cr_Open + Cr_Imag + Cr_Conf","Cr"),
    "Wellbeing":  ("WB =~ WB_LifeSat + WB_Anxiety_R + WB_SelfEff + WB_Social","WB"),
}
cfa_results = {}
for sname, (spec, lat) in cfa_specs.items():
    cols = scale_items_cfa[sname]
    d    = df[cols].dropna()
    a    = cronbach(d)
    try:
        m = Model(spec); m.fit(d)
        ps = m.inspect(std_est=True)
        loads = ps[(ps["op"]=="~") & (ps["rval"]==lat)]["Est. Std"].values.astype(float)
        lam   = np.abs(loads)
        delta = 1 - lam**2
        om    = lam.sum()**2 / (lam.sum()**2 + delta.sum()) if lam.sum()>0 else float("nan")
        ss    = sem_calc_stats(m)
        cfi   = float(ss.loc["Value","CFI"])   if "CFI"  in ss.columns else float("nan")
        rmsea = float(ss.loc["Value","RMSEA"]) if "RMSEA" in ss.columns else float("nan")
        cfa_results[sname] = {"alpha":a,"omega":om,"cfi":cfi,"rmsea":rmsea,"loads":lam}
    except:
        cfa_results[sname] = {"alpha":a,"omega":float("nan"),"cfi":float("nan"),"rmsea":float("nan"),"loads":np.array([])}

scale_names = list(cfa_results.keys())
alphas  = [cfa_results[s]["alpha"] for s in scale_names]
omegas  = [cfa_results[s]["omega"] for s in scale_names]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig C1 · CFA Reliability: Cronbach's Alpha vs McDonald's Omega", fontsize=13, fontweight="bold")

x = np.arange(len(scale_names))
axes[0].bar(x-0.2, alphas, 0.35, label="Cronbach's alpha", color=BLUE, alpha=0.8)
axes[0].bar(x+0.2, omegas, 0.35, label="McDonald's omega", color=ORANGE, alpha=0.8)
axes[0].axhline(0.70, color=RED, ls="--", lw=2, label="Threshold = 0.70")
axes[0].axhline(0.0,  color="black", lw=0.5)
axes[0].set_xticks(x); axes[0].set_xticklabels(scale_names, rotation=15, ha="right")
axes[0].set_ylabel("Reliability"); axes[0].set_ylim(-0.2, 1.1)
axes[0].legend(fontsize=10)
axes[0].set_title("Only Wellbeing meets the 0.70 threshold")
for i, (a, o) in enumerate(zip(alphas, omegas)):
    axes[0].text(i-0.2, a+0.02, f"{a:.2f}", ha="center", fontsize=9)
    if not np.isnan(o):
        axes[0].text(i+0.2, o+0.02, f"{o:.2f}", ha="center", fontsize=9)

# CFI and RMSEA
cfis   = [cfa_results[s]["cfi"]   for s in scale_names]
rmseas = [cfa_results[s]["rmsea"] for s in scale_names]
ax2_r  = axes[1].twinx()
bar1 = axes[1].bar(x-0.2, cfis,   0.35, label="CFI",   color=GREEN, alpha=0.8)
bar2 = ax2_r.bar(x+0.2,  rmseas, 0.35, label="RMSEA", color=RED,   alpha=0.8)
axes[1].axhline(0.95, color=GREEN, ls="--", lw=1.5, label="CFI threshold")
ax2_r.axhline(0.06,  color=RED,   ls="--", lw=1.5, label="RMSEA threshold")
axes[1].set_xticks(x); axes[1].set_xticklabels(scale_names, rotation=15, ha="right")
axes[1].set_ylabel("CFI", color=GREEN); ax2_r.set_ylabel("RMSEA", color=RED)
axes[1].set_ylim(-0.5, 1.6); ax2_r.set_ylim(0, 0.4)
lines1, labs1 = axes[1].get_legend_handles_labels()
lines2, labs2 = ax2_r.get_legend_handles_labels()
axes[1].legend(lines1+lines2, labs1+labs2, fontsize=9, loc="lower right")
axes[1].set_title("CFA Fit Indices per Scale")
for i, (c, r) in enumerate(zip(cfis, rmseas)):
    if not np.isnan(c): axes[1].text(i-0.2, c+0.02, f"{c:.2f}", ha="center", fontsize=9)
    if not np.isnan(r) and not np.isinf(r): ax2_r.text(i+0.2, r+0.005, f"{r:.2f}", ha="center", fontsize=9)

save(fig, "C1_cfa_reliability_fit")


# ══════════════════════════════════════════════════════════════════════════════
# C2 — CFA factor loadings for all 5 scales
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(20, 6), sharey=False)
fig.suptitle("Fig C2 · CFA Standardised Factor Loadings (lambda*) per Scale", fontsize=13, fontweight="bold")

for ax, (sname, info) in zip(axes, cfa_results.items()):
    cols   = scale_items_cfa[sname]
    short  = [c.split("_")[-1] for c in cols]
    loads  = info["loads"]
    if len(loads)==0:
        ax.set_title(sname); ax.set_visible(False); continue
    color  = GREEN if sname=="Wellbeing" else GREY
    bars = ax.barh(short, loads, color=color, alpha=0.8, edgecolor="white")
    ax.axvline(0.3, color=RED, ls="--", lw=1.2, label="λ=0.30")
    ax.set_xlim(-0.2, 1.1)
    ax.set_xlabel("lambda*")
    ax.set_title(f"{sname}\nα={info['alpha']:.2f}", fontsize=10)
    for bar, l in zip(bars, loads):
        ax.text(l+0.02, bar.get_y()+bar.get_height()/2, f"{l:.2f}",
                va="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.5)

save(fig, "C2_cfa_loadings")


# ══════════════════════════════════════════════════════════════════════════════
# C3 — Wellbeing CFA path diagram
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
fig.suptitle("Fig C3 · Wellbeing CFA Path Diagram\n(CFI=0.986, RMSEA=0.050, α=0.594, ω=0.596)",
             fontsize=13, fontweight="bold")

# Latent ellipse
ell = Ellipse((5, 7.5), 3.0, 1.4, facecolor=BLUE, alpha=0.25, edgecolor=BLUE, lw=2.5)
ax.add_patch(ell)
ax.text(5, 7.5, "Wellbeing\n(Latent)", ha="center", va="center", fontsize=12, fontweight="bold", color="navy")

# Indicators
ind_info = [
    ("WB_LifeSat",   "Life\nSatisfaction", 0.575, 0.330),
    ("WB_Anxiety_R", "Anxiety\n(Reversed)", 0.440, 0.194),
    ("WB_SelfEff",   "Self-\nEfficacy",    0.506, 0.256),
    ("WB_Social",    "Social\nConnection", 0.552, 0.305),
]
xs = [1.5, 3.8, 6.2, 8.5]
for (col, lbl, lam, r2), xpos in zip(ind_info, xs):
    rect = FancyBboxPatch((xpos-1.0, 2.5), 2.0, 1.6,
                          boxstyle="round,pad=0.1",
                          facecolor="lightyellow", edgecolor=BLUE, lw=1.8)
    ax.add_patch(rect)
    ax.text(xpos, 3.7, lbl, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(xpos, 2.8, f"R²={r2:.3f}", ha="center", va="center", fontsize=8, color=RED)
    # Arrow from latent to indicator
    ax.annotate("", xy=(xpos, 4.1), xytext=(5-(5-xpos)*0.5, 6.8),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.0, mutation_scale=18))
    # Loading label
    mid_x = (xpos + 5-(5-xpos)*0.5)/2
    mid_y = (4.1 + 6.8)/2
    ax.text(mid_x, mid_y, f"λ*={lam:.3f}", ha="center", va="center",
            fontsize=10, fontweight="bold", color=BLUE,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

# Error terms
for xpos in xs:
    circ = plt.Circle((xpos, 1.8), 0.35, facecolor="white", edgecolor=GREY, lw=1.2)
    ax.add_patch(circ)
    ax.text(xpos, 1.8, "ε", ha="center", va="center", fontsize=11, color=GREY)
    ax.annotate("", xy=(xpos, 2.5), xytext=(xpos, 2.15),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5, mutation_scale=14))

ax.text(5, 0.7, "Fit: CFI=0.986  TLI=0.957  RMSEA=0.050  GFI=0.975",
        ha="center", fontsize=10, style="italic", color="grey")
ax.text(5, 0.2, "All loadings significant (p < .001)  |  Anxiety reverse-scored",
        ha="center", fontsize=9, color="grey")

save(fig, "C3_cfa_wb_path_diagram")


# ══════════════════════════════════════════════════════════════════════════════
# D1 — SEM theoretical path diagram (conceptual; trait SEM non-convergent)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14); ax.set_ylim(0, 10); ax.axis("off")
fig.suptitle("Fig D1 · Theoretical SEM Path Diagram\n"
             "(Structural paths from hierarchical regression; WB measurement model from CFA)",
             fontsize=13, fontweight="bold")

# Central WB ellipse
ell_wb = Ellipse((7, 5), 2.8, 1.4, facecolor=BLUE, alpha=0.25, edgecolor=BLUE, lw=2.5)
ax.add_patch(ell_wb)
ax.text(7, 5, "Wellbeing\n(WB)", ha="center", va="center", fontsize=11, fontweight="bold", color="navy")

# Trait ellipses + structural paths
trait_info = [
    ("Res",  "Resilience",    0.4283, 2.0, 7.8),
    ("Grit", "Grit",          0.3677, 2.0, 4.5),
    ("GM",   "Growth\nMindset",0.4022, 2.0, 1.2),
    ("Cr",   "Creativity",    0.3320, 12.0, 4.5),
]
betas_reg = {"Res": 0.4283, "Grit": 0.3677, "GM": 0.4022, "Cr": 0.3320}
for code, name, beta, tx, ty in trait_info:
    ell_t = Ellipse((tx, ty), 2.8, 1.2,
                    facecolor=GREEN, alpha=0.2, edgecolor=GREEN, lw=2.0)
    ax.add_patch(ell_t)
    ax.text(tx, ty, name, ha="center", va="center", fontsize=10, fontweight="bold", color="darkgreen")
    # Arrow → WB
    dx = 7 - tx; dy = 5 - ty
    length = np.sqrt(dx**2+dy**2)
    ux, uy = dx/length, dy/length
    arrow_x = tx + ux*1.4; arrow_y = ty + uy*0.6
    arrow_ex= 7  - ux*1.4; arrow_ey= 5  - uy*0.7
    ax.annotate("", xy=(arrow_ex, arrow_ey), xytext=(arrow_x, arrow_y),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5, mutation_scale=20))
    mid_x = (arrow_x+arrow_ex)/2; mid_y = (arrow_y+arrow_ey)/2
    ax.text(mid_x, mid_y+0.2, f"β*={beta:.3f}***",
            ha="center", fontsize=9, fontweight="bold", color=GREEN,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

# WB indicators below
wb_ind_xs = [4.5, 6.0, 7.5, 9.5]
wb_ind_labels = ["Life Sat\n(λ=.575)", "Anxiety_R\n(λ=.440)", "Self-Eff\n(λ=.506)", "Social\n(λ=.552)"]
for xpos, lbl in zip(wb_ind_xs, wb_ind_labels):
    rect = FancyBboxPatch((xpos-0.75, 2.6), 1.5, 1.2,
                          boxstyle="round,pad=0.1",
                          facecolor="lightyellow", edgecolor=BLUE, lw=1.5)
    ax.add_patch(rect)
    ax.text(xpos, 3.2, lbl, ha="center", va="center", fontsize=7.5)
    ax.annotate("", xy=(xpos, 3.8), xytext=(7, 4.3),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5, mutation_scale=14))

ax.text(7, 9.4, "Standardised path coefficients from Block 3 OLS regression (proxy for SEM structural paths)",
        ha="center", fontsize=9, style="italic", color="grey")
ax.text(7, 9.0, "Note: Full SEM structural paths non-identified due to near-zero trait CFA loadings",
        ha="center", fontsize=9, color=RED)

save(fig, "D1_sem_path_diagram")


# ══════════════════════════════════════════════════════════════════════════════
# D2 — SEM Wellbeing measurement loadings (from CFA — these ARE valid)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig D2 · SEM — Wellbeing Measurement Model Loadings & R²", fontsize=13, fontweight="bold")

inds   = ["WB_LifeSat","WB_Anxiety_R","WB_SelfEff","WB_Social"]
nice_i = ["Life Satisfaction","Anxiety (Reversed)","Self-Efficacy","Social Connection"]
lams   = [0.575, 0.440, 0.506, 0.552]
r2s_wb = [l**2 for l in lams]

# Lollipop for loadings
y = np.arange(len(inds))
axes[0].hlines(y, 0, lams, color=BLUE, lw=2)
axes[0].plot(lams, y, "o", color=BLUE, ms=12)
axes[0].axvline(0.3, color=RED, ls="--", lw=1.5, label="λ=0.30 threshold")
axes[0].set_yticks(y); axes[0].set_yticklabels(nice_i, fontsize=11)
axes[0].set_xlabel("Standardised Loading (lambda*)", fontsize=11)
axes[0].set_xlim(0, 0.75)
axes[0].legend(fontsize=10)
for lam, yi in zip(lams, y):
    axes[0].text(lam+0.01, yi, f"{lam:.3f}", va="center", fontsize=10, fontweight="bold")
axes[0].set_title("Factor Loadings (all p < .001)")

# R² bar
axes[1].barh(nice_i, r2s_wb, color=[BLUE if r>0.15 else ORANGE for r in r2s_wb], alpha=0.8)
for r, yi in zip(r2s_wb, y):
    axes[1].text(r+0.005, yi, f"R²={r:.3f}", va="center", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Indicator R² (proportion variance explained by WB factor)", fontsize=10)
axes[1].axvline(0.15, color=RED, ls="--", lw=1.5, label="R²=0.15 min")
axes[1].set_xlim(0, 0.45)
axes[1].legend(fontsize=10)
axes[1].set_title("R² per Indicator")

save(fig, "D2_sem_wb_loadings")


# ══════════════════════════════════════════════════════════════════════════════
# E1 — GRM Item Discrimination parameters across all scales
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7))
fig.suptitle("Fig E1 · GRM Item Discrimination Parameters (a) — All Scales", fontsize=13, fontweight="bold")

all_cols_E = all_items
all_a_E    = full_a
short_names = [c.replace("Res_","R.").replace("Grit_","G.").replace("GM_","GM.")
               .replace("Cr_","Cr.").replace("WB_","WB.").replace("_R","R")
               for c in all_items]
scale_colors = ([BLUE]*4 + [ORANGE]*3 + [GREEN]*4 + [RED]*4 + [PURPLE]*4)
bar_c = ax.bar(short_names, all_a_E, color=scale_colors, edgecolor="white", alpha=0.85)
ax.axhline(1.0, color="grey", ls="--", lw=1.5, label="a=1.0 (high discrimination)")
ax.axhline(0.5, color="grey", ls=":",  lw=1.5, label="a=0.5 (moderate)")
ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=9)
ax.set_ylabel("GRM Discrimination (a)", fontsize=11)
handles = [mpatches.Patch(color=c, label=l) for c, l in
           zip([BLUE,ORANGE,GREEN,RED,PURPLE], ["Resilience","Grit","GrowthMindset","Creativity","Wellbeing"])]
ax.legend(handles=handles+[mpatches.Patch(color="none",label="")], fontsize=9, loc="upper right")
# Annotate WB items
for i, (col, a_v) in enumerate(zip(all_items, all_a_E)):
    if "WB" in col:
        ax.text(i, a_v+0.03, f"{a_v:.2f}", ha="center", fontsize=9, fontweight="bold", color=PURPLE)

save(fig, "E1_rasch_discrimination_all_items")


# ══════════════════════════════════════════════════════════════════════════════
# E2 — GRM Item Characteristic Curves (Wellbeing)
# ══════════════════════════════════════════════════════════════════════════════
theta_range = np.linspace(-4, 4, 300)
fig, axes   = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Fig E2 · GRM Item Category Probability Curves — Wellbeing Scale",
             fontsize=13, fontweight="bold")
wb_nice = ["Life Satisfaction","Anxiety (Reversed)","Self-Efficacy","Social Connection"]

for idx, (ax, (col, lbl)) in enumerate(zip(axes.flat, zip(wb_cols, wb_nice))):
    a_i = wb_a[idx]
    d_i = wb_d[idx]
    cats = grm_cat_probs(theta_range, a_i, d_i)
    n_c  = cats.shape[1]
    pal  = plt.cm.RdYlGn(np.linspace(0.15, 0.95, n_c))
    for k in range(n_c):
        ax.plot(theta_range, cats[:, k], lw=2, color=pal[k], label=f"Cat {k}")
    ax.set_xlabel("Theta (latent ability)"); ax.set_ylabel("P(Category = k)")
    ax.set_title(f"{lbl}  (a={a_i:.3f})", fontsize=10)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper left")
    # Mark threshold locations
    valid_d = [d for d in d_i if not np.isnan(d) and not np.isinf(d) and abs(d)<6]
    for d_val in valid_d:
        ax.axvline(d_val, color="grey", ls=":", lw=1)
        ax.text(d_val, 0.05, f"b={d_val:.2f}", rotation=90, fontsize=7, color="grey", va="bottom")

save(fig, "E2_grm_icc_wellbeing")


# ══════════════════════════════════════════════════════════════════════════════
# E3 — Wright Map (Wellbeing) — proper 2-panel
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(12, 9))
fig.suptitle("Fig E3 · Wright Map — Wellbeing Scale", fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1], wspace=0.05)
ax_persons = fig.add_subplot(gs[0])
ax_items   = fig.add_subplot(gs[1], sharey=ax_persons)

theta_min, theta_max = -3.0, 3.0
bins  = np.linspace(theta_min, theta_max, 25)
cnts, edges = np.histogram(wb_theta, bins=bins)
bin_mid = (edges[:-1]+edges[1:])/2

ax_persons.barh(bin_mid, cnts, height=(bins[1]-bins[0])*0.85,
                color=BLUE, alpha=0.7, edgecolor="white")
ax_persons.invert_xaxis()
ax_persons.set_xlabel("Number of Persons", fontsize=11)
ax_persons.set_ylabel("Theta (Latent Wellbeing)", fontsize=11)
ax_persons.set_title("Person Distribution", fontsize=11)
ax_persons.axhline(0, color="grey", lw=1, ls="--")
ax_persons.set_ylim(theta_min, theta_max)

# Item threshold locations
wb_labels_short = ["LifeSat","Anxiety_R","SelfEff","Social"]
colors_wb = [BLUE, ORANGE, GREEN, RED]
for i, (lbl, col) in enumerate(zip(wb_labels_short, colors_wb)):
    valid_d = [d for d in wb_d[i] if not np.isnan(d) and not np.isinf(d) and abs(d)<6]
    for k, d_val in enumerate(valid_d):
        ax_items.scatter(i+1, d_val, s=120, color=col, zorder=5, marker="D")
        ax_items.text(i+1+0.08, d_val, f"b{k+1}={d_val:.2f}", fontsize=8, va="center", color=col)

ax_items.set_xticks(range(1, 5))
ax_items.set_xticklabels(wb_labels_short, rotation=30, ha="right", fontsize=9)
ax_items.set_title("Item Thresholds", fontsize=11)
ax_items.set_xlim(0.3, 4.8)
ax_items.axhline(0, color="grey", lw=1, ls="--")
ax_items.yaxis.set_visible(False)

save(fig, "E3_wright_map_wellbeing")


# ══════════════════════════════════════════════════════════════════════════════
# E4 — Test Information Function + SE (Wellbeing)
# ══════════════════════════════════════════════════════════════════════════════
theta_r = np.linspace(-4, 4, 300)
tif = np.zeros_like(theta_r)
iif_all = []
for i in range(len(wb_cols)):
    iif = grm_item_info(theta_r, wb_a[i], wb_d[i])
    iif_all.append(iif)
    tif += iif
se_tif = 1/np.sqrt(tif + 1e-9)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig E4 · Test & Item Information Functions — Wellbeing Scale",
             fontsize=13, fontweight="bold")

# Left: item info + TIF
for i, (iif, col, lbl) in enumerate(zip(iif_all, [BLUE,ORANGE,GREEN,RED], wb_nice)):
    axes[0].plot(theta_r, iif, lw=2, color=col, label=lbl, ls=["solid","dashed","dashdot","dotted"][i])
axes[0].plot(theta_r, tif, lw=3.5, color="black", label="Test Info Function (sum)")
axes[0].set_xlabel("Theta"); axes[0].set_ylabel("Information I(theta)")
axes[0].set_title("Item and Test Information Functions")
axes[0].legend(fontsize=9)
axes[0].set_xlim(-4, 4)

# Right: TIF + SE(theta)
ax2 = axes[1].twinx()
axes[1].plot(theta_r, tif, lw=3, color=BLUE, label="TIF")
axes[1].fill_between(theta_r, tif, alpha=0.15, color=BLUE)
ax2.plot(theta_r, se_tif, lw=2.5, color=RED, ls="--", label="SE(theta)")
ax2.axhline(0.32, color=RED, lw=1, ls=":", label="SE=0.32 (r=0.90 equiv.)")
axes[1].set_xlabel("Theta"); axes[1].set_ylabel("TIF", color=BLUE)
ax2.set_ylabel("SE(theta)", color=RED)
axes[1].set_title("Test Information & Standard Error of Measurement")
lines1, labs1 = axes[1].get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
axes[1].legend(lines1+lines2, labs1+labs2, fontsize=9)
axes[1].set_xlim(-4, 4)

save(fig, "E4_tif_sem_wellbeing")


# ══════════════════════════════════════════════════════════════════════════════
# E5 — Person ability distributions across all scales
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=False)
fig.suptitle("Fig E5 · GRM Person Ability (theta) Distributions by Scale",
             fontsize=13, fontweight="bold")
scale_list = ["Resilience","Grit","GrowthMindset","Creativity","Wellbeing"]
nice_names = ["Resilience","Grit","Growth Mindset","Creativity","Wellbeing"]
for ax, sname, nice, col in zip(axes, scale_list, nice_names, [BLUE,ORANGE,GREEN,RED,PURPLE]):
    theta_s = scales_grm[sname]["theta"]
    alpha_s = scales_grm[sname]["alpha"]
    ax.hist(theta_s, bins=30, color=col, alpha=0.75, edgecolor="white", density=True)
    # Normal overlay
    mu, sd = theta_s.mean(), theta_s.std()
    t_range = np.linspace(mu-3.5*sd, mu+3.5*sd, 200)
    ax.plot(t_range, stats.norm.pdf(t_range, mu, sd), color="black", lw=2)
    ax.axvline(mu, color="white", lw=2, ls="--")
    ax.set_xlabel("theta")
    ax.set_title(f"{nice}\nM={mu:.2f}  SD={sd:.2f}\nα={alpha_s:.2f}", fontsize=10)
    ax.set_ylabel("Density" if sname=="Resilience" else "")

save(fig, "E5_person_ability_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# E6 — Item difficulty map: all scales side-by-side
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 8))
fig.suptitle("Fig E6 · Item Difficulty Thresholds — All Scales (Full GRM)",
             fontsize=13, fontweight="bold")

scale_col_map = {"Resilience":BLUE,"Grit":ORANGE,"GrowthMindset":GREEN,"Creativity":RED,"Wellbeing":PURPLE}
scale_ranges  = {
    "Resilience": list(range(0,4)),
    "Grit":       list(range(4,7)),
    "GrowthMindset": list(range(7,11)),
    "Creativity": list(range(11,15)),
    "Wellbeing":  list(range(15,19)),
}
all_short = [c.split("_")[-1] for c in all_items]

for sname, idxs in scale_ranges.items():
    col = scale_col_map[sname]
    for idx in idxs:
        valid_d = [d for d in full_d[idx] if not np.isnan(d) and not np.isinf(d) and abs(d)<7]
        for k, d_val in enumerate(valid_d):
            ax.scatter(idx, d_val, color=col, s=80, zorder=5, alpha=0.9,
                       marker=["o","s","^","D"][k % 4])
        if valid_d:
            ax.plot([idx]*len(valid_d), valid_d, color=col, lw=1, alpha=0.4)

ax.set_xticks(range(len(all_items)))
ax.set_xticklabels(all_short, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Difficulty threshold (b)", fontsize=11)
ax.axhline(0, color="grey", lw=1, ls="--", label="theta=0 (mean ability)")
legend_patches = [mpatches.Patch(color=v, label=k) for k,v in scale_col_map.items()]
ax.legend(handles=legend_patches, fontsize=10, loc="upper right")
# Marker legend
from matplotlib.lines import Line2D
marker_legend = [Line2D([0],[0],marker=m,color="grey",ls="None",ms=8,label=f"Threshold {k+1}")
                 for k,m in enumerate(["o","s","^","D"])]
ax.add_artist(ax.legend(handles=legend_patches, fontsize=10, loc="upper right"))
ax.legend(handles=marker_legend, fontsize=9, loc="lower right")

save(fig, "E6_item_difficulty_map")


print(f"\nAll figures saved to: {OUT}")
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        print(f"  {f}")
