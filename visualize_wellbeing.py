import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── palette & style ───────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.05)
BLUE   = "#4C72B0"
RED    = "#DD8452"
GREEN  = "#55A868"
PURPLE = "#C44E52"
GREY   = "#8C8C8C"
PALETTE4 = [BLUE, GREEN, RED, PURPLE]

OUT = r"c:\Users\tripa\OneDrive\Desktop\wellbeing_figures"
import os; os.makedirs(OUT, exist_ok=True)

# ── Load & prep (same as analysis script) ────────────────────────────────────
raw = pd.read_csv(
    r"c:\Users\tripa\OneDrive\Desktop\primary_school_mental_wellbeing_dataset.csv",
    header=1
)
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

ses_order     = {"Low": 0, "Middle": 1, "High": 2}
support_order = {"Low": 0, "Moderate": 1, "High": 2}
df["SES_num"]            = df["SES"].map(ses_order)
df["TeacherSupport_num"] = df["TeacherSupport"].map(support_order)
df["ParentalInvolv_num"] = df["ParentalInvolv"].map(support_order)
extra_order = {"None": 0, "1 Activity": 1, "2 Activities": 2, "3+ Activities": 3}
df["Extra_num"] = df["Extracurricular"].map(extra_order)

psycho  = ["Resilience","Grit","GrowthMindset","Creativity"]
all_num = psycho + ["Wellbeing","AcadPerf","SleepHrs","ScreenTime"]
grade_order = [f"Grade {i}" for i in range(1, 8)]
ses_cat     = ["Low","Middle","High"]
sup_cat     = ["Low","Moderate","High"]

def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    path = f"{OUT}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Sample demographics (2×2)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Fig 1 · Sample Demographics (N = 500)", fontsize=14, fontweight="bold")

# Gender
g_counts = df["Gender"].value_counts()
axes[0,0].bar(g_counts.index, g_counts.values, color=[BLUE, RED, GREY])
axes[0,0].set_title("Gender")
axes[0,0].set_ylabel("Count")
for i, v in enumerate(g_counts.values):
    axes[0,0].text(i, v+2, str(v), ha="center", fontsize=10)

# Ethnicity
e_counts = df["Ethnicity"].value_counts()
axes[0,1].barh(e_counts.index, e_counts.values, color=BLUE)
axes[0,1].set_title("Ethnicity")
axes[0,1].set_xlabel("Count")

# SES
s_counts = df["SES"].value_counts().reindex(ses_cat)
axes[1,0].bar(ses_cat, s_counts.values, color=[RED, BLUE, GREEN])
axes[1,0].set_title("SES Background")
axes[1,0].set_ylabel("Count")
for i, v in enumerate(s_counts.values):
    axes[1,0].text(i, v+2, str(v), ha="center", fontsize=10)

# Grade
grd_counts = df["Grade"].value_counts().reindex(grade_order)
axes[1,1].bar(grade_order, grd_counts.values, color=PURPLE)
axes[1,1].set_title("Grade Distribution")
axes[1,1].set_ylabel("Count")
axes[1,1].tick_params(axis="x", rotation=30)

save(fig, "fig1_demographics")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — Distributions of all main scales (violin + box)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("Fig 2 · Distribution of Main Scales", fontsize=14, fontweight="bold")

cols  = all_num
colors = PALETTE4 + [BLUE, RED, GREEN, PURPLE]
for ax, col, color in zip(axes.flat, cols, colors):
    data = df[col].dropna()
    parts = ax.violinplot(data, positions=[0], showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(color); pc.set_alpha(0.4)
    ax.boxplot(data, positions=[0], widths=0.15,
               medianprops=dict(color="black", linewidth=2),
               boxprops=dict(color=color), whiskerprops=dict(color=color),
               capprops=dict(color=color), flierprops=dict(marker=".", color=GREY, alpha=0.5))
    ax.set_title(col, fontsize=11)
    ax.set_xticks([])
    ax.set_ylabel("Score")
    ax.text(0.97, 0.95, f"M={data.mean():.2f}\nSD={data.std():.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

save(fig, "fig2_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Correlation heatmap (psycho-social scales + Wellbeing + AcadPerf)
# ══════════════════════════════════════════════════════════════════════════════
mat_cols = psycho + ["Wellbeing","AcadPerf","SleepHrs","ScreenTime"]
corr = df[mat_cols].corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax,
            annot_kws={"size": 10})
ax.set_title("Fig 3 · Pearson Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
save(fig, "fig3_correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Scatter plots: each psycho scale vs Wellbeing (2×2)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Fig 4 · Psychological Traits vs Mental Wellbeing", fontsize=14, fontweight="bold")

for ax, col, color in zip(axes.flat, psycho, PALETTE4):
    x = df[col].dropna()
    shared = df[[col,"Wellbeing"]].dropna()
    ax.scatter(shared[col], shared["Wellbeing"], alpha=0.35, s=20, color=color)
    m, b, r, p, _ = stats.linregress(shared[col], shared["Wellbeing"])
    xr = np.linspace(shared[col].min(), shared[col].max(), 200)
    ax.plot(xr, m*xr+b, color="black", lw=1.8)
    ax.set_xlabel(col); ax.set_ylabel("Wellbeing Overall")
    ax.set_title(f"{col}  (r = {r:.3f}, p < .001)")

save(fig, "fig4_scatter_traits_wellbeing")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5 — Wellbeing across demographic groups (violin)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("Fig 5 · Wellbeing by Demographic Groups", fontsize=14, fontweight="bold")

# Grade
data_grade = [df[df["Grade"]==g]["Wellbeing"].dropna().values for g in grade_order]
bp = axes[0].violinplot(data_grade, showmedians=True)
for i, pc in enumerate(bp["bodies"]):
    pc.set_facecolor(PALETTE4[i % 4]); pc.set_alpha(0.5)
axes[0].set_xticks(range(1, 8)); axes[0].set_xticklabels([f"G{i}" for i in range(1,8)])
axes[0].set_title("By Grade  (p = .311, ns)")
axes[0].set_ylabel("Wellbeing")

# SES
data_ses = [df[df["SES"]==s]["Wellbeing"].dropna().values for s in ses_cat]
bp2 = axes[1].violinplot(data_ses, showmedians=True)
for i, pc in enumerate(bp2["bodies"]):
    pc.set_facecolor(PALETTE4[i]); pc.set_alpha(0.5)
axes[1].set_xticks([1,2,3]); axes[1].set_xticklabels(ses_cat)
axes[1].set_title("By SES  (p = .330, ns)")

# Gender
gender_cats = ["Male","Female","Non-binary/Other"]
data_gender = [df[df["Gender"]==g]["Wellbeing"].dropna().values for g in gender_cats]
bp3 = axes[2].violinplot(data_gender, showmedians=True)
for i, pc in enumerate(bp3["bodies"]):
    pc.set_facecolor(PALETTE4[i]); pc.set_alpha(0.5)
axes[2].set_xticks([1,2,3]); axes[2].set_xticklabels(["Male","Female","NB/Other"], rotation=15)
axes[2].set_title("By Gender  (p = .845, ns)")

save(fig, "fig5_wellbeing_by_group")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 6 — Wellbeing by contextual support levels (mean ± 95% CI bars)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Fig 6 · Wellbeing by Support & Extracurricular Engagement", fontsize=14, fontweight="bold")

def mean_ci_bar(ax, groupcol, cats, title, color=BLUE):
    means, errs, ns = [], [], []
    for c in cats:
        vals = df[df[groupcol]==c]["Wellbeing"].dropna()
        n = len(vals)
        se = vals.sem()
        means.append(vals.mean())
        errs.append(1.96 * se)
        ns.append(n)
    bars = ax.bar(cats, means, color=color, alpha=0.75,
                  yerr=errs, capsize=5, error_kw={"elinewidth":1.5})
    ax.set_ylim(2.8, 3.4)
    ax.set_ylabel("Mean Wellbeing")
    ax.set_title(title)
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x()+bar.get_width()/2, 2.82, f"n={n}",
                ha="center", va="bottom", fontsize=8, color="grey")
    ax.tick_params(axis="x", rotation=15)

mean_ci_bar(axes[0], "TeacherSupport", sup_cat, "Teacher Support  (p=.904, ns)", BLUE)
mean_ci_bar(axes[1], "ParentalInvolv", sup_cat, "Parental Involvement  (p=.248, ns)", GREEN)
mean_ci_bar(axes[2], "Extracurricular",
            ["None","1 Activity","2 Activities","3+ Activities"],
            "Extracurricular  (p=.415, ns)", RED)

save(fig, "fig6_support_context")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 7 — Regression standardised betas (horizontal bar chart)
# ══════════════════════════════════════════════════════════════════════════════
reg_df = df[["Wellbeing","Resilience","Grit","GrowthMindset","Creativity",
             "AcadPerf","SleepHrs","ScreenTime",
             "SES_num","TeacherSupport_num","ParentalInvolv_num","Extra_num"]].dropna()

X_z = reg_df.drop(columns="Wellbeing").apply(stats.zscore)
y_z = stats.zscore(reg_df["Wellbeing"])
X_z = sm.add_constant(X_z)
model_z = sm.OLS(y_z, X_z).fit()

betas = model_z.params.drop("const")
pvals = model_z.pvalues.drop("const")
labels = {
    "Resilience": "Resilience",
    "Grit": "Grit",
    "GrowthMindset": "Growth Mindset",
    "Creativity": "Creativity",
    "AcadPerf": "Academic Performance",
    "SleepHrs": "Sleep Hours",
    "ScreenTime": "Screen Time",
    "SES_num": "SES",
    "TeacherSupport_num": "Teacher Support",
    "ParentalInvolv_num": "Parental Involvement",
    "Extra_num": "Extracurricular",
}
betas.index = [labels.get(i, i) for i in betas.index]
pvals.index = betas.index
betas_sorted = betas.sort_values()

colors_bar = [RED if p >= .05 else (BLUE if v >= 0 else PURPLE)
              for v, p in zip(betas_sorted.values, pvals.reindex(betas_sorted.index).values)]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(betas_sorted.index, betas_sorted.values, color=colors_bar, edgecolor="white")
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Standardised Beta (β*)", fontsize=12)
ax.set_title("Fig 7 · Regression: Standardised Predictors of Wellbeing\n"
             "R² = 0.606, Adj-R² = 0.596, F(11,423) = 59.09, p < .001",
             fontsize=12, fontweight="bold")
# Legend patches
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Significant positive"),
                   Patch(color=PURPLE, label="Significant negative"),
                   Patch(color=RED, label="Non-significant")],
          loc="lower right")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.002 if w >= 0 else w - 0.002, bar.get_y()+bar.get_height()/2,
            f"{w:+.3f}", va="center", ha="left" if w >= 0 else "right", fontsize=9)

save(fig, "fig7_regression_betas")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 8 — Sleep & screen time vs Wellbeing (scatter + smoothed)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Fig 8 · Sleep & Screen Time vs Wellbeing", fontsize=14, fontweight="bold")

for ax, col, color, label in zip(
        axes, ["SleepHrs","ScreenTime"], [BLUE, RED],
        ["Daily Sleep Hours","Daily Screen Time (hrs)"]):
    sub = df[[col,"Wellbeing"]].dropna()
    ax.scatter(sub[col], sub["Wellbeing"], alpha=0.3, s=20, color=color)
    m, b, r, p, _ = stats.linregress(sub[col], sub["Wellbeing"])
    xr = np.linspace(sub[col].min(), sub[col].max(), 200)
    ax.plot(xr, m*xr+b, color="black", lw=1.8, ls="--")
    rho, rho_p = stats.spearmanr(sub[col], sub["Wellbeing"])
    ax.set_xlabel(label); ax.set_ylabel("Wellbeing Overall")
    ax.set_title(f"r = {r:.3f}, p = {p:.3f}  |  Spearman ρ = {rho:.3f}, p = {rho_p:.3f}")

save(fig, "fig8_sleep_screen")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 9 — Sub-scale profiles (radar / spider chart)
# ══════════════════════════════════════════════════════════════════════════════
sub_cols = {
    "Resilience":    ["Res_EmotReg","Res_Bounce","Res_Adapt","Res_ProbSolv"],
    "Grit":          ["Grit_Consist","Grit_Persev","Grit_LongTerm"],
    "Growth Mindset":["GM_Belief","GM_Embrace","GM_Learn","GM_Effort"],
    "Creativity":    ["Cr_Diverg","Cr_Open","Cr_Imag","Cr_Conf"],
}
short_names = {
    "Res_EmotReg":"Emot.Reg","Res_Bounce":"BounceBack","Res_Adapt":"Adaptability",
    "Res_ProbSolv":"ProbSolv","Grit_Consist":"Consistency","Grit_Persev":"Perseverance",
    "Grit_LongTerm":"LongTerm","GM_Belief":"Belief","GM_Embrace":"Embrace",
    "GM_Learn":"LearnFail","GM_Effort":"EffortVal","Cr_Diverg":"Divergent",
    "Cr_Open":"Openness","Cr_Imag":"Imagination","Cr_Conf":"Confidence",
}

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Fig 9 · Sub-scale Mean Profiles", fontsize=14, fontweight="bold")

for ax, (domain, subs), color in zip(axes, sub_cols.items(), PALETTE4):
    means = df[subs].mean()
    labels_s = [short_names[s] for s in subs]
    x = np.arange(len(subs))
    bars = ax.bar(x, means.values, color=color, alpha=0.75)
    ax.set_xticks(x); ax.set_xticklabels(labels_s, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(1, 5)
    ax.set_ylabel("Mean Score")
    ax.set_title(domain, fontsize=11)
    ax.axhline(df[subs].values.mean(), color="grey", lw=1, ls="--", label="domain mean")
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.05, f"{val:.2f}",
                ha="center", va="bottom", fontsize=9)

save(fig, "fig9_subscale_profiles")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 10 — Wellbeing sub-scales by Gender (grouped bar)
# ══════════════════════════════════════════════════════════════════════════════
wb_subs = ["WB_LifeSat","WB_Anxiety","WB_SelfEff","WB_Social"]
wb_labels = ["Life Satisfaction","Anxiety Level","Self-Efficacy","Social Connection"]

gender_cats2 = ["Male","Female"]
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(wb_subs))
width = 0.35

for i, (g, color) in enumerate(zip(gender_cats2, [BLUE, RED])):
    vals = df[df["Gender"]==g][wb_subs].mean().values
    sems = df[df["Gender"]==g][wb_subs].sem().values
    ax.bar(x + i*width - width/2, vals, width, label=g, color=color, alpha=0.8,
           yerr=1.96*sems, capsize=4, error_kw={"elinewidth":1.5})

ax.set_xticks(x); ax.set_xticklabels(wb_labels)
ax.set_ylabel("Mean Score"); ax.set_ylim(1.5, 4)
ax.set_title("Fig 10 · Wellbeing Sub-scales by Gender (Mean ± 95% CI)",
             fontsize=13, fontweight="bold")
ax.legend(); ax.axhline(0, color="black", lw=0.5)

save(fig, "fig10_wb_subscales_gender")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 11 — Pairplot of psycho traits (sampled for clarity)
# ══════════════════════════════════════════════════════════════════════════════
sample = df[psycho + ["Wellbeing","Gender"]].dropna()
sample_small = sample.sample(min(300, len(sample)), random_state=42)

g = sns.pairplot(sample_small, vars=psycho + ["Wellbeing"],
                 hue="Gender", palette={"Male": BLUE, "Female": RED, "Non-binary/Other": GREY},
                 plot_kws={"alpha": 0.4, "s": 20}, diag_kind="kde", height=2.2)
g.figure.suptitle("Fig 11 · Pairplot: Psychological Traits & Wellbeing (by Gender)",
                   y=1.01, fontsize=13, fontweight="bold")
save(g.figure, "fig11_pairplot")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 12 — Academic Performance by Grade & SES
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fig 12 · Academic Performance Distributions", fontsize=14, fontweight="bold")

# Box: AcadPerf by Grade
df["Grade_short"] = df["Grade"].str.replace("Grade ","G")
grade_order_short = [f"G{i}" for i in range(1,8)]
sns.boxplot(data=df, x="Grade_short", y="AcadPerf", order=grade_order_short,
            palette="Blues", ax=axes[0])
axes[0].set_title("By Grade")
axes[0].set_xlabel("Grade"); axes[0].set_ylabel("Academic Performance (%)")

# Violin: AcadPerf by SES
sns.violinplot(data=df, x="SES", y="AcadPerf", order=ses_cat,
               palette=[RED, BLUE, GREEN], ax=axes[1], inner="box")
axes[1].set_title("By SES  (p = .716, ns)")
axes[1].set_xlabel("SES"); axes[1].set_ylabel("Academic Performance (%)")

save(fig, "fig12_academic_performance")


print("\nAll figures saved to:", OUT)
print("Files:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f}")
