"""
MCEQ 12576 - Projeto Final (PUC-Campinas, 2o sem. 2026)
Efeito da permissão de uso de IA no tempo de implementação de tarefas reais
Dados: Becker et al. (2025), METR - experimento randomizado (dados públicos).

Executar:  python analise.py
Gera:      dados/limpos/tarefas_limpas.csv, resultados.txt, figuras/figura1.png
"""
import os
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# ---------------------------------------------------------------- configuração
SEED = 2026                       # semente fixa (permutação)
N_PERM = 10_000                   # nº de permutações do teste alternativo
ALPHA = 0.05                      # fixado no protocolo, antes da análise
COMMIT = "7ff2d7670235f531dff77eff58355bd77392f396"   # versão fixa da base
URL = ("https://raw.githubusercontent.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs/"
       f"{COMMIT}/data_complete.csv")
BRUTO = "dados/brutos/data_complete.csv"
LIMPO = "dados/limpos/tarefas_limpas.csv"

os.makedirs("dados/brutos", exist_ok=True)
os.makedirs("dados/limpos", exist_ok=True)
os.makedirs("figuras", exist_ok=True)

out = []
def log(s=""):
    print(s)
    out.append(str(s))

# ------------------------------------------------------- 1. carga (dados brutos)
if not os.path.exists(BRUTO):
    urllib.request.urlretrieve(URL, BRUTO)
bruto = pd.read_csv(BRUTO)
log(f"Linhas brutas: {len(bruto)}")

# ------------------------------------------------------------- 2. limpeza
# Regras definidas no protocolo (nenhuma exclusão por valor de resultado):
#  - mantém apenas colunas da hipótese principal + controles
#  - exclui tarefas com tempo <= 0 ou ausente (log indefinido)
df = bruto[["dev_id", "issue_id", "ai_treatment", "initial_implementation_time",
            "predicted_time_no_ai", "predicted_time_ai_allowed",
            "post_review_implementation_time"]].copy()
n0 = len(df)
df = df[df["initial_implementation_time"].notna() & (df["initial_implementation_time"] > 0)]
log(f"Tarefas excluídas por tempo ausente/<=0: {n0 - len(df)}")
df["grupo"] = np.where(df["ai_treatment"] == 1, "IA permitida", "IA proibida")
df["tempo_min"] = df["initial_implementation_time"]
df["ln_tempo"] = np.log(df["tempo_min"])
df["ln_prev"] = np.log(df["predicted_time_no_ai"])
df.to_csv(LIMPO, index=False)
log(f"Tarefas analisadas: {len(df)} | desenvolvedores (blocos): {df.dev_id.nunique()}")

# --------------------------------------------------------- 3. descritiva
def q(p):
    return lambda s: s.quantile(p)
desc = df.groupby("grupo").agg(
    n=("tempo_min", "size"),
    media=("tempo_min", "mean"),
    dp=("tempo_min", "std"),
    q1=("tempo_min", q(.25)),
    mediana=("tempo_min", "median"),
    q3=("tempo_min", q(.75)),
    media_geom=("ln_tempo", lambda s: float(np.exp(s.mean()))),
    prev_sem_ia_mediana=("predicted_time_no_ai", "median"),
)
log("\n== Estatística descritiva (minutos) ==")
log(desc.round(1).to_string())
assim = df.groupby("grupo")["tempo_min"].apply(stats.skew)
log(f"Assimetria (tempo bruto): {assim.round(2).to_dict()}")

# ---------------------------------------- 4. teste confirmatório: DBC em ln(tempo)
# Modelo: ln(T_ij) = mu + tau_i (IA) + beta_j (desenvolvedor) + e_ij
m = smf.ols("ln_tempo ~ C(ai_treatment) + C(dev_id)", data=df).fit()
anova = sm.stats.anova_lm(m, typ=2)
log("\n== ANOVA DBC (tipo II) em ln(tempo) ==")
log(anova.round(4).to_string())
F = anova.loc["C(ai_treatment)", "F"]
p_ai = anova.loc["C(ai_treatment)", "PR(>F)"]
F_dev = anova.loc["C(dev_id)", "F"]
p_dev = anova.loc["C(dev_id)", "PR(>F)"]
gl_res = int(anova.loc["Residual", "df"])
beta = m.params["C(ai_treatment)[T.1.0]"]
ci_b = m.conf_int(alpha=ALPHA).loc["C(ai_treatment)[T.1.0]"].values
razao = np.exp(beta)
ci_razao = np.exp(ci_b)
ss_ai = anova.loc["C(ai_treatment)", "sum_sq"]
ss_res = anova.loc["Residual", "sum_sq"]
eta_p2 = ss_ai / (ss_ai + ss_res)
d_bloco = beta / np.sqrt(m.mse_resid)          # efeito padronizado (escala log, dentro do bloco)
log(f"\nbeta (IA) = {beta:.4f}  IC95% [{ci_b[0]:.4f}; {ci_b[1]:.4f}]")
log(f"Razão de médias geométricas IA/sem IA = {razao:.3f}  IC95% [{ci_razao[0]:.3f}; {ci_razao[1]:.3f}]")
log(f"Variação % = {100*(razao-1):+.1f}%  IC95% [{100*(ci_razao[0]-1):+.1f}%; {100*(ci_razao[1]-1):+.1f}%]")
log(f"F(1,{gl_res}) = {F:.3f}  p = {p_ai:.4f}  -> {'rejeita' if p_ai < ALPHA else 'não rejeita'} H0 (alfa={ALPHA})")
log(f"Bloco (desenvolvedor): F = {F_dev:.3f}  p = {p_dev:.2e}")
log(f"eta^2 parcial = {eta_p2:.4f} | d (beta/sqrt(MSE)) = {d_bloco:.3f}")

# pressupostos
res = m.resid
sw = stats.shapiro(res)
lev = stats.levene(*[g["ln_tempo"].values - g.groupby("dev_id")["ln_tempo"].transform("mean").values
                     for _, g in df.groupby("ai_treatment")], center="median")
sw_bruto = stats.shapiro(smf.ols("tempo_min ~ C(ai_treatment) + C(dev_id)", data=df).fit().resid)
log(f"\nShapiro-Wilk resíduos (ln): W = {sw.statistic:.4f}  p = {sw.pvalue:.4f}")
log(f"Shapiro-Wilk resíduos (escala bruta, para comparação): W = {sw_bruto.statistic:.4f}  p = {sw_bruto.pvalue:.2e}")
log(f"Levene (mediana) entre grupos, ln centrado no bloco: W = {lev.statistic:.4f}  p = {lev.pvalue:.4f}")

# ---------------------- 5. teste alternativo (pré-definido): permutação estratificada
# Re-sorteia o rótulo IA/sem IA DENTRO de cada desenvolvedor (mesma estrutura da
# aleatorização original) e recalcula beta via Frisch-Waugh (dados centrados no bloco).
rng = np.random.default_rng(SEED)
y_c = df["ln_tempo"] - df.groupby("dev_id")["ln_tempo"].transform("mean")
y_c = y_c.values
grupos = [np.flatnonzero(df["dev_id"].values == d) for d in df["dev_id"].unique()]
x = df["ai_treatment"].values.astype(float)

def beta_fwl(xv):
    xc = xv.copy()
    for idx in grupos:
        xc[idx] = xv[idx] - xv[idx].mean()
    return (xc @ y_c) / (xc @ xc)

b_obs = beta_fwl(x)
perm = np.empty(N_PERM)
for k in range(N_PERM):
    xp = x.copy()
    for idx in grupos:
        xp[idx] = rng.permutation(xp[idx])
    perm[k] = beta_fwl(xp)
p_perm = (np.sum(np.abs(perm) >= abs(b_obs)) + 1) / (N_PERM + 1)
log(f"\nPermutação estratificada ({N_PERM} perm., seed {SEED}): beta_obs = {b_obs:.4f}  p bilateral = {p_perm:.4f}")

# ------------------------------------------------------ 6. análises exploratórias
log("\n== EXPLORATÓRIO (fora do protocolo) ==")
# 6a. Welch em ln(tempo) ignorando blocos
a = df.loc[df.ai_treatment == 1, "ln_tempo"]; b = df.loc[df.ai_treatment == 0, "ln_tempo"]
w = stats.ttest_ind(a, b, equal_var=False)
log(f"6a Welch ln(tempo), sem bloco: t = {w.statistic:.3f}  p = {w.pvalue:.4f}  razão = {np.exp(a.mean()-b.mean()):.3f}")
# 6b. DBC + covariável ln(tempo previsto sem IA)
m2 = smf.ols("ln_tempo ~ C(ai_treatment) + C(dev_id) + ln_prev", data=df).fit()
b2 = m2.params["C(ai_treatment)[T.1.0]"]; ci2 = np.exp(m2.conf_int().loc["C(ai_treatment)[T.1.0]"].values)
log(f"6b DBC + ln(previsto): razão = {np.exp(b2):.3f}  IC95% [{ci2[0]:.3f}; {ci2[1]:.3f}]  p = {m2.pvalues['C(ai_treatment)[T.1.0]']:.4f}")
# 6c. Reprodução da regressão original dos autores (tempo total, imputação pela média do grupo)
d3 = bruto.copy()
for t in (0, 1):
    mu = d3.loc[(d3.ai_treatment == t) & d3.post_review_implementation_time.notna(), "post_review_implementation_time"].mean()
    d3.loc[(d3.ai_treatment == t) & d3.post_review_implementation_time.isna(), "post_review_implementation_time"] = mu
d3["lt"] = np.log(d3.initial_implementation_time + d3.post_review_implementation_time)
d3["lp"] = np.log(d3.predicted_time_no_ai)
m3 = smf.ols("lt ~ ai_treatment + lp", data=d3).fit()
log(f"6c Reprodução Becker et al.: variação = {np.exp(m3.params['ai_treatment'])-1:+.3f} (artigo original: +0.188)")
# 6d. Expectativa dos próprios desenvolvedores antes do sorteio
exp_ratio = np.exp(np.mean(np.log(df.predicted_time_ai_allowed / df.predicted_time_no_ai)))
log(f"6d Razão prevista pelos devs (com IA / sem IA, média geométrica): {exp_ratio:.3f} ({100*(exp_ratio-1):+.1f}%)")
# 6e. Sensibilidade: menor efeito detectável com 80% de poder (alfa bilateral 0,05), dado n e DP residual
from statsmodels.stats.power import TTestIndPower
n1 = int((df.ai_treatment == 1).sum()); n0 = int((df.ai_treatment == 0).sum())
d_mde = TTestIndPower().solve_power(effect_size=None, nobs1=n1, ratio=n0 / n1, alpha=ALPHA, power=0.80, alternative="two-sided")
ln_mde = d_mde * np.sqrt(m.mse_resid)
log(f"6e Sensibilidade (poder 80%): d mínimo = {d_mde:.3f} -> razão detectável >= {np.exp(ln_mde):.3f} ou <= {np.exp(-ln_mde):.3f}")
log("Total de testes de hipótese relatados: 2 confirmatórios (DBC + permutação) e 3 exploratórios (6a, 6b, 6c).")

# --------------------------------------------------------------- 7. figura
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 2.3), gridspec_kw={"width_ratios": [1, 1]})
ordem = ["IA proibida", "IA permitida"]
cores = {"IA proibida": "#4C72B0", "IA permitida": "#DD8452"}
for i, g in enumerate(ordem):
    v = df.loc[df.grupo == g, "tempo_min"].values
    ax1.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                medianprops=dict(color="black"), boxprops=dict(color="0.3"),
                whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"))
    jit = np.random.default_rng(SEED + i).uniform(-0.17, 0.17, len(v))
    ax1.scatter(i + jit, v, s=3, alpha=0.45, color=cores[g], edgecolors="none")
    lv = np.log(v); se = lv.std(ddof=1) / np.sqrt(len(lv)); tc = stats.t.ppf(0.975, len(lv) - 1)
    ax1.errorbar(i + 0.36, np.exp(lv.mean()), yerr=[[np.exp(lv.mean()) - np.exp(lv.mean() - tc*se)],
                 [np.exp(lv.mean() + tc*se) - np.exp(lv.mean())]], fmt="D", color="black", ms=2.5, capsize=1.5, lw=0.8)
ax1.set_yscale("log"); ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_yticks([5, 15, 30, 60, 120, 240, 600]); ax1.set_yticklabels([5, 15, 30, 60, 120, 240, 600])
ax1.set_xticks([0, 1]); ax1.set_xticklabels([f"{g.replace(' ', chr(10))}\n(n={(df.grupo==g).sum()})" for g in ordem])
ax1.set_ylabel("Tempo (min, escala log)")
ax1.set_title("(a) Tempo por tarefa", fontsize=7)
# (b) razão por desenvolvedor (média geométrica IA / sem IA), devs com ambos os grupos
r = (df.groupby(["dev_id", "ai_treatment"])["ln_tempo"].mean().unstack())
r = r.dropna()
r["razao"] = np.exp(r[1.0] - r[0.0])
r = r.sort_values("razao")
ax2.axvline(1, color="0.5", lw=0.8, ls="--")
ax2.scatter(r["razao"], range(len(r)), s=6, color="0.25", zorder=3)
ax2.axvline(razao, color="#C44E52", lw=1)
ax2.axvspan(ci_razao[0], ci_razao[1], color="#C44E52", alpha=0.15)
ax2.set_xscale("log"); ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax2.set_xticks([0.5, 1, 2, 4]); ax2.set_xticklabels(["0,5", "1", "2", "4"])
ax2.set_yticks([]); ax2.set_ylabel("Desenvolvedores (ordenados)")
ax2.set_xlabel("Razão IA permitida / proibida\n(escala log)")
ax2.set_title("(b) Razão por bloco", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig("figuras/figura1.png", dpi=300)
log("\nFigura salva em figuras/figura1.png")

with open("resultados.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
