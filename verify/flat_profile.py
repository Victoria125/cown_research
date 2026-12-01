"""Confere, por outros caminhos, a afirmação "o perfil de μ de 2024 é plano".

1. O perfil gravado por src/profile.py varia menos que o limiar de 1,92 (o R dá os mesmos
   números: verify/compare_r.py).
2. O limiar: 1,92 é a metade do quantil de 95% da qui-quadrado com 1 grau de liberdade.
3. A causa: as exposições semanais de μ diferentes são quase proporcionais.
4. A conta da prova em Lean (verify/lean_math/FlatProfile.lean), nos dados: multiplicar a exposição
   por k dá o mesmo log-likelihood, com β dividido por k.
5. Controle negativo: casos simulados com o μ = 0,07 verdadeiro e cinco vezes mais casos que
   os dados; mesmo assim o perfil com os arquivos do PeDViS fica plano. O problema são os
   arquivos, não o número de casos.
6. Controle positivo: com exposições que mudam de forma com μ (modelo por baia), casos
   simulados com μ = 0,05 fazem o perfil ter um pico perto de 0,05. O método acha μ quando os
   dados têm essa informação.

Uso: python -m verify.flat_profile   (uns 5 minutos)
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, pearsonr, spearmanr

from src.barn import add_barn_exposure
from src.daily import build_daily
from src.glm import at_risk_weeks, fit_with_background
from src.load import PROCESSED_DIR, exposure_files, load_exposure
from src.profile import common_rows, usable
from src.weekly import build_weekly

# O limiar de 1,92, calculado da qui-quadrado (e não digitado).
# Calcular confere que o número usado no projeto é mesmo o da teoria.
THRESHOLD = chi2.ppf(0.95, 1) / 2
# Cinco sementes para as simulações dos controles.
# Mais de uma simulação mostra que o resultado não é sorte de um sorteio.
SEEDS = range(5)
# Lista das conferências que falharam.
# No fim, o script diz quantas falharam.
failures = []


def check(name, ok, detail=""):
    # Mostra OK ou FALHOU com o nome e o detalhe.
    # O detalhe mostra o número que sustenta a conclusão.
    print(f"{'OK' if ok else 'FALHOU'}: {name}" + (f" ({detail})" if detail else ""))
    # Se falhou, guarda o nome.
    # A lista é usada para o resultado final.
    if not ok:
        # Acrescenta o nome à lista de falhas.
        # append mantém a ordem.
        failures.append(name)


def simulate_cases(exp: np.ndarray, rng, lam0_week=0.01, mean_beta_exp=0.07) -> np.ndarray:
    """Casos sorteados pelo próprio modelo, com β escolhido para dar uns 8% de casos por semana."""
    # Escolhe beta para que beta vezes a exposição média dê 0,07.
    # Assim o número de casos fica parecido em qualquer escala de exposição.
    beta = mean_beta_exp / exp.mean()
    # Probabilidade de caso em cada semana, pelo modelo com fundo.
    # É o mesmo modelo que depois é ajustado, então sabemos qual é a resposta certa.
    p = 1 - np.exp(-(lam0_week + beta * exp))
    # Sorteia os casos: caso quando o número aleatório cai abaixo de p.
    # astype(int) transforma verdadeiro/falso em 1/0.
    return (rng.random(len(exp)) < p).astype(int)


def profile_of(cases: np.ndarray, weeks: dict) -> pd.Series:
    """Log-likelihood do modelo com fundo para cada μ, com os mesmos casos."""
    # Ajusta o modelo com fundo para cada mu, trocando a coluna C pelos casos dados.
    # Os mesmos casos em todos os mu deixam ver só o efeito da exposição.
    return pd.Series({mu: fit_with_background(w.assign(C=cases))["loglik"] for mu, w in weeks.items()})


def main():
    # 1 e 2: o perfil gravado e o limiar
    # Lê o perfil gravado por src/profile.py.
    profile = pd.read_parquet(PROCESSED_DIR / "profile_mu.parquet")
    # Variação do log-likelihood (máximo menos mínimo) em cada combinação de unidade, atraso e modelo.
    # Se a variação é menor que 1,92, nenhum mu se destaca.
    ranges = profile.groupby(["unit", "delay", "model"])["loglik"].agg(lambda s: s.max() - s.min())
    # Confere que o limiar calculado é 1,9207.
    # Garante que o número usado no texto vem da teoria.
    check("limiar: metade do quantil de 95% da qui-quadrado(1)", abs(THRESHOLD - 1.9207) < 1e-4, f"{THRESHOLD:.4f}")
    # Confere que cada combinação tem os 26 valores de mu.
    # Um mu faltando mudaria o perfil.
    check("perfil gravado: 26 valores de μ em cada combinação", profile.groupby(["unit", "delay", "model"])["mu"].nunique().eq(26).all())
    # Confere que, no modelo com fundo, a variação fica abaixo de 0,024 em todas as combinações.
    # É o número citado no documento (no máximo 0,023).
    check("perfil com fundo: variação menor que 0,024 em todas as combinações",
          ranges.xs("com fundo", level="model").max() < 0.024, f"máximo {ranges.xs('com fundo', level='model').max():.4f}")
    # Confere que, no modelo sem fundo, a variação fica abaixo de 0,13.
    # É o número citado no documento (no máximo 0,124).
    check("perfil sem fundo: variação menor que 0,13 em todas as combinações",
          ranges.xs("sem fundo", level="model").max() < 0.13, f"máximo {ranges.xs('sem fundo', level='model').max():.4f}")
    # Confere que nenhuma combinação chega a 1,92.
    # É a afirmação principal: o perfil é plano.
    check("nenhuma combinação chega ao limiar de 1,92", (ranges < THRESHOLD).all())

    # 3: proporcionalidade das exposições semanais (mesmas semanas para todo μ)
    # Monta o diário (o status é o mesmo para todo mu).
    # Só a exposição muda entre os mu.
    daily = build_daily("0.07")
    # Os mu de 2024 que têm exposição.
    # usable tira o arquivo de mu = 0, que só tem vazio.
    mus = usable(exposure_files())
    # As semanas em risco de cada mu, reduzidas às comuns a todos.
    # Mesmas linhas em todos os mu permitem comparar as exposições semana a semana.
    weeks = common_rows({mu: at_risk_weeks(build_weekly(daily, load_exposure(mu))) for mu in mus})
    # A exposição semanal de mu = 0,007, usada como referência.
    # É o menor mu dos arquivos.
    base = weeks["0.007"]["exp"].to_numpy()
    # Listas para a correlação e a dispersão da razão de cada mu.
    # Guardam um valor por mu.
    corr, ratio_spread = [], []
    # Passa por cada mu.
    # Compara a exposição dele com a referência.
    for mu, w in weeks.items():
        # A exposição semanal desse mu.
        # Mesma ordem de linhas da referência.
        x = w["exp"].to_numpy()
        # Correlação de Pearson com a referência.
        # Perto de 1 quer dizer que um é quase uma reta do outro.
        corr.append(pearsonr(base, x).statistic)
        # Semanas com exposição positiva nos dois.
        # A razão só faz sentido sem zeros.
        pos = (base > 0) & (x > 0)
        # A razão entre as exposições em cada semana.
        # Se os arquivos são múltiplos, a razão é quase constante.
        r = x[pos] / base[pos]
        # Dispersão da razão: percentil 95 dividido pelo percentil 5.
        # Perto de 1 quer dizer razão quase constante.
        ratio_spread.append(np.percentile(r, 95) / np.percentile(r, 5))
    # Confere correlação de pelo menos 0,9999 para todos os mu.
    # É a causa do perfil plano: mudar o mu só muda a escala.
    check("exposições semanais de todos os μ com correlação ≥ 0,9999 com μ = 0,007", min(corr) >= 0.9999, f"mínimo {min(corr):.5f}")
    # A exposição semanal de mu = 0,196 (o maior).
    # Comparada com a do menor, mostra o tamanho da escala.
    x196 = weeks["0.196"]["exp"].to_numpy()
    # Semanas com exposição positiva nos dois.
    # A razão só faz sentido sem zeros.
    pos = (base > 0) & (x196 > 0)
    # A razão entre 0,196 e 0,007 em cada semana.
    # Deve ficar perto de 50 em quase toda semana.
    r = x196[pos] / base[pos]
    # Confere que a mediana da razão está entre 45 e 55 e que ela varia menos de 15%.
    # Mostra que mu = 0,196 é cerca de 50 vezes mu = 0,007, semana a semana.
    check("μ = 0,196 é cerca de 50 vezes μ = 0,007 em quase toda semana",
          45 < np.median(r) < 55 and np.percentile(r, 95) / np.percentile(r, 5) < 1.15,
          f"mediana {np.median(r):.1f}, 5-95% {np.percentile(r, 5):.1f}-{np.percentile(r, 95):.1f}, Spearman {spearmanr(base, x196).statistic:.4f}")
    # Confere que quase nenhuma semana tem zero num mu e positivo no outro.
    # Se muitas tivessem, a forma da exposição mudaria com mu, e o perfil poderia ter um pico.
    check("semanas com exposição zero num μ e positiva em outro: quase nenhuma",
          ((base == 0) != (x196 == 0)).sum() < 20, f"{((base == 0) != (x196 == 0)).sum()} de {len(base)}")
    # hipótese a confirmar com o Gustavo: se μ for por minuto (o Tick anda 1440 por dia), quanto
    # da contaminação sobra depois de um dia com o menor μ dos arquivos
    # Calcula e^(-0,007 * 1440), a fração que sobraria depois de um dia.
    left = np.exp(-0.007 * 1440)
    # Confere que sobraria menos de 0,005% (e mostra as meias-vidas).
    # Se fosse assim, quase nada passaria de um dia para o outro.
    check("se μ for por minuto, com μ = 0,007 sobra menos de 0,005% da contaminação depois de um dia",
          left < 5e-5, f"e^(-0,007 × 1440) = {left:.2e}; meia-vida {np.log(2) / 0.007:.0f} a {np.log(2) / 0.196:.1f} minutos")

    # 4: a conta da prova em Lean, nos dados reais; com atraso de 16 dias, onde β > 0
    # Semanas em risco com mu = 0,007 e atraso de 16 dias.
    # Com 16 dias o beta é positivo; com beta = 0 o teste abaixo seria trivial.
    w = at_risk_weeks(build_weekly(daily, load_exposure("0.007"), delay=16))
    # Ajusta o modelo com fundo com a exposição original.
    # É o lado E da prova em Lean.
    fit = fit_with_background(w)
    # Ajusta o mesmo modelo com a exposição multiplicada por 50.
    # É o lado k * E da prova, com k = 50 (a escala entre 0,196 e 0,007).
    fit_k = fit_with_background(w.assign(exp=w["exp"] * 50))
    # Confere que beta é positivo.
    # Sem isso, multiplicar a exposição não mudaria nada e o teste não provaria nada.
    check("atraso 16 dias, μ = 0,007: β maior que zero (para a conta abaixo valer alguma coisa)", fit["beta"] > 0,
          f"β = {fit['beta']:.3e}")
    # Confere que os dois log-likelihoods são iguais.
    # É o teorema profile_flat do Lean, nos dados reais.
    check("exposição × 50: mesmo log-likelihood", abs(fit["loglik"] - fit_k["loglik"]) < 1e-6,
          f"{fit['loglik']:.6f} e {fit_k['loglik']:.6f}")
    # Confere que o beta com a exposição × 50 é o beta original dividido por 50.
    # É o teorema best_beta_divided_by_k do Lean, nos dados reais.
    check("exposição × 50: β dividido por 50", np.isclose(fit["beta"], 50 * fit_k["beta"], rtol=1e-3),
          f"{fit['beta']:.3e} e 50 × {fit_k['beta']:.3e}")

    # 5: controle negativo, μ verdadeiro = 0,07 e muitos casos
    # A exposição de mu = 0,07, usada para sortear os casos.
    # É o mu "verdadeiro" do controle negativo.
    truth = weeks["0.07"]["exp"].to_numpy()
    # Lista dos resultados de cada simulação.
    # Guarda número de casos, variação do perfil e melhor mu.
    neg = []
    # Repete para cada semente.
    # Cinco simulações independentes.
    for seed in SEEDS:
        # Sorteia casos com mu = 0,07 verdadeiro.
        # Com uns 140 casos, cinco vezes mais que os dados reais.
        cases = simulate_cases(truth, np.random.default_rng(seed))
        # Perfil com os arquivos de todos os mu, com esses casos.
        # Se mu fosse identificável, o pico estaria em 0,07.
        prof = profile_of(cases, weeks)
        # Guarda o número de casos, a variação e o melhor mu.
        # Para o detalhe da conferência.
        neg.append((cases.sum(), prof.max() - prof.min(), prof.idxmax()))
    # Confere que, mesmo assim, o perfil é plano em todas as simulações.
    # Mostra que o problema são os arquivos, não o número de casos.
    check("controle negativo: com μ verdadeiro 0,07 e uns 5 vezes mais casos, o perfil dos arquivos fica plano",
          all(rng_ < THRESHOLD for _, rng_, _ in neg),
          "; ".join(f"{n} casos, variação {rng_:.2f}, melhor μ {best}" for n, rng_, best in neg))

    # 6: controle positivo, exposição por baia (muda de forma com μ) e μ verdadeiro = 0,05
    # Grade de mu para a exposição por baia (por dia).
    # Cobre de decaimento lento a rápido, com 0,05 no meio.
    grid = [0.01, 0.02, 0.03, 0.05, 0.08, 0.13, 0.2, 0.3, 0.5]
    # Semanas em risco com a exposição por baia de cada mu, nas mesmas linhas.
    # Nesse modelo, mu muda a forma da exposição no tempo, não só a escala.
    barn = common_rows({mu: at_risk_weeks(build_weekly(add_barn_exposure(daily, mu))) for mu in grid})
    # A exposição de mu = 0,05, usada para sortear os casos.
    # É o mu "verdadeiro" do controle positivo.
    truth = barn[0.05]["exp"].to_numpy()
    # Lista dos resultados de cada simulação.
    # Guarda casos, variação, melhor mu e o intervalo.
    pos_ctrl = []
    # Repete para cada semente.
    # Cinco simulações independentes.
    for seed in SEEDS:
        # Sorteia casos com mu = 0,05 verdadeiro.
        # Mesmo modelo e mesma escala do controle negativo.
        cases = simulate_cases(truth, np.random.default_rng(seed))
        # Perfil com a exposição por baia de todos os mu.
        # Aqui o pico deveria aparecer perto de 0,05.
        prof = profile_of(cases, barn)
        # Os mu dentro do intervalo de 95% (a menos de 1,92 do máximo).
        # Dão o intervalo de confiança de mu.
        inside = prof[prof >= prof.max() - THRESHOLD].index
        # Guarda casos, variação, melhor mu e os limites do intervalo.
        # Para o detalhe e as conferências abaixo.
        pos_ctrl.append((cases.sum(), prof.max() - prof.min(), prof.idxmax(), min(inside), max(inside)))
    # um intervalo de 95% erra o valor verdadeiro em ~5% das vezes; com 5 sorteios, exigir que
    # acerte em todos seria rígido demais (chance de 77%), então a regra é: pico em todos, melhor
    # μ a no máximo um passo da grade do verdadeiro, e o verdadeiro dentro do intervalo em 4 de 5
    # Texto com o resultado de cada simulação.
    detail = "; ".join(f"{n} casos, variação {rng_:.1f}, melhor μ {b}, IC {lo}-{hi}" for n, rng_, b, lo, hi in pos_ctrl)
    # Confere que todas as simulações têm um pico (variação acima de 1,92).
    # Mostra que o método acha mu quando a exposição carrega essa informação.
    check("controle positivo: com exposição por baia e μ verdadeiro 0,05, o perfil tem pico em todas as simulações",
          all(rng_ > THRESHOLD for _, rng_, _, _, _ in pos_ctrl), detail)
    # Confere que o melhor mu fica a no máximo um passo da grade do verdadeiro.
    # 0,03 e 0,08 são os vizinhos de 0,05 na grade.
    check("controle positivo: melhor μ a no máximo um passo da grade do verdadeiro (0,03 a 0,08)",
          all(0.03 <= b <= 0.08 for _, _, b, _, _ in pos_ctrl))
    # Confere que o intervalo contém 0,05 em pelo menos 4 das 5 simulações.
    # A regra está explicada no comentário acima.
    check("controle positivo: o intervalo de 95% inclui 0,05 em pelo menos 4 de 5 simulações",
          sum(lo <= 0.05 <= hi for _, _, _, lo, hi in pos_ctrl) >= 4,
          f"{sum(lo <= 0.05 <= hi for _, _, _, lo, hi in pos_ctrl)} de 5")

    # Resultado final.
    # Uma linha só, para ver de longe se tudo passou.
    print(f"\n{len(failures)} falha(s)" if failures else "\nTodas as conferências passaram.")
    # Devolve 1 se algo falhou e 0 se tudo passou.
    # O terminal usa esse número para saber se deu certo.
    return 1 if failures else 0


# Roda main só quando o arquivo é executado direto (python -m verify.flat_profile).
# SystemExit passa o 0 ou 1 de main para o terminal.
if __name__ == "__main__":
    raise SystemExit(main())
