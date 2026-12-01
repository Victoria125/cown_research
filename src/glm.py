"""Regressão por avaliação: taxa de transmissão beta, com e sem taxa de fundo lambda0.

Probabilidade de uma vaca saudável virar caso na semana (Chang & de Jong 2023):
    sem fundo:  p = 1 - exp(-beta * exp)                    = GLM binomial, cloglog, offset log(exp)
    com fundo:  p = 1 - exp(-(lambda0 * 7 + beta * exp))
Os dois são ajustados por máxima verossimilhança.
O modelo sem fundo não admite caso com exposição zero, então essas semanas ficam de fora. O
modelo com fundo usa todas e mede, em lambda0, o risco que não vem da exposição no piso.

Uso: python -m src.glm   (grava os resultados em data/processed/glm_*.parquet)
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

from src.barn import add_barn_exposure
from src.daily import build_daily
from src.load import PROCESSED_DIR, load_exposure
from src.weekly import WINDOW_DAYS, build_weekly

# decaimento por dia, de 0.01 a 10, mais o 0.07 do arquivo do Gustavo
# geomspace espalha os valores em escala log, que cobre bem de muito lento a muito rápido.
MU_GRID = np.unique(np.append(np.round(np.geomspace(0.01, 10, 31), 4), 0.07))
# queda no log-likelihood para o IC de 95%: metade do quantil 95% da qui-quadrado com 1 grau.
# É a regra do intervalo por perfil de verossimilhança (1,92).
CI_DROP = chi2.ppf(0.95, 1) / 2  # queda no log-likelihood para o IC de 95%


def at_risk_weeks(weekly: pd.DataFrame, complete: bool = True, unit: str = "cow") -> pd.DataFrame:
    """Semanas em risco com exposição.

    Por vaca (unit="cow"): a vaca estava saudável na véspera (S = 1). Por pata (unit="leg"):
    pelo menos uma pata estava saudável na véspera (legs_at_risk > 0). complete=True exige os
    7 dias de exposição; False soma os dias disponíveis.
    """
    # Escolhe quem está em risco: vaca saudável (S = 1) ou pelo menos uma pata saudável.
    # Só quem estava saudável pode virar caso novo; as duas análises que o Gustavo pediu usam regras diferentes.
    at_risk = weekly["S"].eq(1) if unit == "cow" else weekly["legs_at_risk"].gt(0)
    # Fica só com as semanas em risco que têm pelo menos um dia de exposição.
    # Sem nenhum dia de exposição, a semana não diz nada sobre o efeito da exposição.
    keep = at_risk & weekly["exp_days"].gt(0)
    # Se pedido, exige os 7 dias de exposição na janela.
    # Semanas incompletas teriam a exposição subestimada.
    if complete:
        # Acrescenta a condição de semana completa.
        # &= combina com as condições anteriores.
        keep &= weekly["complete"]
    # Devolve as semanas escolhidas, numeradas de novo.
    # reset_index deixa a numeração contínua para os ajustes.
    return weekly[keep].reset_index(drop=True)


def cases_and_trials(weeks: pd.DataFrame, unit: str = "cow") -> tuple[np.ndarray, np.ndarray]:
    """Casos novos e unidades em risco de cada semana: (C, 1) por vaca, (Ct, legs_at_risk) por pata.

    Por pata, as duas patas recebem a mesma exposição da vaca (reunião de 24/11).
    """
    # Por vaca: o caso é C e há uma unidade em risco por semana.
    # É a regressão binomial com uma tentativa por linha.
    if unit == "cow":
        # Pega a coluna C como vetor numérico.
        # O numpy é bem mais rápido nas contas da verossimilhança.
        c = weeks["C"].to_numpy()
        # Devolve os casos e um vetor de 1 (uma vaca por linha).
        # ones_like faz um vetor do mesmo tamanho e tipo de c.
        return c, np.ones_like(c)
    # Por pata: o caso é o número de patas novas e as tentativas são as patas em risco.
    # A binomial com n = 1 ou 2 conta cada pata, com a mesma exposição da vaca.
    return weeks["Ct"].to_numpy(), weeks["legs_at_risk"].to_numpy()


def _loglik(lambda0: float, beta: float, c: np.ndarray, exp: np.ndarray, n: np.ndarray | None = None) -> float:
    """Log-verossimilhança binomial: c casos entre n unidades em risco (n = 1 por vaca).

    Em escala log, para não zerar com exposições muito pequenas.
    """
    # Se n não foi dado, cada linha é uma vaca (n = 1).
    # Assim a mesma função serve para vaca e para pata.
    n = np.ones_like(c) if n is None else n
    # Ignora o aviso de log(0), que aparece quando lambda0 ou a exposição são zero.
    # log(0) = -infinito é o valor certo aqui, e logaddexp lida com ele.
    with np.errstate(divide="ignore"):
        # Calcula o log do risco da semana: log(lambda0 * 7 + beta * exp), sem sair da escala log.
        # logaddexp soma dois números a partir dos logs, sem estourar com exposições como 1e-300.
        log_hazard = np.logaddexp(np.log(lambda0 * WINDOW_DAYS), np.log(beta) + np.log(exp))
    # Volta o risco para a escala normal.
    # É usado no termo das unidades que não viraram caso.
    hazard = np.exp(log_hazard)
    # log(1 - e^-h), que vira log(h) quando h é muito pequeno
    # Marca os riscos muito pequenos, onde 1 - e^-h perde precisão no computador.
    small = hazard < 1e-8
    # log da probabilidade de caso: log(h) para h pequeno e log(1 - e^-h) para os outros.
    # expm1 calcula e^x - 1 com precisão; o where interno evita fazer a conta com h minúsculo.
    log_p = np.where(small, log_hazard, np.log(-np.expm1(-np.where(small, 1.0, hazard))))
    # Marca as linhas com pelo menos um caso.
    # Só elas entram no termo log(p); as outras dariam 0 * log(p), que pode ser 0 * -infinito.
    case = c > 0
    # Soma: casos vezes log(p), menos as unidades sem caso vezes o risco (que é -log(1 - p)).
    # É a log-verossimilhança binomial escrita para o modelo de risco 1 - e^-h.
    return (c[case] * log_p[case]).sum() - ((n - c) * hazard).sum()


def fit_without_background(weeks: pd.DataFrame, unit: str = "cow") -> dict:
    """O GLM cloglog com offset log(exp) do artigo, só nas semanas com exposição > 0.

    Ajustado por máxima verossimilhança direta (mesmo resultado do GLM), porque o GLM do
    statsmodels estoura com exposições muito pequenas; IC de beta por perfil.
    """
    # Fica só com as semanas com exposição maior que zero.
    # Sem fundo, uma semana com exposição zero tem p = 0, e um caso nela daria verossimilhança zero.
    used = weeks[weeks["exp"] > 0]
    # Pega os casos e as unidades em risco dessas semanas.
    # cases_and_trials trata vaca e pata do mesmo jeito.
    c, n = cases_and_trials(used, unit)
    # Pega a exposição como vetor numérico.
    # numpy deixa as contas rápidas.
    exp = used["exp"].to_numpy()
    # Função que dá a log-verossimilhança para um log(beta), com lambda0 = 0.
    # Trabalhar com log(beta) mantém beta positivo e deixa a busca estável.
    loglik_of = lambda log_beta: _loglik(0.0, np.exp(log_beta), c, exp, n)
    # Procura o log(beta) que maximiza a verossimilhança entre -60 e 10.
    # minimize_scalar com limites é simples e seguro para um parâmetro só.
    best = minimize_scalar(lambda lb: -loglik_of(lb), bounds=(-60, 10), method="bounded",
                           options={"xatol": 1e-9})
    # Guarda a melhor log-verossimilhança (o mínimo foi do negativo).
    # É o número que entra no AIC e no perfil sobre mu.
    loglik = -best.fun
    # Função que é positiva dentro do IC de 95% e zero na borda.
    # brentq acha onde ela cruza o zero, de um lado e do outro do melhor beta.
    above = lambda lb: loglik_of(lb) - (loglik - CI_DROP)
    # Devolve os resultados num dicionário, uma entrada por medida.
    # Um formato fixo deixa juntar vários ajustes numa tabela só.
    return {
        "model": "sem fundo", "unit": unit, "weeks": len(used), "cases": int(c.sum()),
        "beta": np.exp(best.x),
        "beta_low": np.exp(brentq(above, -60, best.x)),
        "beta_high": np.exp(brentq(above, best.x, 10)),
        "lambda0": np.nan, "loglik": loglik, "aic": -2 * loglik + 2,
        "p_exposure": np.nan,
    }


def _profile_beta(beta: float, c: np.ndarray, exp: np.ndarray, n: np.ndarray | None = None) -> float:
    """Melhor log-likelihood com beta fixo, escolhendo lambda0."""
    # Com beta fixo, procura o log(lambda0) que dá a maior verossimilhança.
    # É o "perfil": para cada beta, o melhor que lambda0 consegue fazer.
    best = minimize_scalar(
        lambda log_l0: -_loglik(np.exp(log_l0), beta, c, exp, n), bounds=(-25, 5), method="bounded",
    )
    # Devolve a melhor log-verossimilhança para esse beta.
    # O IC de beta é onde esse valor fica a menos de 1,92 do máximo.
    return -best.fun


def fit_with_background(weeks: pd.DataFrame, unit: str = "cow") -> dict:
    """Máxima verossimilhança de lambda0 e beta; IC de beta por perfil de verossimilhança.

    p_exposure é o teste da razão de verossimilhança contra o modelo só com lambda0
    (beta = 0): diz se a exposição explica alguma coisa além do risco de fundo.
    """
    # Pega os casos e as unidades em risco.
    # Funciona para vaca e para pata.
    c, n = cases_and_trials(weeks, unit)
    # Pega a exposição como vetor numérico.
    # numpy deixa as contas rápidas.
    exp = weeks["exp"].to_numpy()
    # Proporção de casos: casos divididos pelas unidades em risco.
    # Serve de chute inicial e para o modelo sem exposição (beta = 0).
    rate = c.sum() / n.sum()
    # Chute inicial: todo o risco no fundo, e um beta que daria a mesma proporção pela exposição média.
    # Começar perto da resposta ajuda o Nelder-Mead a não parar num ponto ruim.
    start = [np.log(-np.log(1 - rate) / WINDOW_DAYS), np.log(rate / max(exp.mean(), 1e-12))]
    # Procura log(lambda0) e log(beta) que maximizam a verossimilhança.
    # Nelder-Mead não precisa de derivadas e funciona bem com dois parâmetros.
    fit = minimize(lambda p: -_loglik(*np.exp(p), c, exp, n), start, method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    # Volta os parâmetros da escala log para a normal.
    # A escala log foi usada só para manter os dois positivos durante a busca.
    lambda0, beta = np.exp(fit.x)
    # Guarda a melhor log-verossimilhança encontrada.
    # É o valor do perfil sobre mu e a base do teste de beta = 0.
    loglik = -fit.fun

    # Log-verossimilhança do modelo só com fundo (beta = 0), que tem fórmula fechada.
    # Com risco constante, o melhor p é a proporção de casos.
    null = c.sum() * np.log(rate) + (n - c).sum() * np.log(1 - rate)
    # Se a busca ficou abaixo do modelo nulo, o melhor beta é exatamente zero.
    # Na escala log, beta = 0 é -infinito, então a busca nunca chega lá sozinha.
    if loglik < null:  # o ótimo está em beta = 0
        # Usa a solução exata com beta = 0.
        # lambda0 é o que dá a proporção de casos em 7 dias.
        lambda0, beta, loglik = -np.log(1 - rate) / WINDOW_DAYS, 0.0, null
    # Estatística da razão de verossimilhança (nunca negativa).
    # Mede quanto a exposição melhora o ajuste em relação ao fundo sozinho.
    lr = max(2 * (loglik - null), 0)

    # Valor mínimo da verossimilhança para estar dentro do IC de 95%.
    # É o máximo menos 1,92.
    target = loglik - CI_DROP
    # Função positiva dentro do IC e zero na borda, usando o perfil de beta.
    # brentq acha os zeros, que são as bordas do intervalo.
    above = lambda b: _profile_beta(b, c, exp, n) - target
    # Borda de baixo: 0 se beta = 0 ou se 0 já está dentro do IC; senão, o zero entre 0 e beta.
    # beta não pode ser negativo, então o intervalo começa em 0 no máximo.
    low = 0.0 if beta == 0 or above(0.0) > 0 else brentq(above, 0.0, beta)
    # Começa a procurar a borda de cima a partir do próprio beta.
    # max com 1e-12 evita começar em zero, onde dobrar não sairia do lugar.
    high = max(beta, 1e-12)
    # Dobra o valor até sair do IC.
    # Assim sabemos que a borda de cima está entre high/2 e high.
    while above(high) > 0:
        # Dobra a borda candidata.
        # Dobrar acha o intervalo em poucos passos, mesmo para valores muito grandes.
        high *= 2
    # Acha a borda de cima exata entre o último valor dentro e o primeiro fora.
    # brentq precisa de um intervalo com sinais opostos, que o laço acima garantiu.
    high = brentq(above, max(beta, high / 2), high)
    # Devolve os resultados num dicionário, no mesmo formato do modelo sem fundo.
    # p_exposure usa metade da qui-quadrado porque beta = 0 está na borda (beta não pode ser negativo).
    return {
        "model": "com fundo", "unit": unit, "weeks": len(c), "cases": int(c.sum()),
        "beta": beta, "beta_low": low, "beta_high": high, "lambda0": lambda0,
        "loglik": loglik, "aic": -2 * loglik + 4,
        "p_exposure": chi2.sf(lr, 1) / 2,  # beta >= 0: metade da chi2(1)
    }


def fit_both(weeks: pd.DataFrame, positive_rows: np.ndarray | None = None) -> pd.DataFrame:
    """Os dois modelos nas mesmas semanas. positive_rows fixa as semanas do modelo sem fundo."""
    # Escolhe as semanas do modelo sem fundo: todas, ou só as marcadas em positive_rows.
    # No perfil sobre mu, as semanas precisam ser as mesmas para todos os mu.
    without = weeks if positive_rows is None else weeks[positive_rows]
    # Ajusta os dois modelos e junta numa tabela de duas linhas.
    # Ter os dois lado a lado facilita comparar.
    return pd.DataFrame([fit_without_background(without), fit_with_background(weeks)])


def barn_profile(daily: pd.DataFrame, mus=MU_GRID, complete: bool = True) -> pd.DataFrame:
    """Ajusta os dois modelos com a exposição por baia para cada mu.

    As semanas são as mesmas para todo mu. No modelo sem fundo, entram só as semanas com
    exposição > 0 em todos os mu, para os AIC serem comparáveis.
    """
    # Para cada mu, calcula a exposição por baia e monta as semanas em risco.
    # Um dicionário mu -> semanas deixa ajustar todos os mu do mesmo jeito.
    weeks = {mu: at_risk_weeks(build_weekly(add_barn_exposure(daily, mu)), complete) for mu in mus}
    # Pega a lista de vaca e data de cada mu.
    # Serve para conferir que as semanas são as mesmas em todos.
    keys = [w[["Agent", "date"]] for w in weeks.values()]
    # Para se as semanas mudarem entre os mu.
    # Log-verossimilhanças só são comparáveis com os mesmos dados.
    assert all(k.equals(keys[0]) for k in keys), "semanas diferentes entre os mu"
    # Marca as semanas com exposição positiva em todos os mu.
    # O modelo sem fundo usa só essas, para que seja o mesmo conjunto em todos os mu.
    positive = np.logical_and.reduce([w["exp"].to_numpy() > 0 for w in weeks.values()])
    # Ajusta os dois modelos para cada mu e anota o mu em cada linha.
    # assign(mu=...) deixa saber de qual mu veio cada resultado.
    fits = [fit_both(w, positive).assign(mu=mu) for mu, w in weeks.items()]
    # Junta tudo numa tabela só.
    # ignore_index renumera as linhas de 0 em diante.
    return pd.concat(fits, ignore_index=True)


def pedvis_fits(mu="0.07") -> pd.DataFrame:
    """Os dois modelos com a exposição do PeDViS-BDD, com semanas completas e com os dias disponíveis."""
    # Monta a tabela semanal com a exposição do PeDViS-BDD do mu pedido.
    # Passa o arquivo de exposição inteiro para a janela não perder dias fora do diário.
    weekly = build_weekly(build_daily(mu), load_exposure(mu))
    # Ajusta os dois modelos com semanas completas e com os dias disponíveis.
    # Comparar os dois mostra quanto a exposição que falta muda o resultado.
    fits = [
        fit_both(at_risk_weeks(weekly, complete)).assign(weeks_used=label)
        for complete, label in [(True, "7 dias de exposição"), (False, "dias disponíveis")]
    ]
    # Junta tudo numa tabela e anota o mu.
    # float(mu) guarda o mu como número, para ordenar e comparar.
    return pd.concat(fits, ignore_index=True).assign(mu=float(mu))


def main():
    # Cria a pasta data/processed se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Ajusta os modelos com a exposição do PeDViS-BDD para mu = 0,07.
    # É o arquivo que o Gustavo mandou primeiro.
    pedvis = pedvis_fits("0.07")
    # Grava os resultados em Parquet.
    # Parquet guarda os tipos e é o formato de dados do projeto.
    pedvis.to_parquet(PROCESSED_DIR / "glm_pedvis_mu0.07.parquet", index=False)
    # Ajusta os modelos com a exposição por baia para todos os mu da grade.
    # É o caminho independente (Chang & de Jong) testado enquanto os arquivos não chegavam.
    profile = barn_profile(build_daily("0.07"))
    # Grava o perfil por baia em Parquet.
    # Fica salvo para os gráficos e para a comparação com o R.
    profile.to_parquet(PROCESSED_DIR / "glm_barn_profile.parquet", index=False)

    # Ajusta temporariamente o jeito de mostrar tabelas no terminal.
    # Linhas largas e 4 algarismos deixam a tabela legível.
    with pd.option_context("display.width", 160, "display.float_format", "{:.4g}".format):
        # Mostra os resultados do PeDViS-BDD.
        # É o resumo rápido para quem roda o comando.
        print("PeDViS-BDD, mu = 0.07\n", pedvis)
        # Pega, para cada modelo, a linha de menor AIC (o melhor mu).
        # idxmin dentro de cada grupo dá a linha certa de cada modelo.
        best = profile.loc[profile.groupby("model")["aic"].idxmin()]
        # Mostra o melhor mu de cada modelo por baia.
        # Resume o perfil numa linha por modelo.
        print("\nModelo por baia, melhor mu por AIC\n", best)


# Roda main só quando o arquivo é executado direto (python -m src.glm).
# Quando outro módulo importa as funções, nada roda sozinho.
if __name__ == "__main__":
    main()
