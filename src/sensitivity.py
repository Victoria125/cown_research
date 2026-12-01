"""Definição de caso novo, atraso entre infecção e lesão, e análises de sensibilidade.

Tudo com a exposição do PeDViS-BDD (mu = 0.07) e o modelo com fundo de src/glm.py:
    p = 1 - exp(-(lambda0 * 7 + beta * exp))

- Definição de caso (min_healthy = k): um caso novo só conta se a vaca estava saudável nas k
  avaliações anteriores. Com k = 1 é a definição original; com k >= 2, uma única avaliação
  saudável entre duas infectadas não basta (a lesão pode só ter oscilado).
- Atraso (delay = L): a janela de exposição são os 7 dias que terminam L dias antes da
  avaliação. L é estimado por máxima verossimilhança, nas mesmas semanas para todo L, com
  intervalo de confiança pelo perfil. Como L é escolhido pelos dados, o teste da exposição
  usa uma permutação do máximo sobre todos os L.
- Incerteza por vaca: as semanas da mesma vaca não são independentes, então os intervalos
  de beta e de L vêm de um bootstrap que sorteia vacas (e reescolhe L em cada sorteio).

Uso: python -m src.sensitivity   (grava data/processed/sensitivity_*.parquet)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

from src.daily import build_daily
from src.glm import CI_DROP, WINDOW_DAYS, at_risk_weeks, fit_with_background, fit_without_background
from src.load import PROCESSED_DIR, load_exposure
from src.weekly import build_weekly

# Definições de caso testadas: 1, 2 ou 3 avaliações saudáveis antes do caso.
# Mostra se o resultado depende de casos que podem ser a mesma lesão voltando.
MIN_HEALTHY = (1, 2, 3)
# Atrasos testados, de 0 a 21 dias.
# Cobre o tempo de incubação descrito na literatura (14 a 18 dias) com folga dos dois lados.
DELAYS = range(0, 22)                     # 0 a 21 dias de atraso
# Vacas em que LA/RA e S/I/NC discordam no arquivo original.
# A análise é refeita sem elas para ver se o resultado depende desses dados duvidosos.
CONTRADICTORY_COWS = [2611, 2678, 4065]   # LA/RA e S/I/NC discordam no arquivo (verify/audit.py)


def null_loglik(c: np.ndarray) -> float:
    # Proporção de casos (o melhor p quando o risco é constante).
    # É a estimativa de máxima verossimilhança do modelo sem exposição.
    rate = c.mean()
    # Log-verossimilhança binomial com essa proporção.
    # É a base contra a qual o modelo com exposição é comparado.
    return c.sum() * np.log(rate) + (len(c) - c.sum()) * np.log(1 - rate)


def fit_background_fast(c: np.ndarray, exp: np.ndarray) -> tuple[float, float, float]:
    """Máxima verossimilhança do modelo com fundo, sem intervalos: (loglik, lambda0, beta).

    Usada nas permutações e no bootstrap, onde fit_with_background seria lento demais.
    Se o ótimo for beta = 0, devolve o modelo só com lambda0.
    """
    # A log-verossimilhança é côncava em (lambda0, beta): o hazard é linear nos dois e
    # log(1 - e^-h) é côncavo. Então há um único máximo e um otimizador com gradiente e
    # limites >= 0 basta. Os parâmetros são reescalados para ficarem perto de 1.
    # Marca as linhas que são caso.
    # As duas partes da verossimilhança tratam casos e não casos de forma diferente.
    case = c == 1
    # Proporção de casos.
    # Serve para pôr os parâmetros numa escala perto de 1.
    rate = c.mean()
    # lambda0 do modelo sem exposição (todo o risco no fundo).
    # É a unidade da escala de lambda0 dentro do otimizador.
    lambda_null = -np.log(1 - rate) / WINDOW_DAYS
    # Risco semanal do modelo sem exposição.
    # Multiplica os parâmetros reescalados para voltar ao risco de verdade.
    h_scale = lambda_null * WINDOW_DAYS
    # Exposição dividida pela média (média 1).
    # Com números perto de 1, o otimizador converge melhor; max evita dividir por zero.
    x = exp / max(exp.mean(), 1e-300)  # exposição com média 1

    def nll_and_grad(p):
        # Risco semanal de cada linha com os parâmetros reescalados p[0] (fundo) e p[1] (exposição).
        # É o mesmo modelo de src/glm.py, só que numa escala mais estável.
        h = h_scale * (p[0] + p[1] * x)
        # Derivada do termo de cada linha em relação a h: 1/(e^h - 1) para caso, -1 para não caso.
        # Dar o gradiente exato deixa o L-BFGS-B rápido e preciso.
        dh = np.where(case, 1 / np.expm1(h), -1.0)
        # Log-verossimilhança: log(1 - e^-h) nos casos menos h nos não casos.
        # expm1 mantém a precisão quando h é pequeno.
        value = np.sum(np.log(-np.expm1(-h[case]))) - np.sum(h[~case])
        # Devolve o negativo do valor e do gradiente (o otimizador minimiza).
        # A regra da cadeia multiplica por h_scale e por x no parâmetro da exposição.
        return -value, -h_scale * np.array([dh.sum(), (dh * x).sum()])

    # Minimiza com gradiente e limites: fundo > 0 e beta >= 0.
    # L-BFGS-B aceita limites, o que permite beta exatamente 0 sem truque de escala log.
    fit = minimize(nll_and_grad, [1.0, 0.1], jac=True, method="L-BFGS-B",
                   bounds=[(1e-9, None), (0.0, None)], options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500})
    # Log-verossimilhança do modelo sem exposição.
    # Se o ajuste não superar esse valor, o melhor beta é zero.
    null = null_loglik(c)
    # Se a exposição não melhora o ajuste (ou beta ficou em zero), usa o modelo sem exposição.
    # A pequena folga (1e-9) evita chamar de melhora um ganho que é só arredondamento.
    if -fit.fun <= null + 1e-9 or fit.x[1] <= 0:
        # Devolve o modelo só com fundo: beta = 0.
        # É a solução exata nesse caso.
        return null, lambda_null, 0.0
    # Devolve a log-verossimilhança e os parâmetros na escala original.
    # Desfaz a reescala: lambda0 vezes lambda_null, beta vezes h_scale dividido pela exposição média.
    return -fit.fun, float(fit.x[0] * lambda_null), float(fit.x[1] * h_scale / max(exp.mean(), 1e-300))


def weeks_by_delay(daily, exposure, min_healthy, delays=DELAYS) -> dict:
    """Semanas em risco com a janela de cada atraso, todas nas mesmas linhas.

    Usa só as semanas com exposição em todos os atrasos, para as verossimilhanças serem
    comparáveis entre atrasos.
    """
    # Monta a tabela semanal para cada atraso.
    # Cada atraso empurra a janela de exposição para trás.
    tables = {L: build_weekly(daily, exposure, min_healthy=min_healthy, delay=L) for L in delays}
    # Fica, em cada atraso, com as semanas em risco que têm exposição.
    # Só elas entram no modelo.
    tables = {L: w[(w["S"] == 1) & (w["exp_days"] > 0)] for L, w in tables.items()}
    # Começa sem lista de semanas comuns.
    # O primeiro atraso do laço vira o ponto de partida.
    keys = None
    # Cruza as semanas de todos os atrasos.
    # Só ficam as que existem em todos.
    for w in tables.values():
        # Na primeira tabela pega as semanas; nas outras, cruza com as que já estão.
        # merge sem "how" faz a interseção.
        keys = w[["Agent", "date"]] if keys is None else keys.merge(w[["Agent", "date"]])
    # Devolve cada tabela reduzida às semanas comuns, na mesma ordem.
    # Mesmas semanas em todos os atrasos deixam as verossimilhanças comparáveis.
    return {L: keys.merge(w, on=["Agent", "date"]).reset_index(drop=True) for L, w in tables.items()}


def delay_profile(weeks: dict, n_perm: int = 300, seed: int = 1) -> tuple[pd.DataFrame, dict]:
    """Perfil da verossimilhança em L, IC de 95% de L e teste da exposição corrigido pela escolha de L."""
    # Os casos são os mesmos em todos os atrasos; pega os do primeiro.
    # Só a exposição muda com o atraso.
    cases = next(iter(weeks.values()))["C"].to_numpy()
    # A exposição de cada atraso como vetor numérico.
    # numpy deixa os ajustes rápidos.
    exps = {L: w["exp"].to_numpy() for L, w in weeks.items()}
    # Log-verossimilhança sem exposição.
    # Base do teste da razão de verossimilhança.
    null = null_loglik(cases)
    # Lista dos resultados de cada atraso.
    # Vira a tabela do perfil.
    rows = []
    # Ajusta o modelo para cada atraso.
    # Cada ajuste é um ponto do perfil em L.
    for L, e in exps.items():
        # Ajuste rápido do modelo com fundo.
        # Sem intervalos, porque aqui só importa o máximo.
        ll, l0, beta = fit_background_fast(cases, e)
        # Guarda o atraso, o ajuste e a estatística de razão de verossimilhança.
        # lr mede quanto a exposição desse atraso melhora o ajuste.
        rows.append({"delay": L, "loglik": ll, "lambda0": l0, "beta": beta, "lr": 2 * (ll - null)})
    # Junta os resultados numa tabela.
    # Uma linha por atraso.
    prof = pd.DataFrame(rows)
    # O atraso de maior log-verossimilhança.
    # É a estimativa de L.
    best = prof.loc[prof["loglik"].idxmax()]
    # Os atrasos a menos de 1,92 do máximo.
    # São o IC de 95% de L, pelo perfil.
    inside = prof[prof["loglik"] >= best["loglik"] - CI_DROP]
    # A maior estatística entre todos os atrasos.
    # É a estatística observada do teste corrigido.
    observed = prof["lr"].max()

    # Gerador de números aleatórios com semente fixa.
    # A semente faz o teste dar o mesmo resultado a cada rodada.
    rng = np.random.default_rng(seed)
    # Conta quantas permutações empatam ou superam o observado.
    # Essa contagem dá o p-valor.
    beat = 0
    # Repete n_perm vezes.
    # 300 permutações dão um p-valor com precisão de cerca de 0,003.
    for _ in range(n_perm):
        # Embaralha quais semanas são casos.
        # Quebra a ligação entre exposição e caso, mantendo o número de casos.
        perm = rng.permutation(cases)
        # Log-verossimilhança sem exposição com os casos embaralhados.
        # É igual à original (mesmo número de casos), mas calcular deixa o código claro.
        perm_null = null_loglik(perm)
        # Se o melhor atraso dos dados embaralhados for tão bom quanto o real, conta.
        # Tomar o máximo sobre todos os atrasos corrige por termos escolhido o melhor L.
        if max(2 * (fit_background_fast(perm, e)[0] - perm_null) for e in exps.values()) >= observed - 1e-9:
            # Soma um.
            # Conta as permutações pelo menos tão extremas quanto o observado.
            beat += 1
    # Resumo do perfil e do teste num dicionário.
    # Um formato fixo deixa juntar todas as definições de caso numa tabela.
    summary = {
        "weeks": len(cases), "cases": int(cases.sum()),
        "best_delay": int(best["delay"]), "delay_low": int(inside["delay"].min()), "delay_high": int(inside["delay"].max()),
        "beta": best["beta"], "lr": observed,
        "p_best_delay": chi2.sf(observed, 1) / 2,               # como se L fosse fixado antes
        "p_corrected": (beat + 1) / (n_perm + 1),                # corrigido pela escolha de L
        "dAIC_vs_constant": -observed + 2 + 2,                   # +2 do beta e +2 por estimar L
    }
    # Devolve o perfil e o resumo.
    # O perfil vira o gráfico; o resumo vira a tabela.
    return prof, summary


def cow_bootstrap(weeks: dict, n_boot: int = 200, seed: int = 2) -> dict:
    """Bootstrap por vaca: sorteia vacas com reposição, reescolhe L e reestima beta."""
    # Tabela do primeiro atraso (as linhas são as mesmas em todos).
    # Dela saem as vacas e os casos.
    first = next(iter(weeks.values()))
    # A vaca de cada linha.
    # O sorteio é por vaca, não por linha.
    cows = first["Agent"].to_numpy()
    # A lista das vacas, sem repetir.
    # É de onde o bootstrap sorteia.
    unique = np.unique(cows)
    # Para cada vaca, as posições das linhas dela.
    # Guardar isso antes deixa cada sorteio rápido.
    rows_of = {a: np.flatnonzero(cows == a) for a in unique}
    # Os casos como vetor.
    # São os mesmos em todos os atrasos.
    cases = first["C"].to_numpy()
    # A exposição de cada atraso como vetor.
    # Cada sorteio reajusta todos os atrasos.
    exps = {L: w["exp"].to_numpy() for L, w in weeks.items()}
    # Gerador aleatório com semente fixa.
    # Deixa o bootstrap reproduzível.
    rng = np.random.default_rng(seed)
    # Listas para o melhor atraso e o beta de cada sorteio.
    # Os percentis delas dão os intervalos.
    delays, betas = [], []
    # Repete n_boot vezes.
    # 200 sorteios bastam para percentis de 2,5% e 97,5%.
    for _ in range(n_boot):
        # Sorteia vacas com reposição e junta as linhas de cada vaca sorteada.
        # Sortear vacas inteiras respeita a dependência entre semanas da mesma vaca.
        idx = np.concatenate([rows_of[a] for a in rng.choice(unique, len(unique), replace=True)])
        # Os casos do sorteio.
        # Mesma ordem das linhas sorteadas.
        c = cases[idx]
        # Se o sorteio não tem nenhum caso, pula.
        # Sem casos não dá para ajustar o modelo.
        if c.sum() == 0:
            # Vai para o próximo sorteio.
            # Esse sorteio não entra no resultado.
            continue
        # Ajusta o modelo para cada atraso no sorteio.
        # Reescolher L em cada sorteio inclui a incerteza da escolha do atraso.
        fits = {L: fit_background_fast(c, e[idx]) for L, e in exps.items()}
        # O atraso de maior log-verossimilhança nesse sorteio.
        # É a estimativa de L do sorteio.
        L = max(fits, key=lambda k: fits[k][0])
        # Guarda o atraso escolhido.
        # Para o intervalo de L.
        delays.append(L)
        # Guarda o beta desse atraso.
        # Para o intervalo de beta.
        betas.append(fits[L][2])
    # Transforma as listas em vetores.
    # numpy calcula os percentis direto.
    betas, delays = np.array(betas), np.array(delays)
    # Devolve os intervalos de 95% e a fração de sorteios com beta = 0.
    # Essa fração mostra o quanto o efeito da exposição é frágil.
    return {
        "boot": len(betas),
        "delay_boot_low": int(np.percentile(delays, 2.5)), "delay_boot_high": int(np.percentile(delays, 97.5)),
        "beta_boot_low": float(np.percentile(betas, 2.5)), "beta_boot_high": float(np.percentile(betas, 97.5)),
        "share_beta_zero": float(np.mean(betas < 1e-12)),
    }


def case_definition_table(daily, exposure) -> pd.DataFrame:
    """Os modelos com a janela original (1 a 7 dias antes) para cada definição de caso."""
    # Lista dos resultados.
    # Vira a tabela no final.
    rows = []
    # Para cada definição de caso (1, 2 ou 3 avaliações saudáveis antes).
    # Mostra se o resultado muda com uma definição mais rígida.
    for k in MIN_HEALTHY:
        # Monta a tabela semanal com essa definição.
        # min_healthy muda quem conta como em risco.
        weekly = build_weekly(daily, exposure, min_healthy=k)
        # Com semanas completas e com os dias disponíveis.
        # Mostra o efeito da exposição que falta.
        for complete, label in [(True, "7 dias de exposição"), (False, "dias disponíveis")]:
            # Semanas em risco com exposição.
            # São as linhas do modelo.
            weeks = at_risk_weeks(weekly, complete)
            # Ajusta os dois modelos.
            # O com fundo é o principal; o sem fundo é o do artigo.
            bg, nb = fit_with_background(weeks), fit_without_background(weeks)
            # Os casos como vetor.
            # Para a verossimilhança sem exposição.
            c = weeks["C"].to_numpy()
            # Guarda uma linha com os resultados.
            # dAIC compara com o modelo de risco constante (negativo = exposição ajuda).
            rows.append({
                "min_healthy": k, "weeks_used": label, "weeks": len(weeks), "cases": int(c.sum()),
                "beta_without_background": nb["beta"], "beta": bg["beta"], "beta_low": bg["beta_low"],
                "beta_high": bg["beta_high"], "lambda0": bg["lambda0"], "p_exposure": bg["p_exposure"],
                "dAIC_vs_constant": bg["aic"] - (-2 * null_loglik(c) + 2),
            })
    # Devolve a tabela.
    # Uma linha por definição de caso e tipo de semana.
    return pd.DataFrame(rows)


def delay_table(daily, exposure, n_perm=300, n_boot=200) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perfil do atraso e resumo para cada definição de caso (e sem as vacas contraditórias)."""
    # Listas para os resumos e os perfis.
    # Viram duas tabelas no final.
    summaries, profiles = [], []
    # Para cada definição de caso.
    # O atraso é estimado de novo em cada uma.
    for k in MIN_HEALTHY:
        # Semanas de todos os atrasos, nas mesmas linhas.
        # Necessário para comparar os atrasos.
        all_weeks = weeks_by_delay(daily, exposure, k)
        # Com todas as vacas e sem as três contraditórias.
        # Mostra se o resultado depende delas.
        for drop in (False, True):
            # Começa com todas as vacas.
            # O if abaixo tira as contraditórias quando pedido.
            weeks = all_weeks
            # Se for para tirar as vacas contraditórias...
            # ... filtra as linhas delas em todos os atrasos.
            if drop:
                # Tira as três vacas e renumera as linhas.
                # isin marca as linhas dessas vacas; ~ inverte.
                weeks = {L: w[~w["Agent"].isin(CONTRADICTORY_COWS)].reset_index(drop=True) for L, w in all_weeks.items()}
            # Perfil do atraso e teste corrigido.
            # É a análise principal do atraso.
            prof, summary = delay_profile(weeks, n_perm=n_perm)
            # Acrescenta os intervalos do bootstrap por vaca ao resumo.
            # |= junta os dois dicionários.
            summary |= cow_bootstrap(weeks, n_boot=n_boot)
            # Rótulo da definição de caso e do filtro.
            # Vai em cada linha para saber de onde veio.
            label = {"min_healthy": k, "without_contradictory_cows": drop}
            # Guarda o resumo com o rótulo.
            # | junta os dicionários.
            summaries.append(label | summary)
            # Guarda o perfil com o rótulo.
            # assign(**label) cria as colunas do rótulo.
            profiles.append(prof.assign(**label))
            # Mostra o andamento no terminal.
            # A análise demora uns 20 minutos; flush mostra na hora.
            print(f"min_healthy={k}, sem vacas contraditórias={drop}: atraso {summary['best_delay']} dias, "
                  f"p corrigido {summary['p_corrected']:.3f}", flush=True)
    # Devolve o resumo e os perfis.
    # ignore_index renumera as linhas do perfil.
    return pd.DataFrame(summaries), pd.concat(profiles, ignore_index=True)


def main():
    # Monta o diário e lê a exposição de mu = 0,07.
    # É o arquivo em que as análises de sensibilidade foram feitas.
    daily, exposure = build_daily("0.07"), load_exposure("0.07")
    # Tabela das definições de caso.
    # Janela original, sem atraso.
    cases = case_definition_table(daily, exposure)
    # Resumo e perfil do atraso.
    # É a parte demorada.
    summary, profile = delay_table(daily, exposure)
    # Cria a pasta data/processed se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Grava a tabela das definições de caso.
    # Parquet é o formato de dados do projeto.
    cases.to_parquet(PROCESSED_DIR / "sensitivity_case_definition.parquet", index=False)
    # Grava o resumo do atraso.
    # É a tabela comparada com o R.
    summary.to_parquet(PROCESSED_DIR / "sensitivity_delay.parquet", index=False)
    # Grava o perfil do atraso.
    # É a base do gráfico do atraso.
    profile.to_parquet(PROCESSED_DIR / "sensitivity_delay_profile.parquet", index=False)
    # Ajusta temporariamente o jeito de mostrar tabelas.
    # Linhas largas e 4 algarismos.
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        # Mostra a tabela das definições de caso.
        # Resumo rápido no terminal.
        print("Definição de caso, janela original\n", cases)
        # Mostra o resumo do atraso.
        # Resumo rápido no terminal.
        print("\nAtraso estimado\n", summary)


# Roda main só quando o arquivo é executado direto (python -m src.sensitivity).
# Quando outro módulo importa as funções, nada roda sozinho.
if __name__ == "__main__":
    main()
