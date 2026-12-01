"""Exposição por baia (ambiente homogêneo), pelo método de Chang & de Jong (2023).

Cada baia tem uma contaminação E que cresce com as vacas infectadas e decai à taxa mu
(por dia). A exposição é escalada para que uma vaca infectada num ambiente limpo gere
exposição 1 no primeiro dia, qualquer que seja mu (eq. 2 e 3 do artigo, com tau = 1 dia).

Diferente do PeDViS-BDD, não usa a posição das vacas: toda vaca da baia recebe a mesma
exposição no dia, dividida pelo número de vacas da baia (beta * E * S / N).
"""

import numpy as np
import pandas as pd


def shedding_rate(mu: float) -> float:
    """phi(mu) = mu^2 / (mu - 1 + e^-mu), a escala do artigo (seção 2.2)."""
    # Calcula a fórmula do artigo direto.
    # Com essa escala, mu muda a forma da exposição no tempo, mas não o total de um dia de uma vaca.
    return mu**2 / (mu - 1 + np.exp(-mu))


def barn_exposure_series(infected: np.ndarray, mu: float) -> np.ndarray:
    """Exposição de cada dia numa baia, dado o número de vacas infectadas em cada dia.

    A baia começa em equilíbrio com as infectadas do primeiro dia, porque já havia vacas
    infectadas antes do início dos dados.
    """
    # Escala de eliminação para este mu.
    # É calculada uma vez só, fora do laço dos dias.
    phi = shedding_rate(mu)
    # Fração da contaminação que sobra de um dia para o outro.
    # É o decaimento exponencial com taxa mu por dia.
    decay = np.exp(-mu)
    # Média da fração que sobra ao longo de um dia (integral de e^-mu*t de 0 a 1).
    # Converte a contaminação do início do dia na exposição média do dia.
    gain = (1 - decay) / mu
    # Contaminação no início: o equilíbrio com as infectadas do primeiro dia.
    # Começar em zero fingiria que a baia estava limpa, o que não era verdade.
    contamination = phi * infected[0] / mu
    # Vetor vazio para guardar a exposição de cada dia.
    # np.empty reserva o espaço de uma vez, o que é mais rápido que ir aumentando a lista.
    exposure = np.empty(len(infected))
    # Passa pelos dias em ordem, com o número de infectadas de cada dia.
    # A contaminação de hoje depende da de ontem, então o cálculo precisa ser sequencial.
    for day, n_infected in enumerate(infected):
        # Exposição do dia: as infectadas de hoje mais o que sobrou da contaminação antiga.
        # É a eq. 3 do artigo, com tau = 1 dia.
        exposure[day] = n_infected + gain * contamination
        # Atualiza a contaminação para amanhã: o que as infectadas deixam hoje mais o que sobra.
        # É a eq. 2 do artigo.
        contamination = gain * phi * n_infected + decay * contamination
    # Devolve a exposição de todos os dias da baia.
    # Quem chama divide pelo número de vacas da baia.
    return exposure


def add_barn_exposure(daily: pd.DataFrame, mu: float) -> pd.DataFrame:
    """Troca a coluna Exp do arquivo diário pela exposição por baia (exposição / N)."""
    # Conta, por baia e dia, quantas vacas estão infectadas (I) e quantas vacas há (N).
    # É toda a informação que o modelo por baia usa.
    per_day = daily.groupby(["barn", "date"]).agg(I=("INFECTED", "sum"), N=("Agent", "size"))
    # Lista para guardar o resultado de cada baia.
    # As baias são calculadas uma a uma e juntadas no fim.
    parts = []
    # Passa por cada baia.
    # A contaminação é de cada baia, então não pode misturar baias.
    for barn, g in per_day.reset_index("barn").groupby("barn"):
        # dias sem nenhuma vaca na baia contam como zero infectadas
        # Monta a lista de todos os dias entre o primeiro e o último da baia.
        days = pd.date_range(g.index.min(), g.index.max(), name="date")
        # Completa a tabela da baia com os dias que faltam (ficam vazios).
        # A contaminação continua decaindo nesses dias, então eles precisam existir na conta.
        g = g.reindex(days)
        # Anota a baia em todas as linhas (os dias novos vieram sem ela).
        # Precisa da baia para juntar de volta com o diário.
        g["barn"] = barn
        # Calcula a exposição de cada dia da baia; dia vazio conta como zero infectadas.
        # fillna(0) diz que, sem vacas, ninguém está eliminando bactéria.
        g["barn_exp"] = barn_exposure_series(g["I"].fillna(0).to_numpy(), mu)
        # Guarda só os dias com vacas na baia.
        # Os dias vazios serviram só para a contaminação decair; não há vaca para receber exposição.
        parts.append(g.dropna(subset=["N"]))
    # Junta todas as baias numa tabela.
    # reset_index volta a data a ser uma coluna normal.
    barns = pd.concat(parts).reset_index()
    # Divide a exposição da baia pelo número de vacas.
    # É o beta * E * S / N do artigo: cada vaca recebe uma parte igual.
    barns["Exp"] = barns["barn_exp"] / barns["N"]
    # Troca a coluna Exp do diário pela exposição por baia.
    # validate="many_to_one" garante uma exposição por baia-dia, sem duplicar vacas.
    return daily.drop(columns="Exp").merge(
        barns[["barn", "date", "Exp"]], on=["barn", "date"], how="left", validate="many_to_one",
    )
