"""Tabela por avaliação (uma linha por vaca por quinta), a unidade da regressão.

Os casos só são observados nas avaliações semanais, então a regressão não usa as linhas
diárias. Cada linha aqui é uma vaca numa avaliação, com o status na véspera e a exposição
somada nos 7 dias antes da avaliação, como em Chang & de Jong (2023).

Uso: python -m src.weekly 0.07 [outros valores de mu]
"""

import argparse

import pandas as pd

from src.daily import ASSESSMENT_WEEKDAY, build_daily
from src.load import PROCESSED_DIR, load_exposure

# Tamanho da janela de exposição, em dias.
# As patas são vistas uma vez por semana, então a janela cobre a semana entre duas avaliações.
WINDOW_DAYS = 7

# Colunas da tabela semanal, na ordem em que saem.
# Ficam só as que a regressão usa, para a tabela ser fácil de conferir.
COLUMNS = [
    "Agent", "barn", "date",
    # vaca: S = em risco (saudável nas min_healthy avaliações anteriores), C = caso novo na avaliação
    "S", "C",
    # perna: quantas pernas estavam saudáveis na véspera, quantas viraram caso
    "legs_at_risk", "Ct",
    # exposição somada nos 7 dias antes da avaliação e quantos desses dias têm dado
    "exp", "exp_days", "complete",
]


def exposure_window(exposure: pd.DataFrame, days: int = WINDOW_DAYS, delay: int = 0) -> pd.DataFrame:
    """Soma de Exp nos `days` dias que terminam `delay` dias antes de cada data, por vaca.

    Com delay = 0, são os 7 dias antes da avaliação (o próprio dia fica de fora); com
    delay = 7, os dias 8 a 14 antes, e assim por diante. `exposure` é uma tabela com
    Agent, date e Exp. Dias sem exposição não entram na soma; exp_days conta os dias que
    entraram. A soma é feita direto sobre os 7 valores, porque a soma móvel do pandas deixa
    resíduos de arredondamento (ex.: -1e-17 em vez de 0) depois que um valor grande sai
    da janela.
    """
    # Faz 7 cópias da exposição, cada uma com a data empurrada para frente em 1, 2, ... dias.
    # Assim, na data da avaliação, cada cópia traz a exposição de um dos dias da janela.
    shifted = [
        exposure[["Agent", "date", "Exp"]].assign(date=exposure["date"] + pd.Timedelta(days=lag))
        for lag in range(delay + 1, delay + days + 1)
    ]
    # Junta as cópias e agrupa por vaca e data: cada grupo são os dias da janela daquela data.
    # Somar o grupo dá a soma exata dos dias, sem o erro de arredondamento da soma móvel.
    window = pd.concat(shifted).groupby(["Agent", "date"])["Exp"]
    # Devolve a soma da janela e quantos dias tinham valor.
    # min_count=1 deixa a soma vazia quando nenhum dia tem dado (em vez de 0, que seria falso).
    return pd.DataFrame({"exp": window.sum(min_count=1), "exp_days": window.count()})


def healthy_before(daily: pd.DataFrame, min_healthy: int) -> pd.Series:
    """Para cada linha, se a vaca estava saudável nas `min_healthy` checagens anteriores.

    As checagens são as quintas e o primeiro dia da vaca: o status só muda nas quintas, então
    a checagem anterior dá o status da véspera. Com min_healthy = 1 é o at_risk do diário;
    com 2 ou mais, uma única avaliação saudável entre duas infectadas não basta para contar
    um caso novo (a lesão pode só ter oscilado).
    """
    # Fica só com as linhas de checagem: as quintas e o primeiro dia de cada vaca.
    # São os únicos dias em que o status pode mudar, então bastam para olhar o passado.
    checks = daily[daily["date"].dt.dayofweek.eq(ASSESSMENT_WEEKDAY) | daily["first_day"]]
    # Agrupa o status de infecção por vaca.
    # O deslocamento abaixo precisa andar dentro de cada vaca, sem passar para a próxima.
    by_cow = checks.groupby("Agent")["INFECTED"]
    # Para j = 1 até min_healthy, olha a j-ésima checagem anterior e exige que estivesse saudável.
    # all(axis=1) só dá verdadeiro se todas as checagens anteriores forem saudáveis.
    healthy = pd.concat([by_cow.shift(j).eq(0) for j in range(1, min_healthy + 1)], axis=1).all(axis=1)
    # Leva a resposta de volta para todas as linhas do diário; as que não são checagem ficam falsas.
    # Só as quintas viram linhas da tabela semanal, então o valor dos outros dias não importa.
    return healthy.reindex(daily.index, fill_value=False)


def build_weekly(
    daily: pd.DataFrame, exposure: pd.DataFrame | None = None, min_healthy: int = 1, delay: int = 0,
) -> pd.DataFrame:
    """Uma linha por vaca por avaliação, a partir do arquivo diário de src.daily.

    `exposure` é de onde sai a janela de exposição (Agent, date, Exp); por padrão, a coluna
    Exp do próprio diário. Para o PeDViS-BDD, passe o arquivo de exposição inteiro
    (load_exposure): o diário só tem os dias do arquivo de infecção, e a vaca pode sumir
    dele por alguns dias com a exposição ainda registrada.

    `min_healthy` é o número de avaliações saudáveis seguidas exigidas antes de um caso novo
    (S = 1). `delay` atrasa a janela de exposição, para o tempo entre a infecção e a lesão
    ser vista. Os padrões (1 e 0) são a definição original.
    """
    # Ordena o diário por vaca e data e renumera as linhas.
    # As comparações com o dia anterior abaixo dependem dessa ordem.
    daily = daily.sort_values(["Agent", "date"]).reset_index(drop=True)
    # Pega o LA e o RA do dia anterior da mesma vaca.
    # Serve para achar os dias em que alguma pata mudou de status.
    prev = daily.groupby("Agent")[["LA", "RA"]].shift()
    # Marca os dias (fora o primeiro de cada vaca) em que LA ou RA mudou.
    # O primeiro dia não tem com o que comparar, por isso fica de fora.
    changed = ~daily["first_day"] & (daily["LA"].ne(prev["LA"]) | daily["RA"].ne(prev["RA"]))
    # Confere se alguma mudança aconteceu fora de uma quinta.
    # A tabela semanal supõe que o status só muda nas avaliações; se não for assim, ela estaria errada.
    if (changed & daily["date"].dt.dayofweek.ne(ASSESSMENT_WEEKDAY)).any():
        # Para o programa com uma mensagem clara.
        # É melhor parar do que montar uma tabela com casos perdidos.
        raise ValueError("Status de perna mudou fora do dia de avaliação")

    # Recalcula S: 1 se a vaca estava saudável nas min_healthy checagens anteriores.
    # Com min_healthy = 1 é a definição original; maior que 1 é a definição mais rígida.
    daily = daily.assign(S=healthy_before(daily, min_healthy).astype(int))
    # Fica só com as quintas que não são o primeiro dia da vaca.
    # Cada uma é uma avaliação com uma avaliação anterior para comparar.
    weekly = daily[daily["date"].dt.dayofweek.eq(ASSESSMENT_WEEKDAY) & ~daily["first_day"]]
    # Junta a exposição somada na janela antes de cada avaliação.
    # join por vaca e data liga cada avaliação à sua janela; delay empurra a janela para trás.
    weekly = weekly.join(
        exposure_window(daily if exposure is None else exposure, delay=delay), on=["Agent", "date"],
    )
    # Quantos dias da janela têm exposição; vazio vira 0.
    # Vazio aqui quer dizer que nenhum dia da janela tinha dado.
    exp_days = weekly["exp_days"].fillna(0).astype(int)  # nenhum dia na janela
    # Grava exp_days e marca como completa a semana com os 7 dias de exposição.
    # A análise principal usa só semanas completas, para não subestimar a exposição.
    weekly = weekly.assign(exp_days=exp_days, complete=exp_days.eq(WINDOW_DAYS))
    # Devolve as colunas da tabela semanal, ordenadas por vaca e data.
    # A ordem fixa deixa a saída igual em todas as rodadas e fácil de comparar com o R.
    return weekly[COLUMNS].sort_values(["Agent", "date"]).reset_index(drop=True)


def main():
    # Lê da linha de comando os valores de mu (por padrão, só 0.07).
    # argparse dá a ajuda (-h) e trata a lista de valores sem código extra.
    parser = argparse.ArgumentParser(description=__doc__)
    # Aceita zero ou mais valores de mu; sem nenhum, usa 0.07.
    # nargs="*" permite rodar vários mu de uma vez.
    parser.add_argument("mu", nargs="*", default=["0.07"])
    # Lê os argumentos digitados.
    # Ficam em args.mu, como uma lista de textos.
    args = parser.parse_args()

    # Cria a pasta data/processed se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Repete para cada mu pedido.
    # Cada mu gera seu próprio arquivo semanal.
    for mu in args.mu:
        # Monta o caminho do arquivo de saída com o mu no nome.
        # Assim um mu não sobrescreve o arquivo de outro.
        path = PROCESSED_DIR / f"weekly_mu{mu}.parquet"
        # Monta o diário, a tabela semanal com a exposição completa do mu, e grava em Parquet.
        # Passa load_exposure(mu) para a janela usar também os dias que não estão no diário.
        build_weekly(build_daily(mu), load_exposure(mu)).to_parquet(path, index=False)
        # Mostra onde o arquivo foi gravado, a partir da pasta do projeto.
        # O caminho curto é mais fácil de ler.
        print(f"{path.relative_to(PROCESSED_DIR.parents[1])}")


# Roda main só quando o arquivo é executado direto (python -m src.weekly).
# Quando outro módulo importa build_weekly, nada roda sozinho.
if __name__ == "__main__":
    main()
