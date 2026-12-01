"""Arquivo diário (uma linha por vaca por dia) no formato do daily000000007.xlsx.

Uso: python -m src.daily 0.07 [outros valores de mu]
"""

import argparse

import pandas as pd

from src.load import PROCESSED_DIR, load_exposure, load_file_nc, load_infection

# Dia da semana das avaliações das patas: 3 é quinta-feira no pandas (segunda = 0).
# Fica aqui num lugar só porque src/weekly.py também usa, e assim os dois nunca divergem.
ASSESSMENT_WEEKDAY = 3  # quinta

# Ordem das colunas do arquivo diário que sai deste módulo.
# Primeiro as do exemplo do Gustavo, para o arquivo ter a cara que ele pediu, depois as extras.
COLUMNS = [
    # colunas do exemplo do Gustavo
    "Agent", "barn", "date", "Exp", "LA", "RA", "INFECTED", "C", "I", "S", "N", "Ct",
    # colunas extras, usadas para montar a tabela semanal (src/weekly.py)
    "barn_move", "first_day", "days_since_prev", "at_risk", "legs_at_risk",
    # status por semana, como na reunião de 24/11: NC é a coluna original do arquivo de infecção
    # (caso novo na semana inteira); NC_calc é a mesma ideia recalculada de LA/RA, para conferir;
    # e a contagem de patas saudáveis, já infectadas e novas
    "NC", "NC_calc", "S_legs", "I_legs", "NC_legs",
]


def one_row_per_day(infection: pd.DataFrame) -> pd.DataFrame:
    """Remove linhas repetidas e resolve os dias de troca de baia.

    No dia da troca a vaca aparece nas duas baias. Fica a baia de destino, que é a
    baia do próximo dia sem troca, e o dia é marcado em barn_move.
    """
    # Tira as linhas repetidas, ordena por vaca e data e renumera as linhas de 0 em diante.
    # O arquivo de infecção tem 73 linhas idênticas; "stable" mantém a ordem original nos empates.
    df = (
        infection.drop_duplicates()
        .sort_values(["Agent", "date"], kind="stable")
        .reset_index(drop=True)
    )
    # Confere se alguma vaca tem duas leituras diferentes de LA ou RA no mesmo dia.
    # Se tivesse, não daria para saber qual status vale, então é melhor parar com erro.
    if (df.groupby(["Agent", "date"])[["LA", "RA"]].nunique() > 1).any(axis=None):
        # Para o programa e explica o motivo.
        # Seguir em frente esconderia um dado contraditório dentro do arquivo final.
        raise ValueError("LA/RA diferentes para a mesma vaca no mesmo dia")

    # Conta em quantas baias diferentes cada vaca aparece em cada dia (1 ou 2).
    # transform devolve o número em todas as linhas daquela vaca-dia, sem agrupar a tabela.
    n_barns = df.groupby(["Agent", "date"])["barn"].transform("nunique")
    # Fica com uma linha por vaca por dia (a primeira de cada par).
    # copy evita que as mudanças abaixo alterem a tabela df, que ainda é usada depois.
    days = df.drop_duplicates(["Agent", "date"]).copy()
    # Marca como troca de baia os dias em que a vaca aparece em duas baias.
    # loc[days.index] pega o número de baias das mesmas linhas que ficaram em days.
    days["barn_move"] = n_barns.loc[days.index] > 1

    # Para cada dia de troca, acha a baia do próximo dia sem troca da mesma vaca.
    # Apaga a baia nos dias de troca (where) e preenche com o valor seguinte (bfill), vaca por vaca.
    next_barn = days["barn"].where(~days["barn_move"]).groupby(days["Agent"]).bfill()
    # Guarda quais linhas são dias de troca.
    # Um nome curto deixa as próximas linhas mais fáceis de ler.
    moved = days["barn_move"]
    # Monta a tabela dos dias de troca com a baia de destino escolhida.
    # Int64 aceita valor vazio, caso a vaca não tenha nenhum dia depois da troca.
    dest = days.loc[moved, ["Agent", "date"]].assign(barn=next_barn[moved].astype("Int64"))
    # Confere se a baia de destino é mesmo uma das duas baias daquele dia.
    # O merge com indicator mostra, linha a linha, se a combinação existe no arquivo original.
    found = dest.merge(df[["Agent", "date", "barn"]], how="left", indicator=True)
    # Se alguma troca não achou o destino entre as baias do dia, algo está errado.
    # Melhor parar do que escolher uma baia que a vaca não visitou.
    if (found["_merge"] != "both").any():
        # Para o programa e mostra as linhas com problema.
        # Assim dá para olhar a vaca e o dia direto no arquivo de infecção.
        raise ValueError(f"Troca de baia sem destino claro:\n{found[found['_merge'] != 'both']}")
    # Grava a baia de destino nos dias de troca.
    # dest.index são as mesmas linhas de days, então a troca cai no lugar certo.
    days.loc[dest.index, "barn"] = dest["barn"].astype(int)
    # Devolve a tabela com uma linha por vaca por dia, numerada de novo.
    # reset_index evita buracos na numeração, que confundiriam junções futuras.
    return days.reset_index(drop=True)


def add_status(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula INFECTED, C, I, S, N e Ct comparando cada dia com o dia anterior da mesma vaca.

    Regras do e-mail do Gustavo (16/10), mais as decisões para os casos que ele não cobre:
    - primeiro dia da vaca: não há dia anterior, então C=0 e Ct=0; se já estiver
      infectada, conta como I (caso que já existia, não caso novo);
    - dia depois de um buraco na sequência: compara com o último dia observado,
      e days_since_prev mostra o tamanho do buraco;
    - vaca que se recupera: volta a S e pode virar C de novo depois;
    - perna nova numa vaca que já estava infectada: Ct=1, mas C=0 e I=1;
    - troca de perna no mesmo dia (uma sara e a outra adoece): também Ct=1, C=0.

    C e Ct marcam só o dia da avaliação em que a mudança foi vista. NC_calc e NC_legs repetem
    o caso novo em todos os dias daquela semana (até a avaliação seguinte), como o Gustavo
    descreveu na reunião de 24/11 e como faz a coluna NC do arquivo de infecção. S_legs,
    I_legs e NC_legs contam as patas (0, 1 ou 2) saudáveis, já infectadas e novas.
    """
    # Ordena por vaca e data e renumera as linhas.
    # Todo o cálculo compara um dia com o anterior, então a ordem precisa estar certa.
    df = df.sort_values(["Agent", "date"]).reset_index(drop=True)
    # INFECTED = 1 se qualquer uma das duas patas está infectada.
    # É a definição do e-mail do Gustavo; | é o "ou" lógico entre LA e RA.
    df["INFECTED"] = (df["LA"] | df["RA"]).astype(int)

    # Pega, para cada linha, a data e o status do dia anterior da mesma vaca.
    # shift dentro de groupby desloca uma linha sem misturar vacas diferentes.
    prev = df.groupby("Agent")[["date", "LA", "RA", "INFECTED"]].shift()
    # Marca o primeiro dia de cada vaca (não existe dia anterior).
    # Nesse dia não dá para dizer se houve mudança, então não pode ser caso novo.
    df["first_day"] = prev["date"].isna()
    # Quantos dias se passaram desde a última linha da vaca (1 = dia seguido).
    # Mostra os buracos na sequência; Int64 aceita vazio no primeiro dia.
    df["days_since_prev"] = (df["date"] - prev["date"]).dt.days.astype("Int64")
    # em risco = saudável no dia anterior. Não é o denominador da regressão diária: os
    # casos só aparecem nas avaliações (quintas), por isso a regressão usa src/weekly.py
    # eq(0) dá falso no primeiro dia (valor vazio), que é o que queremos: sem dia anterior,
    # a vaca não está em risco.
    df["at_risk"] = prev["INFECTED"].eq(0)
    # Conta quantas patas (0, 1 ou 2) estavam saudáveis no dia anterior.
    # É o número de patas que podem virar caso novo na análise por pata.
    df["legs_at_risk"] = sum(prev[leg].eq(0).astype(int) for leg in ["LA", "RA"])

    # C = 1 quando a vaca estava saudável na véspera e está infectada hoje.
    # É a regra do e-mail de 16/10: o caso novo é a mudança de S para infectada.
    df["C"] = (df["at_risk"] & df["INFECTED"].eq(1)).astype(int)
    # I = 1 quando a vaca está infectada mas não é caso novo.
    # Assim cada vaca infectada é C ou I, nunca os dois no mesmo dia.
    df["I"] = (df["INFECTED"].eq(1) & df["C"].eq(0)).astype(int)
    # S = 1 quando a vaca está saudável.
    # Com C e I, fecha S + C + I = 1 em toda linha.
    df["S"] = 1 - df["INFECTED"]
    # N = 1 em todas as linhas.
    # O Gustavo usa N como o número de animais da linha, que é sempre uma vaca.
    df["N"] = 1
    # Ct conta as patas que mudaram de saudável para infectada (0, 1 ou 2).
    # Pega também a pata nova de uma vaca que já estava infectada, que C não pega.
    df["Ct"] = sum((df[leg].eq(1) & prev[leg].eq(0)).astype(int) for leg in ["LA", "RA"])

    # a semana começa em cada avaliação (quinta) e no primeiro dia da vaca
    # cumsum dá um número diferente para cada semana, que serve para agrupar os dias dela.
    week = (df["date"].dt.dayofweek.eq(ASSESSMENT_WEEKDAY) | df["first_day"]).cumsum()
    # Repete o C da quinta em todos os dias daquela semana.
    # É o formato que o Gustavo pediu na reunião (NC na semana inteira), aqui recalculado.
    df["NC_calc"] = df.groupby(week)["C"].transform("first")
    # Repete o Ct da quinta em todos os dias da semana (patas novas da semana).
    # Mesma ideia, por pata, para a análise por pata.
    df["NC_legs"] = df.groupby(week)["Ct"].transform("first")
    # Patas saudáveis no dia: 2 menos as patas infectadas.
    # LA e RA valem 0 ou 1, então a conta direta já dá 0, 1 ou 2.
    df["S_legs"] = 2 - df["LA"] - df["RA"]
    # Patas infectadas que não são novas nesta semana.
    # Tira as novas para que S_legs + I_legs + NC_legs = 2 em toda linha.
    df["I_legs"] = df["LA"] + df["RA"] - df["NC_legs"]
    # Devolve a tabela com todas as colunas de status.
    # Quem chama (build_daily) junta a exposição e escolhe as colunas finais.
    return df


def build_daily(mu=0.07) -> pd.DataFrame:
    """Junta o status de infecção com a exposição de um valor de mu.

    A base é o arquivo de infecção. Vaca-dia sem exposição fica com Exp vazio, para não
    quebrar a sequência de status; vacas só com exposição ficam de fora (não têm status).
    NC é a coluna original do arquivo; o único dia vazio nela (vaca 3515 em 25/09/2024, com
    as duas patas saudáveis) vira 0.
    """
    # Lê o arquivo de infecção, deixa uma linha por vaca-dia e calcula os status.
    # A base é o arquivo de infecção porque sem status a linha não serve para a análise.
    daily = add_status(one_row_per_day(load_infection()))
    # Junta a exposição do mu pedido, por vaca e data, mantendo todas as linhas de status.
    # how="left" deixa Exp vazio quando falta exposição; validate garante que nada se duplica.
    daily = daily.merge(load_exposure(mu), on=["Agent", "date"], how="left", validate="one_to_one")
    # Junta a coluna NC original do arquivo de infecção.
    # O Gustavo pediu para usar a NC dele (30/11), e validate de novo impede duplicar linhas.
    daily = daily.merge(load_file_nc(), on=["Agent", "date"], how="left", validate="one_to_one")
    # Troca o único NC vazio por 0 e guarda como número inteiro.
    # Nesse dia as duas patas estão saudáveis, então 0 é o único valor possível.
    daily["NC"] = daily["NC"].fillna(0).astype(int)
    # Devolve só as colunas da lista, na ordem combinada.
    # Assim o arquivo final sempre tem o mesmo formato, para qualquer mu.
    return daily[COLUMNS]


def main():
    # Lê da linha de comando os valores de mu (por padrão, só 0.07).
    # argparse dá a ajuda (-h) e trata a lista de valores sem código extra.
    parser = argparse.ArgumentParser(description=__doc__)
    # Aceita zero ou mais valores de mu; sem nenhum, usa 0.07.
    # nargs="*" permite rodar vários mu de uma vez.
    parser.add_argument("mu", nargs="*", default=["0.07"])
    # Lê os argumentos que a pessoa digitou.
    # Fica em args.mu, como uma lista de textos.
    args = parser.parse_args()

    # Cria a pasta data/processed se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Repete o processo para cada mu pedido.
    # Cada mu gera um arquivo separado, como o Gustavo pediu.
    for mu in args.mu:
        # Monta o caminho do arquivo de saída com o mu no nome.
        # O nome com o mu evita que um arquivo sobrescreva o de outro mu.
        path = PROCESSED_DIR / f"daily_mu{mu}.parquet"
        # Monta o diário e grava em Parquet.
        # Parquet guarda os tipos das colunas e é menor e mais rápido que CSV.
        build_daily(mu).to_parquet(path, index=False)
        # Mostra onde o arquivo foi gravado, a partir da pasta do projeto.
        # O caminho curto é mais fácil de ler e de copiar no terminal.
        print(f"{path.relative_to(PROCESSED_DIR.parents[1])}")


# Roda main só quando o arquivo é executado direto (python -m src.daily).
# Quando outro módulo importa build_daily, nada é executado sozinho.
if __name__ == "__main__":
    main()
