"""Base consolidada para o Gustavo: uma linha por vaca por dia, um Excel por valor de mu.

Formato combinado na reunião de 24/11: o status é semanal e se repete em todos os dias da
semana (S, I e NC por vaca, S_legs, I_legs e NC_legs por pata), e a exposição é diária. Vacas
com exposição mas sem status ficam de fora (dado faltando). Cada arquivo tem três abas: os
dados, o que é cada coluna e as conferências feitas na base.

Uso: python -m src.export 0.07 [outros valores de mu]
"""

import argparse

import pandas as pd

from src.daily import ASSESSMENT_WEEKDAY, build_daily
from src.load import PROCESSED_DIR, load_exposure, load_file_nc, load_infection_file

# Pasta onde ficam os Excel para o Gustavo.
# Separada do resto de data/processed para ficar fácil achar o que vai para ele.
OUT_DIR = PROCESSED_DIR / "for_gustavo"

# O que é cada coluna da planilha, em inglês, na ordem em que as colunas saem.
# A mesma lista define a ordem das colunas e o texto da aba "columns".
DESCRIPTIONS = {
    "Agent": "Cow ID.",
    "barn": "Barn where the cow was that day. On a day when the cow moved, the destination barn.",
    "date": "Day.",
    "Exp": "Exposure from PeDViS-BDD for that day (column 'Contamination Load Droplet', Tick 1440). "
           "Empty when the exposure file has no value for that cow and day.",
    "LA": "Left back leg: 0 = healthy, 1 = infected. Status from the weekly assessment (Thursday), "
          "kept until the next assessment.",
    "RA": "Right back leg: 0 = healthy, 1 = infected. Same rule as LA.",
    "INFECTED": "1 if any leg is infected.",
    "S": "Susceptible: 1 if no leg is infected.",
    "I": "Infected and not NC this week. S + I + NC = 1.",
    "NC": "New case: the original NC column of the infection file, repeated on every day of the week "
          "of a new case. It also marks a week in which a second leg of an already infected cow "
          "becomes infected. The one empty day in the file is 0 here.",
    "N": "Always 1 (number of animals).",
    "S_legs": "Number of healthy legs (0, 1 or 2).",
    "I_legs": "Number of infected legs that are not new this week.",
    "NC_legs": "Number of legs that were healthy at the previous assessment and are infected now, "
               "repeated over that week. S_legs + I_legs + NC_legs = 2.",
    "C": "New case only on the assessment day where it was seen (definition of the e-mail of 16 Oct).",
    "Ct": "New legs only on the assessment day where they were seen.",
    "barn_move": "TRUE on a day when the cow appears in two barns in the infection file.",
    "first_day": "TRUE on the first day of the cow in the data. There is no previous status, so in "
                 "the regression the cow is not at risk in her first week.",
}


def export_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Colunas na ordem da planilha, com I no sentido semanal (infectada e não NC)."""
    # Recalcula I como "infectada e não caso novo nesta semana".
    # Com a NC repetida na semana inteira, assim fecha S + I + NC = 1 em toda linha.
    out = daily.assign(I=daily["INFECTED"] - daily["NC"])
    # Devolve as colunas na ordem da lista de descrições, ordenadas por vaca e data.
    # A ordem fixa deixa todos os arquivos (um por mu) com o mesmo formato.
    return out[list(DESCRIPTIONS)].sort_values(["Agent", "date"]).reset_index(drop=True)


def checks(daily: pd.DataFrame, mu) -> pd.DataFrame:
    """As conferências da base, com os números calculados agora."""
    # Lê o arquivo de infecção inteiro, como veio.
    # Precisa dele para contar as linhas repetidas e as vacas com status.
    raw = load_infection_file()
    # Lê o arquivo de exposição desse mu.
    # Precisa dele para contar as vacas que só têm exposição.
    exposure = load_exposure(mu)
    # Conjuntos das vacas com status e das vacas com exposição.
    # Com conjuntos, a diferença entre eles dá as vacas que faltam em cada lado.
    status_cows, exposure_cows = set(raw["Agent"]), set(exposure["Agent"])

    # Conta quantos dias do diário estavam com NC vazio no arquivo original.
    # O diário já trocou esses vazios por 0, então a contagem vem do arquivo original.
    empty_nc = daily[["Agent", "date"]].merge(load_file_nc(), on=["Agent", "date"])["NC"].isna().sum()

    # NC do arquivo contra "alguma pata nova na semana", recalculado de LA/RA
    # Mostra quanto a NC do Gustavo concorda com a recalculada.
    agree = daily["NC"].eq(daily["NC_legs"].gt(0).astype(int))
    # Lista das vacas em que as duas discordam, sem repetir.
    # Para o Gustavo poder olhar cada uma.
    differ = sorted(daily.loc[~agree, "Agent"].unique())
    # Vacas que já estavam infectadas no primeiro dia.
    # Elas explicam boa parte das diferenças (a NC marca como novas, o recálculo não).
    infected_first = set(daily.loc[daily["first_day"] & daily["INFECTED"].eq(1), "Agent"])
    # Das que discordam, as que já chegaram infectadas.
    # Separa as diferenças que têm explicação conhecida.
    differ_first = [a for a in differ if a in infected_first]
    # Das que discordam, as que discordam por outro motivo.
    # Essas são as que valem uma pergunta ao Gustavo.
    differ_other = [a for a in differ if a not in infected_first]

    # cada trecho de NC = 1 é uma semana de caso novo; conta os que são de vaca saudável antes (C)
    # O início do trecho é o dia com NC = 1 em que o dia anterior da vaca tinha NC = 0.
    onset = daily["NC"].eq(1) & daily.groupby("Agent")["NC"].shift(fill_value=0).eq(0)
    # Vacas com uma semana de NC que não é caso novo de vaca saudável (C = 0 no início).
    # Essas não entram na regressão por vaca, porque não estavam em risco.
    not_at_risk = sorted(daily.loc[onset & daily["C"].eq(0), "Agent"].unique())

    # LA e RA do dia anterior da mesma vaca.
    # Para achar os dias em que alguma pata mudou.
    prev = daily.groupby("Agent")[["LA", "RA"]].shift()
    # Dias (fora o primeiro de cada vaca) em que LA ou RA mudou.
    # Usado para conferir que as mudanças só acontecem nas quintas.
    changed = ~daily["first_day"] & (daily["LA"].ne(prev["LA"]) | daily["RA"].ne(prev["RA"]))
    # I no sentido semanal (infectada e não NC).
    # Igual ao da planilha, para conferir que S + I + NC = 1.
    week_i = daily["INFECTED"] - daily["NC"]
    # A lista das conferências: o nome em inglês e o resultado calculado agora.
    # Calcular na hora garante que a aba "checks" sempre descreve o arquivo que está saindo.
    rows = [
        ("Rows (cow-days)", f"{len(daily):,}"),
        ("Cows", daily["Agent"].nunique()),
        ("Period", f"{daily['date'].min():%d/%m/%Y} to {daily['date'].max():%d/%m/%Y}"),
        ("Weekly assessments (Thursdays)", daily.loc[daily["date"].dt.dayofweek.eq(ASSESSMENT_WEEKDAY), "date"].nunique()),
        ("Cows with exposure but no infection status: removed (missing data)", len(exposure_cows - status_cows)),
        ("Cows with infection status but no exposure: kept, Exp empty", len(status_cows - exposure_cows)),
        ("Cow-days without exposure (Exp empty)", int(daily["Exp"].isna().sum())),
        ("Repeated rows in the infection file: removed", len(raw) - len(raw.drop_duplicates())),
        ("Days on which a cow appears in two barns: destination barn kept", int(daily["barn_move"].sum())),
        ("NC: the original NC column of the infection file (not recalculated)", "yes"),
        ("Cow-days with NC empty in the infection file: set to 0 (LA and RA are 0 on those days)", int(empty_nc)),
        ("Days with NC = 1 while LA and RA are both 0", int((daily["NC"].eq(1) & daily["INFECTED"].eq(0)).sum())),
        ("Weeks of new cases in the NC column (stretches of NC = 1)", int(onset.sum())),
        ("Of these, cows that were healthy at the previous assessment (enter the cow-level regression)",
         int((onset & daily["C"].eq(1)).sum())),
        ("Of these, cows not at risk (already infected before, or on their first day)",
         ", ".join(map(str, not_at_risk)) or "none"),
        ("New leg cases (sum of new legs over the weeks)", int(daily["Ct"].sum())),
        ("Leg status changes on a day that is not Thursday", int((changed & daily["date"].dt.dayofweek.ne(ASSESSMENT_WEEKDAY)).sum())),
        ("S + I + NC = 1 on every row", "yes" if (daily["S"] + week_i + daily["NC"]).eq(1).all() else "NO"),
        ("S_legs + I_legs + NC_legs = 2 on every row",
         "yes" if (daily["S_legs"] + daily["I_legs"] + daily["NC_legs"]).eq(2).all() else "NO"),
        ("NC compared with 'any new leg this week' recalculated from LA/RA (NC_legs > 0)",
         f"same on {agree.mean():.2%} of cow-days; differs for cows {', '.join(map(str, differ)) or 'none'}"),
        ("Cows that differ because they are already infected on their first day (NC marks them as new)",
         ", ".join(map(str, differ_first)) or "none"),
        ("Cows that differ for another reason (the NC column does not follow LA/RA)",
         ", ".join(map(str, differ_other)) or "none"),
    ]
    # Devolve as conferências como tabela, com o mu anotado.
    # O mu na tabela deixa claro de qual arquivo são os números.
    return pd.DataFrame(rows, columns=["Check", "Result"]).assign(mu=str(mu))


def export(mu) -> str:
    # Monta o diário desse mu.
    # É a mesma função usada na análise, então o Excel tem exatamente os dados analisados.
    daily = build_daily(mu)
    # Cria a pasta for_gustavo se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Caminho do Excel, com o mu no nome.
    # Um arquivo por mu, como o Gustavo pediu.
    path = OUT_DIR / f"daily_mu{mu}.xlsx"
    # Tabela com o nome e o significado de cada coluna.
    # Vira a aba "columns", para o arquivo se explicar sozinho.
    columns = pd.DataFrame({"Column": list(DESCRIPTIONS), "Meaning": list(DESCRIPTIONS.values())})
    # Abre o Excel para escrever, com as datas no formato ano-mês-dia.
    # O with fecha e salva o arquivo no fim, mesmo se der erro no meio.
    with pd.ExcelWriter(path, date_format="yyyy-mm-dd", datetime_format="yyyy-mm-dd") as xl:
        # Escreve os dados na aba "data".
        # É a base que o Gustavo vai usar no GLM.
        export_table(daily).to_excel(xl, sheet_name="data", index=False)
        # Escreve o significado das colunas na aba "columns".
        # Assim não é preciso outro documento para entender a planilha.
        columns.to_excel(xl, sheet_name="columns", index=False)
        # Escreve as conferências na aba "checks".
        # Mostra que a base foi validada e com quais números.
        checks(daily, mu).to_excel(xl, sheet_name="checks", index=False)
    # Devolve o caminho do arquivo, a partir da pasta do projeto.
    # Quem chama mostra esse caminho no terminal.
    return str(path.relative_to(PROCESSED_DIR.parents[1]))


def main():
    # Lê da linha de comando os valores de mu (por padrão, só 0.07).
    # argparse dá a ajuda (-h) e trata a lista sem código extra.
    parser = argparse.ArgumentParser(description=__doc__)
    # Aceita zero ou mais valores de mu; sem nenhum, usa 0.07.
    # nargs="*" permite gerar vários Excel de uma vez.
    parser.add_argument("mu", nargs="*", default=["0.07"])
    # Gera um Excel para cada mu pedido.
    # Cada mu vira um arquivo separado.
    for mu in parser.parse_args().mu:
        # Gera o arquivo e mostra onde ficou.
        # O caminho na tela confirma que deu certo.
        print(export(mu))


# Roda main só quando o arquivo é executado direto (python -m src.export).
# Quando outro módulo importa as funções, nada roda sozinho.
if __name__ == "__main__":
    main()
