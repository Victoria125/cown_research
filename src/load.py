"""Leitura dos arquivos brutos enviados pelo Gustavo (data/raw, que fica fora do git)."""

from pathlib import Path

import pandas as pd

# Pasta do projeto: dois níveis acima deste arquivo (src/load.py -> projeto).
# Calcular a partir do próprio arquivo faz o código funcionar de qualquer pasta.
ROOT = Path(__file__).resolve().parents[1]
# Pasta dos arquivos brutos (os do Gustavo), que nunca são alterados.
# Fica fora do git porque são dados da WUR.
RAW_DIR = ROOT / "data" / "raw"
# Pasta dos arquivos de 2023 (primeiro experimento), separada da de 2024.
# O Gustavo pediu para analisar os dois anos separados, então os arquivos não se misturam.
RAW_2023 = RAW_DIR / "2023"
# Pasta dos arquivos gerados pelo projeto.
# Separar o que é gerado do que é bruto evita sobrescrever dado original.
PROCESSED_DIR = ROOT / "data" / "processed"
# Primeiro dia da simulação de 2023 (Tick 0).
# A data de cada linha de 2023 sai do Tick, porque o texto da data muda de formato entre os arquivos.
START_2023 = pd.Timestamp("2023-02-23")


def load_infection(path: Path = RAW_DIR / "infectious data_NLAS2b.xlsx") -> pd.DataFrame:
    """Status diário de cada pata (LA/RA), repetido a partir da avaliação semanal.

    S e I do arquivo não são usados: o status é recalculado a partir de LA/RA. A coluna NC
    original vem de load_file_nc.
    """
    # Lê a planilha de infecção.
    # read_excel lê o .xlsx direto, sem converter para CSV.
    df = pd.read_excel(path)
    # Troca os nomes ID e Barn por Agent e barn.
    # São os nomes usados no arquivo de exposição, para as duas tabelas se juntarem.
    df = df.rename(columns={"ID": "Agent", "Barn": "barn"})
    # Devolve só as colunas que o projeto usa.
    # Menos colunas deixa as junções mais leves e mais fáceis de conferir.
    return df[["Agent", "barn", "date", "LA", "RA"]]


def load_infection_file(path: Path = RAW_DIR / "infectious data_NLAS2b.xlsx") -> pd.DataFrame:
    """O arquivo de infecção inteiro, como veio (todas as colunas e linhas, com ID → Agent)."""
    # Lê a planilha inteira e só troca ID por Agent.
    # As conferências precisam do arquivo como veio, inclusive com as linhas repetidas.
    return pd.read_excel(path).rename(columns={"ID": "Agent"})


def exposure_files(raw_dir: Path = RAW_DIR) -> list[str]:
    """Os valores de mu que têm arquivo de exposição, do menor para o maior (como texto do nome)."""
    # Tira o mu do nome de cada arquivo mu_<valor>_agent_exposure.csv da pasta.
    # Guardar o texto (e não o número) mantém o nome exato do arquivo, como "0.070" ou "4.2e-06".
    mus = [p.name[len("mu_"):-len("_agent_exposure.csv")] for p in raw_dir.glob("mu_*_agent_exposure.csv")]
    # Devolve os mu ordenados pelo valor numérico.
    # Ordenar como texto poria "0.14" antes de "0.7"; key=float ordena pelo número.
    return sorted(mus, key=float)


def load_file_nc(path: Path = RAW_DIR / "infectious data_NLAS2b.xlsx") -> pd.DataFrame:
    """A coluna NC original do arquivo de infecção, uma linha por vaca-dia.

    É o caso novo do Gustavo, repetido em todos os dias da semana em que foi visto. Ele pediu
    para usar essa coluna (30/11). Pode ter dias vazios (NaN).
    """
    # Lê a planilha e troca ID por Agent.
    # Mesmo nome de coluna das outras tabelas, para juntar.
    df = pd.read_excel(path).rename(columns={"ID": "Agent"})
    # Confere se alguma vaca tem dois valores diferentes de NC no mesmo dia.
    # Se tivesse, não daria para saber qual vale; dropna=False conta o vazio como um valor.
    if (df.groupby(["Agent", "date"])["NC"].nunique(dropna=False) > 1).any():
        # Para o programa e explica o motivo.
        # Seguir em frente escolheria um dos valores sem critério.
        raise ValueError("NC diferente para a mesma vaca no mesmo dia")
    # Devolve uma linha por vaca-dia, com a NC.
    # As linhas repetidas têm o mesmo NC (conferido acima), então tanto faz qual fica.
    return df.drop_duplicates(["Agent", "date"])[["Agent", "date", "NC"]]


def load_exposure(mu: float | str = 0.07, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Exposição diária de cada vaca para um valor de mu (Tick 1440 = um dia)."""
    # Monta o caminho do arquivo desse mu.
    # O nome segue o padrão dos arquivos do PeDViS-BDD.
    path = raw_dir / f"mu_{mu}_agent_exposure.csv"
    # Lê o CSV guardando os números exatamente como estão escritos.
    # round_trip evita mudar o último algarismo de valores muito pequenos (como 1e-300).
    df = pd.read_csv(path, float_precision="round_trip")
    # Converte o texto da data (dia-mês-ano) em data de verdade.
    # Com o formato explícito, 05-06 nunca vira 6 de maio por engano.
    df["date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    # Troca o nome longo da coluna de exposição por Exp.
    # É o nome do exemplo do Gustavo (daily000000007).
    df = df.rename(columns={"Contamination Load Droplet": "Exp"})
    # Devolve só vaca, data e exposição.
    # É tudo o que a junção com o status precisa.
    return df[["Agent", "date", "Exp"]]


def is_cumulative(exposure: pd.DataFrame) -> bool:
    """Se a exposição de cada vaca nunca diminui de um dia para o outro (arquivo acumulado)."""
    # Diferença entre cada dia e o dia anterior da mesma vaca.
    # Num arquivo acumulado, essa diferença nunca é negativa.
    step = exposure.sort_values(["Agent", "date"]).groupby("Agent")["Exp"].diff()
    # Devolve verdadeiro se nenhuma diferença for negativa.
    # Um valor diário de verdade cai às vezes (por exemplo, quando a vaca vai para uma baia limpa).
    return bool((step.dropna() >= 0).all())


def load_exposure_2023(mu: str) -> pd.DataFrame:
    """Exposição diária de 2023 para um mu, no mesmo formato de load_exposure (Agent, date, Exp).

    Os arquivos de 2023 trazem a exposição acumulada desde o início do experimento (nunca
    diminui); a exposição de cada dia é a diferença entre dias seguidos. O arquivo de
    mu = 4.2e-06 já vem por dia e é usado como está.
    """
    # Lê o CSV de 2023 desse mu, guardando os números exatamente como estão.
    # round_trip evita mudar valores muito pequenos.
    df = pd.read_csv(RAW_2023 / f"mu_{mu}_agent_exposure.csv", float_precision="round_trip")
    # Troca o nome longo da coluna de exposição por Exp.
    # Mesmo nome de 2024, para as funções de análise servirem aos dois anos.
    df = df.rename(columns={"Contamination Load Droplet": "Exp"})
    # Calcula a data a partir do Tick (1440 minutos por dia, Tick 0 = 23/02/2023).
    # O texto da data muda entre os arquivos (Date, date, 23/2/23), o Tick não.
    df["date"] = START_2023 + pd.to_timedelta(df["Tick"] // 1440, unit="D")
    # Ordena por vaca e data e fica com as três colunas.
    # A diferença entre dias abaixo precisa dessa ordem.
    df = df.sort_values(["Agent", "date"])[["Agent", "date", "Exp"]].reset_index(drop=True)
    # Se o arquivo for acumulado, troca cada valor pela diferença para o dia anterior.
    # Assim Exp vira a exposição do dia, como nos arquivos de 2024.
    if is_cumulative(df):
        # No primeiro dia de cada vaca não há dia anterior: fica o próprio valor (exposição desde o início).
        # fillna faz isso de uma vez para todas as vacas.
        df["Exp"] = df.groupby("Agent")["Exp"].diff().fillna(df["Exp"])
    # Devolve a exposição diária.
    # Mesmo formato de load_exposure.
    return df


def load_infection_2023() -> pd.DataFrame:
    """O arquivo de infecção de 2023 (infected_daily.xlsx), que já vem no formato diário do Gustavo."""
    # Lê a planilha de 2023 como veio.
    # Ela já tem uma linha por vaca por dia, com LA, RA, INFECTED, C, I e S.
    return pd.read_excel(RAW_2023 / "infected_daily.xlsx")


def load_raw_2023(name: str) -> pd.DataFrame:
    """Um arquivo de 2023 como veio, sem nenhuma mudança (para conferir os arquivos estranhos)."""
    # Lê o CSV pelo nome, sem mexer em nada.
    # As conferências olham o arquivo bruto (por exemplo, o "T" quebrado e o "stable").
    return pd.read_csv(RAW_2023 / name, float_precision="round_trip")
