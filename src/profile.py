"""Perfil de verossimilhança em mu, com os arquivos de exposição do PeDViS-BDD.

Cada arquivo de exposição é uma simulação com um valor de mu (taxa de decaimento da bactéria
no piso). Para cada um: junta com o status, monta a tabela semanal e ajusta o modelo com e sem
taxa de fundo, por vaca e por pata, com a janela original e com atraso. O log-likelihood de
cada mu forma o perfil; o mu de maior log-likelihood é o que melhor explica os casos novos
(Chang & de Jong 2023, e o plano da reunião de 24/11).

As semanas usadas são as mesmas para todo mu (as que têm os 7 dias de exposição em todos os
arquivos), para os log-likelihoods serem comparáveis entre mu.

Uso: python -m src.profile                 (todos os data/raw/mu_*_agent_exposure.csv)
     python -m src.profile --delays 0 16
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.daily import build_daily
from src.glm import at_risk_weeks, fit_with_background, fit_without_background
from src.load import PROCESSED_DIR, exposure_files, load_exposure
from src.weekly import build_weekly

# As duas unidades de análise combinadas na reunião de 24/11: vaca e pata.
# Ficam numa tupla para o laço e o gráfico usarem a mesma lista.
UNITS = ("cow", "leg")


def common_rows(tables: dict) -> dict:
    """Só as semanas (Agent, date) presentes em todas as tabelas, na mesma ordem."""
    # Começa sem nenhuma lista de semanas.
    # A primeira tabela do laço vira o ponto de partida.
    keys = None
    # Passa por cada tabela, uma por mu.
    # A ideia é ficar só com as semanas que aparecem em todas.
    for w in tables.values():
        # Na primeira tabela, pega as semanas dela; nas outras, cruza com as que já estão na lista.
        # merge sem "how" faz a interseção (só o que existe nos dois lados).
        keys = w[["Agent", "date"]] if keys is None else keys.merge(w[["Agent", "date"]])
    # Devolve cada tabela reduzida às semanas comuns, na mesma ordem.
    # Mesmas semanas em todos os mu é o que permite comparar os log-likelihoods.
    return {k: keys.merge(w, on=["Agent", "date"]).reset_index(drop=True) for k, w in tables.items()}


def usable(mus: list[str]) -> list[str]:
    """Os mu cujo arquivo tem alguma exposição; avisa e tira os que só têm nan (como o mu = 0.0 de 2024)."""
    # Lista dos mu que ficam.
    # Começa vazia e vai sendo preenchida no laço.
    keep = []
    # Olha cada mu.
    # Cada arquivo é conferido sozinho.
    for mu in mus:
        # Se o arquivo tem pelo menos um valor de exposição, o mu fica.
        # O arquivo de mu = 0 de 2024 só tem nan e quebraria os ajustes.
        if load_exposure(mu)["Exp"].notna().any():
            # Guarda o mu na lista dos que servem.
            # append mantém a ordem original.
            keep.append(mu)
        # Se não tem nenhum valor, avisa e deixa o mu de fora.
        # O aviso deixa claro que o arquivo foi pulado de propósito.
        else:
            # Mostra o aviso no terminal.
            # Assim ninguém acha que o mu sumiu por erro.
            print(f"mu = {mu}: o arquivo de exposição não tem nenhum valor (só nan); fica de fora")
    # Devolve os mu que têm dados.
    # É a lista usada no perfil.
    return keep


def mu_profile(mus: list[str], delays=(0, 16), units=UNITS) -> pd.DataFrame:
    """Os dois modelos para cada mu, atraso e unidade (vaca ou pata), nas mesmas semanas para todo mu."""
    # Tira os mu cujo arquivo não tem exposição.
    # Um arquivo vazio não dá para ajustar.
    mus = usable(mus)
    # Dicionário (mu, atraso) -> tabela semanal.
    # Montar tudo antes permite depois cruzar as semanas entre os mu.
    weekly = {}
    # Para cada mu, monta o diário e lê a exposição.
    # O status é o mesmo para todo mu; só a exposição muda.
    for mu in mus:
        # Monta o diário e lê o arquivo de exposição inteiro desse mu.
        # A exposição inteira é passada para a janela não perder dias fora do diário.
        daily, exposure = build_daily(mu), load_exposure(mu)
        # Para cada atraso pedido, monta a tabela semanal.
        # Atraso 0 é a janela original; 16 é o melhor atraso encontrado antes.
        for delay in delays:
            # Guarda a tabela semanal desse mu e desse atraso.
            # A chave dupla deixa achar a tabela certa no próximo laço.
            weekly[mu, delay] = build_weekly(daily, exposure, delay=delay)

    # Lista dos resultados, uma linha por ajuste.
    # Vira uma tabela no final.
    rows = []
    # Para cada atraso...
    # Cada atraso tem seu próprio perfil.
    for delay in delays:
        # ... e cada unidade (vaca ou pata).
        # As duas análises que o Gustavo pediu.
        for unit in units:
            # Semanas em risco de cada mu, reduzidas às que existem em todos os mu.
            # Mesmas semanas em todos os mu deixam os log-likelihoods comparáveis.
            weeks = common_rows({mu: at_risk_weeks(weekly[mu, delay], unit=unit) for mu in mus})
            # sem fundo: só as semanas com exposição > 0 em todos os mu
            # Sem fundo, exposição zero não pode ter caso; o mesmo conjunto em todos os mu mantém a comparação justa.
            positive = np.logical_and.reduce([w["exp"].to_numpy() > 0 for w in weeks.values()])
            # Ajusta os dois modelos para cada mu.
            # O resultado de cada mu é um ponto do perfil.
            for mu, w in weeks.items():
                # Rótulo com o mu e o atraso, para colar em cada resultado.
                # float(mu) guarda o mu como número para ordenar.
                label = {"mu": float(mu), "delay": delay}
                # Ajusta o modelo com fundo e guarda o resultado com o rótulo.
                # O operador | junta dois dicionários num só.
                rows.append(fit_with_background(w, unit) | label)
                # Ajusta o modelo sem fundo nas semanas com exposição positiva.
                # Também vai para a tabela, para comparar os dois modelos.
                rows.append(fit_without_background(w[positive], unit) | label)
    # Devolve todos os ajustes numa tabela.
    # Uma linha por mu, atraso, unidade e modelo.
    return pd.DataFrame(rows)


def plot_profile(profile: pd.DataFrame, path: Path) -> None:
    """O perfil: log-likelihood contra mu, um painel por unidade, uma linha por atraso (modelo com fundo)."""
    # Importa o matplotlib só aqui dentro.
    # Quem não faz gráfico não precisa carregar a biblioteca, que é lenta.
    import matplotlib

    # Usa o modo sem janela (Agg), que só grava a imagem.
    # Funciona em qualquer computador, mesmo sem tela, e não abre janelas.
    matplotlib.use("Agg")
    # Importa a parte de desenhar.
    # Precisa vir depois de escolher o modo Agg.
    import matplotlib.pyplot as plt

    # Cor de cada atraso: azul para a janela original, laranja para 16 dias.
    # Cores fixas fazem o mesmo atraso ter a mesma cor em todos os gráficos.
    colors = {0: "#2a78d6", 16: "#eb6834"}
    # Fica só com o modelo com fundo.
    # É o modelo principal, que usa todas as semanas.
    data = profile[profile["model"].eq("com fundo")]
    # Cria uma figura com um painel por unidade, com o mesmo eixo x.
    # sharex deixa os painéis comparáveis lado a lado.
    fig, axes = plt.subplots(1, len(UNITS), figsize=(11, 4), sharex=True)
    # Desenha cada painel (vaca, pata).
    # zip liga cada painel à sua unidade.
    for ax, unit in zip(axes, UNITS):
        # Uma linha por atraso dentro do painel.
        # groupby separa os resultados de cada atraso.
        for delay, g in data[data["unit"].eq(unit)].groupby("delay"):
            # Ordena por mu para a linha ir da esquerda para a direita.
            # Sem ordenar, a linha ficaria em zigue-zague.
            g = g.sort_values("mu")
            # Texto da legenda: a janela original ou o atraso em dias.
            # Em inglês, porque o gráfico vai para o Gustavo.
            label = "original window (days 1-7)" if delay == 0 else f"delay {delay} days"
            # Desenha o log-likelihood menos o máximo, contra mu.
            # Subtrair o máximo põe o melhor mu em zero, como no artigo.
            ax.plot(g["mu"], g["loglik"] - g["loglik"].max(), marker="o", ms=4, lw=1.5,
                    color=colors.get(delay), label=label)
        # Linha tracejada em -1,92, o limite do IC de 95%.
        # Mostra quanto o perfil precisaria cair para separar dois mu.
        ax.axhline(-1.92, color="#898781", lw=0.8, ls="--")
        # Título do painel (por vaca ou por pata).
        # À esquerda e em negrito, para ler rápido.
        ax.set_title(f"per {unit}", loc="left", fontweight="bold")
        # Nome do eixo x.
        # Diz o que é mu, na unidade que se supunha (por dia).
        ax.set_xlabel("mu (decay rate per day)")
        # Tira as bordas de cima e da direita.
        # Deixa o gráfico mais limpo.
        ax.spines[["top", "right"]].set_visible(False)
    # Nome do eixo y, só no primeiro painel.
    # Os painéis dividem o eixo, então basta um nome.
    axes[0].set_ylabel("log-likelihood minus its maximum")
    # Legenda no último painel, sem moldura.
    # Uma legenda só basta, porque as cores são as mesmas nos dois.
    axes[-1].legend(frameon=False)
    # Título geral da figura.
    # Diz o ano, o modelo e o que é a linha tracejada.
    fig.suptitle("Profile likelihood over mu, 2024, model with background (dashed: 95% limit)",
                 x=0.01, ha="left", fontweight="bold")
    # Ajusta os espaços para nada ficar cortado.
    # tight_layout calcula as margens sozinho.
    fig.tight_layout()
    # Grava a figura em PNG.
    # dpi=150 dá boa resolução para slides e documentos.
    fig.savefig(path, dpi=150)


def main():
    # Lê da linha de comando os atrasos (por padrão, 0 e 16 dias).
    # argparse dá a ajuda (-h) sem código extra.
    parser = argparse.ArgumentParser(description=__doc__)
    # Aceita um ou mais atrasos inteiros.
    # nargs="+" exige pelo menos um.
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 16])
    # Lê os argumentos digitados.
    # Ficam em args.delays.
    args = parser.parse_args()

    # Lista os mu que têm arquivo de exposição em data/raw.
    # Assim o perfil usa todos os arquivos que estiverem lá, sem lista fixa.
    mus = exposure_files()
    # Mostra quantos arquivos e quais mu foram encontrados.
    # Ajuda a perceber logo se falta algum arquivo.
    print(f"{len(mus)} arquivo(s) de exposição: mu = {', '.join(mus)}")
    # Calcula o perfil para todos os mu e atrasos.
    # É a parte demorada (alguns minutos).
    profile = mu_profile(mus, delays=args.delays)
    # Cria a pasta data/processed se ela ainda não existir.
    # exist_ok evita erro quando a pasta já está lá.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Grava o perfil em Parquet.
    # É lido pelas conferências (verify/) e comparado com o R.
    profile.to_parquet(PROCESSED_DIR / "profile_mu.parquet", index=False)

    # Colunas que aparecem no resumo do terminal.
    # Só as mais úteis, para a tabela caber na tela.
    cols = ["unit", "delay", "model", "mu", "weeks", "cases", "beta", "lambda0", "loglik", "p_exposure"]
    # Ajusta temporariamente o jeito de mostrar a tabela.
    # Linhas largas e 4 algarismos deixam a leitura fácil.
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        # Mostra o perfil inteiro, ordenado.
        # A ordem fixa facilita comparar rodadas.
        print(profile[cols].sort_values(["unit", "delay", "model", "mu"]).to_string(index=False))
    # Só faz o resumo e o gráfico se houver mais de um mu.
    # Com um mu só, não existe perfil para desenhar.
    if profile["mu"].nunique() > 1:
        # Pega, para cada combinação, o mu de maior log-likelihood.
        # idxmax dentro de cada grupo dá a linha certa.
        best = profile.loc[profile.groupby(["unit", "delay", "model"])["loglik"].idxmax()]
        # Mostra o melhor mu de cada combinação.
        # Resume o perfil numa linha por combinação.
        print("\nMelhor mu (maior log-likelihood)\n", best[cols].to_string(index=False))
        # Grava o gráfico do perfil.
        # É a figura que vai para o documento e para o Teams.
        plot_profile(profile, PROCESSED_DIR / "profile_mu.png")


# Roda main só quando o arquivo é executado direto (python -m src.profile).
# Quando outro módulo importa as funções, nada roda sozinho.
if __name__ == "__main__":
    main()
