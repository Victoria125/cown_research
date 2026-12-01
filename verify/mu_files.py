"""Confere o que os arquivos de exposição de 2023 e 2024 mostram sobre o mu.

1. Os arquivos de 2023 são acumulados desde o início do experimento (nunca diminuem); o de
   mu = 4.2e-06 vem por dia. A data calculada pelo Tick bate com a data escrita no arquivo.
2. Os arquivos estranhos de 2023: o "stable" (mu_0.595) tem seis colunas, a a f, cuja soma
   acompanha o arquivo normal do mesmo mu; cada coluna é a exposição acumulada numa parte do
   estábulo (a a c sobem com a vaca nas baias 60 a 62, d a f nas baias 70 a 73). O "T"
   (mu_0.7_agent_exposureT.csv) está quebrado: cresce sem parar até estourar.
3. Em 2023, como em 2024, a exposição semanal de um mu é quase um múltiplo da de outro.
4. Como o mu entra na conta. Uma contaminação deixada há n minutos vale D * f^n, onde f é a
   fração que sobra a cada minuto. Com uma taxa de decaimento, f = e^-mu, e um mu maior apaga a
   contaminação mais depressa. Nos valores bem pequenos (contaminação antiga), a inclinação de
   log(exposição com mu) contra log(exposição com mu = 0,007) é log f(mu) / log f(0,007): com
   f = e^-mu daria mu / 0,007 (acima de 1). Nos arquivos ela é exatamente a de
   f = 1 - e^-mu em 2023 e f = 2 (1 - e^-mu) em 2024: o código guarda a fração que deveria
   sumir, e por isso um mu maior faz a bactéria durar mais. O arquivo "T" confirma: com
   mu = 0,7, 2 (1 - e^-0,7) = 1,007 é maior que 1, e o log do valor cresce 1440 * log(1,007)
   = 9,8 por dia, o que mostra também que cada passo da conta é um minuto.
5. O perfil de 2023 (por vaca, modelo com fundo) é plano entre mu = 0,007 e 0,693.
6. O arquivo de exemplo do Gustavo (daily000000007.xlsx, de 2023) não bate com nenhum
   arquivo de 2023: veio de outra rodada.

Uso: python -m verify.mu_files   (uns 3 minutos)
"""

import numpy as np
import pandas as pd

from src.glm import CI_DROP, fit_with_background
from src.load import (RAW_2023, RAW_DIR, START_2023, exposure_files, is_cumulative, load_exposure,
                      load_exposure_2023, load_infection_2023, load_raw_2023)
from src.weekly import WINDOW_DAYS, exposure_window

# Nome da coluna de exposição nos arquivos do PeDViS-BDD.
# Fica numa constante porque é usada várias vezes e é longa.
VALUE = "Contamination Load Droplet"
# Lista das conferências que falharam.
# No fim, o script diz quantas falharam e sai com erro se houver alguma.
failures = []


def check(name, ok, detail=""):
    # Mostra OK ou FALHOU com o nome da conferência e o detalhe numérico.
    # O detalhe mostra o número que sustenta a conclusão, não só o "passou".
    print(f"{'OK' if ok else 'FALHOU'}: {name}" + (f" ({detail})" if detail else ""))
    # Se falhou, guarda o nome.
    # A lista é usada para o resultado final.
    if not ok:
        # Acrescenta o nome à lista de falhas.
        # append mantém a ordem em que falharam.
        failures.append(name)


def old_contamination_slope(base: pd.Series, other: pd.Series) -> float:
    """Inclinação de log(other) contra log(base) nos valores de base abaixo de e^-100."""
    # Fica com as vaca-dias em que os dois valores são positivos e finitos.
    # log só existe para números positivos; infinito estragaria a reta.
    ok = (base > 0) & (other > 0) & np.isfinite(other)
    # Os logs dos dois valores.
    # Em escala log, um decaimento exponencial vira uma reta.
    lb, lo = np.log(base[ok]), np.log(other[ok])
    # Marca a contaminação antiga: valores com log abaixo de -100.
    # Valores tão pequenos vêm de uma contaminação só, deixada há muitos minutos, onde o decaimento domina.
    old = lb < -100
    # Ajusta uma reta e devolve a inclinação.
    # polyfit de grau 1 é a regressão linear simples.
    return float(np.polyfit(lb[old], lo[old], 1)[0])


def main():
    # 1: arquivos de 2023 acumulados ------------------------------------------------------
    # Lista os mu de 2023 que têm arquivo normal (mu_<valor>_agent_exposure.csv).
    # O "T" e o "stable" têm outro nome e ficam de fora dessa lista.
    mus23 = exposure_files(RAW_2023)
    # Separa os arquivos normais do de mu = 4.2e-06, que é diferente.
    # Os normais são de 0,007 a 0,693; o 4.2e-06 é tratado à parte.
    main23 = [mu for mu in mus23 if float(mu) >= 0.007]
    # Lê cada arquivo de 2023 como veio, uma vez só.
    # Guardar num dicionário evita ler o mesmo arquivo várias vezes.
    raw23 = {mu: load_raw_2023(f"mu_{mu}_agent_exposure.csv") for mu in mus23}
    # Para cada arquivo, diz se o valor de cada vaca nunca diminui (arquivo acumulado).
    # is_cumulative espera Agent, date e Exp; o Tick faz o papel da data (o arquivo de 0,280 já tem uma coluna "date").
    cumulative = {mu: is_cumulative(t[["Agent", "Tick", VALUE]].rename(columns={"Tick": "date", VALUE: "Exp"}))
                  for mu, t in raw23.items()}
    # Confere que os 99 arquivos normais são acumulados.
    # Se algum não fosse, tirar a diferença entre dias daria exposições erradas.
    check("2023: os arquivos normais (mu de 0,007 a 0,693) são acumulados: nenhum valor diminui",
          all(cumulative[mu] for mu in main23), f"{sum(cumulative[mu] for mu in main23)} de {len(main23)}")
    # Confere que o arquivo de 4.2e-06 não é acumulado.
    # Ele vem por dia e é usado sem tirar diferenças.
    check("2023: o arquivo de mu = 4.2e-06 vem por dia (não é acumulado)", not cumulative["4.2e-06"])
    # Pega um arquivo para conferir a data calculada pelo Tick.
    # Basta um arquivo com a coluna Date no formato dia-mês-ano.
    t = raw23["0.007"]
    # Converte o texto da data e calcula a data pelo Tick.
    # As duas precisam ser iguais para a data do load_exposure_2023 estar certa.
    same_date = pd.to_datetime(t["Date"], format="%d-%m-%Y").eq(START_2023 + pd.to_timedelta(t["Tick"] // 1440, unit="D"))
    # Confere que as datas batem em todas as linhas.
    # Garante que Tick 0 é 23/02/2023 e que cada dia tem 1440 Ticks.
    check("2023: a data calculada pelo Tick (Tick 0 = 23/02/2023, 1440 por dia) é a data escrita no arquivo",
          bool(same_date.all()))

    # 2: arquivos estranhos -----------------------------------------------------------------
    # Lê o arquivo "T" como veio.
    # É o arquivo de mu = 0,7 com um T no fim do nome.
    broken = load_raw_2023("mu_0.7_agent_exposureT.csv")[VALUE]
    # Confere se ele tem valores infinitos ou absurdos (acima de 1e300).
    # Isso só acontece com um erro de conta (estouro), não com exposição de verdade.
    check("2023: o arquivo 'T' está quebrado (valores infinitos ou acima de 1e300)",
          bool((~np.isfinite(broken)).any() or (broken.abs() > 1e300).any()),
          f"{int((~np.isfinite(broken)).sum())} infinitos, maior valor finito {broken[np.isfinite(broken)].max():.2e}")
    # Lê o "T" de novo com vaca e Tick, ordenado, para seguir cada vaca no tempo.
    # O crescimento de um dia para o outro mostra que conta o código fez.
    t = load_raw_2023("mu_0.7_agent_exposureT.csv").sort_values(["Agent", "Tick"])
    # log dos valores positivos e finitos (o resto fica vazio).
    # Em log, multiplicar por um fator a cada minuto vira somar um número fixo por minuto.
    log_t = np.log(t[VALUE].where((t[VALUE] > 0) & np.isfinite(t[VALUE])))
    # Quanto o log subiu de um dia para o outro, em dias seguidos em que o valor já era enorme (log > 200).
    # Nesses dias a conta só multiplica o que já estava lá, e o crescimento mostra o fator.
    grow = log_t.groupby(t["Agent"]).diff()[(log_t.groupby(t["Agent"]).shift() > 200) & (log_t > 200)
                                            & t["Tick"].diff().eq(1440)]
    # O crescimento esperado por dia se o fator por minuto for 2 (1 - e^-0,7) (código de 2024).
    # 1440 minutos por dia vezes o log do fator.
    expected = 1440 * np.log(2 * (1 - np.exp(-0.7)))
    # Confere que o crescimento mediano fica a menos de 10% do esperado.
    # Se cada passo fosse um dia, o esperado seria 1440 vezes menor (0,0068).
    check("2023: o 'T' cresce como 2 (1 - e^-0,7) = 1,007 por minuto (código de 2024, passo de um minuto)",
          abs(grow.median() - expected) < 0.1 * expected,
          f"log sobe {grow.median():.2f} por dia; esperado {expected:.2f}; com passo de um dia seria {expected / 1440:.4f}")
    # Lê o arquivo "stable" como veio.
    # É o arquivo de mu = 0,595 com colunas a a f no lugar de uma coluna de exposição.
    stable = load_raw_2023("mu_0.595_stable_exposure.csv")
    # Soma as colunas a a f de cada linha (vazio conta como nada).
    # A soma é o que se compara com o arquivo normal do mesmo mu.
    stable["sum"] = stable[list("abcdef")].sum(axis=1, min_count=1)
    # Junta com o arquivo normal de mu = 0,595, por vaca e Tick.
    # Mesmo mu, então os dois deveriam contar a mesma história.
    both = stable.merge(raw23["0.595"], on=["Agent", "Tick"]).dropna(subset=["sum"])
    # Correlação entre a soma do "stable" e o arquivo normal.
    # Alta correlação mostra que as colunas a a f são partes da mesma exposição.
    corr = np.corrcoef(both["sum"], both[VALUE])[0, 1]
    # Confere que a correlação passa de 0,99.
    # Mostra que somadas as colunas a a f seguem o arquivo normal.
    check("2023: o arquivo 'stable' tem as colunas a a f, e a soma delas segue o arquivo normal de mu = 0,595",
          list(stable.columns[2:8]) == list("abcdef") and corr > 0.99, f"correlação {corr:.3f}")
    # Ordena o "stable" por vaca e Tick e junta a baia de cada vaca em cada dia (arquivo de infecção).
    # Para ver em que baia a vaca estava no dia em que cada coluna subiu.
    inf_barn = load_infection_2023().assign(Tick=lambda d: (d["date"] - START_2023).dt.days * 1440)[["Agent", "Tick", "barn"]]
    # Junta a baia a cada linha do "stable".
    # inner deixa só os dias que têm status (e portanto baia).
    sb = stable.sort_values(["Agent", "Tick"]).merge(inf_barn, on=["Agent", "Tick"], how="inner")
    # Para cada coluna, marca os dias em que ela subiu em relação ao dia anterior da mesma vaca.
    # As colunas são acumuladas, então subir quer dizer que houve exposição ali naquele dia.
    went_up = {c: sb.groupby("Agent")[c].diff() > 0 for c in "abcdef"}
    # Fração das subidas de a, b e c com a vaca nas baias 60 a 62, e de d, e e f nas baias 70 a 73.
    # Se cada coluna é uma parte do estábulo, ela só sobe quando a vaca está nas baias daquela parte.
    first = pd.concat([sb.loc[went_up[c], "barn"] for c in "abc"]).between(60, 62).mean()
    second = pd.concat([sb.loc[went_up[c], "barn"] for c in "def"]).between(70, 73).mean()
    # A baia mais comum quando a, d e f sobem.
    # Mostra a correspondência mais clara entre coluna e baia.
    top = {c: int(sb.loc[went_up[c], "barn"].mode()[0]) for c in "adf"}
    # Confere que a, b e c sobem quase só nas baias 60 a 62 e d, e e f quase só nas 70 a 73.
    # Os limites (95% e 90%) deixam margem para vacas que mudam de baia no meio do dia.
    check("2023: as colunas a a f do 'stable' são a exposição em partes do estábulo (a-c: baias 60-62; d-f: baias 70-73)",
          first > 0.95 and second > 0.90,
          f"a-c sobem com a vaca nas baias 60-62 em {first:.1%} das vezes, d-f nas 70-73 em {second:.1%}; "
          f"baia mais comum: a {top['a']}, d {top['d']}, f {top['f']}")

    # 3: proporcionalidade em 2023 ----------------------------------------------------------
    # Exposição diária de cada mu normal de 2023 (já com as diferenças entre dias).
    # load_exposure_2023 faz a conversão de acumulado para diário.
    daily23 = {mu: load_exposure_2023(mu) for mu in main23}
    # Soma da janela de 7 dias para cada mu, só com janelas completas.
    # A regressão usa a soma semanal, então é ela que precisa ser comparada.
    windows = {mu: exposure_window(e).query("exp_days == @WINDOW_DAYS")["exp"] for mu, e in daily23.items()}
    # A janela de mu = 0,007, usada como referência.
    # É o menor mu dos arquivos normais.
    base = windows["0.007"]
    # Correlação de cada mu com a referência, nas mesmas vaca-semanas.
    # reindex alinha as linhas pela vaca e pela data.
    corrs = {mu: np.corrcoef(base, w.reindex(base.index))[0, 1] for mu, w in windows.items()}
    # Razão entre mu = 0,693 e 0,007 nas semanas com exposição de pelo menos 1 nos dois.
    # Valores minúsculos (como 1e-200) só refletem a contaminação antiga e dariam razões sem sentido.
    pos = (base > 1) & (windows["0.693"].reindex(base.index) > 1)
    # A razão em cada semana.
    # A mediana e os percentis mostram se ela é estável.
    ratio = windows["0.693"].reindex(base.index)[pos] / base[pos]
    # Confere correlação de pelo menos 0,999 para todos os mu.
    # É a mesma situação de 2024: mudar o mu só muda a escala.
    check("2023: exposições semanais de todos os mu com correlação >= 0,999 com mu = 0,007",
          min(corrs.values()) >= 0.999,
          f"mínimo {min(corrs.values()):.5f}; mu = 0,693 é {ratio.median():.2f} vezes mu = 0,007 "
          f"(5-95%: {ratio.quantile(0.05):.2f}-{ratio.quantile(0.95):.2f})")

    # 4: o papel do mu nos dois anos --------------------------------------------------------
    # Os mu de 2024 comparados com 0,007.
    # Vão do menor ao maior dos arquivos de 2024.
    mus24 = ["0.014", "0.035", "0.07", "0.105", "0.14", "0.196"]
    # Exposição de 2024 com mu = 0,007, indexada por vaca e data.
    # O índice alinha as mesmas vaca-dias entre os arquivos.
    base24 = load_exposure("0.007").set_index(["Agent", "date"])["Exp"]
    # Inclinação da contaminação antiga para cada mu de 2024.
    # reindex garante que as vaca-dias são as mesmas.
    slopes24 = {mu: old_contamination_slope(base24, load_exposure(mu).set_index(["Agent", "date"])["Exp"].reindex(base24.index))
                for mu in mus24}
    # Os mu de 2023 comparados com 0,007.
    # Cobrem a faixa inteira dos arquivos normais.
    mus23_test = ["0.014", "0.035", "0.070", "0.140", "0.280", "0.420", "0.693"]
    # Exposição diária de 2023 com mu = 0,007, indexada por vaca e data.
    # Já vem como diferença entre dias.
    base23 = daily23["0.007"].set_index(["Agent", "date"])["Exp"]
    # Inclinação da contaminação antiga para cada mu de 2023.
    # Mesma conta de 2024, com os arquivos de 2023.
    slopes23 = {mu: old_contamination_slope(base23, daily23[mu].set_index(["Agent", "date"])["Exp"].reindex(base23.index))
                for mu in mus23_test}
    # Para cada ano, compara a inclinação com a fórmula f que o código parece usar.
    # 2023: f = 1 - e^-mu; 2024: f = 2 (1 - e^-mu). Com uma taxa de verdade, f = e^-mu.
    for year, slopes, k in [("2024", slopes24, 2), ("2023", slopes23, 1)]:
        # A inclinação prevista pela fórmula: log f(mu) / log f(0,007).
        # É o que a inclinação vale se a contaminação antiga for D * f^n.
        predicted = {mu: np.log(k * (1 - np.exp(-float(mu)))) / np.log(k * (1 - np.exp(-0.007))) for mu in slopes}
        # Maior diferença entre a inclinação observada e a prevista.
        # Perto de zero quer dizer que a fórmula explica os arquivos.
        gap = max(abs(slopes[mu] - predicted[mu]) for mu in slopes)
        # Texto com cada mu: observado, fórmula e o que daria uma taxa de decaimento.
        # Assim a pessoa vê que a taxa de verdade daria números muito diferentes.
        detail = "; ".join(f"mu {mu}: {slopes[mu]:.3f} vs {predicted[mu]:.3f} (taxa e^-mu daria {float(mu) / 0.007:.0f})"
                           for mu in slopes)
        # Confere que a diferença é menor que 0,01 em todos os mu.
        # Com uma taxa de decaimento as inclinações seriam todas acima de 1.
        formula = "1 - e^-mu" if k == 1 else "2 (1 - e^-mu)"
        check(f"{year}: a contaminação que sobra a cada minuto é {formula}, não e^-mu: um mu maior faz a bactéria "
              "durar mais", gap < 0.01, detail)

    # 5: perfil de 2023 ---------------------------------------------------------------------
    # Lê o arquivo de infecção de 2023, que já vem por dia.
    # Dele saem quem estava em risco e quem virou caso.
    inf = load_infection_2023().sort_values(["Agent", "date"])
    # O status de infecção do dia de status anterior da mesma vaca.
    # Em risco = saudável no dia anterior, como em 2024.
    inf["prev"] = inf.groupby("Agent")["INFECTED"].shift()
    # Fica com as vaca-dias em risco e marca como caso as que estão infectadas.
    # eq(False) exclui o primeiro dia de cada vaca (sem dia anterior).
    at_risk = inf[inf["prev"].eq(False)].assign(C=lambda d: d["INFECTED"].astype(int))[["Agent", "date", "C"]]
    # Ajusta o modelo com fundo para cada mu normal, com a janela de 7 dias antes de cada dia.
    # Mesmas linhas para todo mu (janelas completas), para os log-likelihoods serem comparáveis.
    logliks = {}
    # Passa por cada mu normal.
    # Cada mu é um ponto do perfil.
    for mu, e in daily23.items():
        # Junta a janela de exposição de cada vaca-dia em risco, só com janelas completas.
        # inner join descarta os dias sem os 7 dias anteriores (o começo do experimento).
        weeks = at_risk.join(exposure_window(e).query("exp_days == @WINDOW_DAYS")["exp"], on=["Agent", "date"], how="inner")
        # Ajusta o modelo e guarda o log-likelihood.
        # É o mesmo modelo usado em 2024 (src/glm.py).
        logliks[mu] = fit_with_background(weeks)["loglik"]
    # Os log-likelihoods como série, com o mu como índice.
    # Facilita achar o máximo, o mínimo e o melhor mu.
    prof = pd.Series(logliks)
    # Confere que o perfil varia menos que 1,92 e quantos casos entraram.
    # Abaixo de 1,92 os dados não conseguem separar nenhum par de mu.
    check("2023: perfil plano entre mu = 0,007 e 0,693 (variação menor que 1,92)",
          prof.max() - prof.min() < CI_DROP,
          f"{len(weeks)} vaca-dias em risco, {int(weeks['C'].sum())} casos novos, variação {prof.max() - prof.min():.3f}")

    # 6: o arquivo de exemplo do Gustavo ------------------------------------------------------
    # Lê o exemplo que ele mandou em 16/10 (de 2023).
    # Fica em data/raw, junto com os arquivos de 2024.
    tpl = pd.read_excel(RAW_DIR / "daily000000007.xlsx")
    # Calcula o Tick de cada linha do exemplo a partir da data.
    # O Tick é a chave que liga o exemplo aos arquivos de 2023.
    tpl["Tick"] = (tpl["date"] - START_2023).dt.days * 1440
    # Para cada arquivo de 2023, a fração de linhas do exemplo com o mesmo valor (bruto ou diário).
    # Se algum arquivo fosse a origem do exemplo, essa fração seria perto de 1.
    match = {}
    # Passa por todos os arquivos de 2023.
    # Inclui o 4.2e-06, que tem valores pequenos como os do exemplo.
    for mu, t in raw23.items():
        # Põe o valor diário ao lado do bruto (diferença entre dias quando o arquivo é acumulado).
        # O exemplo pode ter usado qualquer um dos dois.
        t = t.sort_values(["Agent", "Tick"]).assign(day=lambda d: d.groupby("Agent")[VALUE].diff().fillna(d[VALUE]))
        # Junta com o exemplo por vaca e Tick.
        # left mantém todas as linhas do exemplo.
        m = tpl.merge(t, on=["Agent", "Tick"], how="left")
        # Maior fração de valores iguais (com folga de 0,01%), bruto ou diário.
        # isclose compara números decimais sem exigir igualdade exata.
        match[mu] = max(np.isclose(m["Exp"], m[VALUE], rtol=1e-4, atol=0).mean(),
                        np.isclose(m["Exp"], m["day"], rtol=1e-4, atol=0).mean())
    # Confere que nenhum arquivo explica mais de 5% das linhas do exemplo.
    # Mostra que o exemplo veio de outra rodada, que não está na pasta.
    check("o exemplo daily000000007.xlsx (2023) não bate com nenhum arquivo de 2023",
          max(match.values()) < 0.05,
          f"{len(tpl)} linhas, exposição máxima {tpl['Exp'].max():.1e}; melhor arquivo bate em {max(match.values()):.0%}")

    # Resultado final: quantas conferências falharam.
    # Uma linha só no fim, para ver de longe se tudo passou.
    print(f"\n{len(failures)} falha(s)" if failures else "\nTodas as conferências passaram.")
    # Devolve 1 se algo falhou e 0 se tudo passou.
    # O terminal (e qualquer automação) usa esse número para saber se deu certo.
    return 1 if failures else 0


# Roda main só quando o arquivo é executado direto (python -m verify.mu_files).
# SystemExit passa o 0 ou 1 de main para o terminal.
if __name__ == "__main__":
    raise SystemExit(main())
