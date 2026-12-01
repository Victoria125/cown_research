"""Compara a versão em R (R/run_analysis.R) com o Python, tabela por tabela.

Uso:
    Rscript R/run_analysis.R <pasta>
    .venv\\Scripts\\python -m verify.compare_r <pasta>

As tabelas diária e semanal têm de ser iguais; as estimativas, iguais até 1e-4 relativo.
Os p de permutação e os intervalos de bootstrap usam sorteios diferentes em R e em Python,
então só se confere que ficam próximos.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.daily import build_daily
from src.load import PROCESSED_DIR, load_exposure
from src.weekly import build_weekly


def main(folder: str):
    # A pasta onde o R gravou as tabelas em CSV.
    # Path deixa montar os caminhos com / em qualquer sistema.
    out = Path(folder)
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

    # Monta o diário em Python, ordenado por vaca e data.
    # A mesma ordem do R permite comparar linha a linha.
    daily = build_daily("0.07").sort_values(["Agent", "date"]).reset_index(drop=True)
    # Lê o diário do R, com a data como data, na mesma ordem.
    # parse_dates evita comparar texto com data.
    r_daily = pd.read_csv(out / "daily.csv", parse_dates=["date"]).sort_values(["Agent", "date"]).reset_index(drop=True)
    # Confere que os dois têm as mesmas vaca-dias, na mesma ordem.
    # Sem isso, comparar as colunas não faria sentido.
    check("diário: mesmas vaca-dias", len(daily) == len(r_daily)
          and (daily["Agent"] == r_daily["Agent"]).all() and (daily["date"] == r_daily["date"]).all(), f"{len(daily):,} linhas")
    # Passa por cada coluna de status.
    # Cada uma precisa ser idêntica nas duas versões.
    for col in ["barn", "LA", "RA", "INFECTED", "C", "I", "S", "N", "Ct", "barn_move", "first_day", "at_risk", "legs_at_risk",
                "NC", "NC_calc", "S_legs", "I_legs", "NC_legs"]:
        # Compara a coluna como número inteiro.
        # O R grava TRUE/FALSE e o Python True/False; como inteiro, os dois viram 1/0.
        check(f"diário: coluna {col} igual", (daily[col].astype(int) == r_daily[col].astype(int)).all())
    # Compara os dias desde a linha anterior (com vazio no primeiro dia).
    # equals trata dois vazios como iguais, o que == não faz.
    check("diário: days_since_prev igual", daily["days_since_prev"].astype("float").equals(r_daily["days_since_prev"].astype("float")))
    # Compara a exposição com tolerância relativa de 1e-12 (vazio vira -1 nos dois).
    # Números decimais podem diferir no último algarismo ao passar pelo CSV.
    check("diário: Exp igual (1e-12 relativo)", np.allclose(daily["Exp"].fillna(-1), r_daily["Exp"].fillna(-1), rtol=1e-12, atol=0))

    # Monta a tabela semanal em Python.
    # Com a exposição inteira, como o R faz.
    weekly = build_weekly(daily, load_exposure("0.07"))
    # Lê a tabela semanal do R, na mesma ordem.
    # parse_dates para comparar datas com datas.
    r_weekly = pd.read_csv(out / "weekly.csv", parse_dates=["date"]).sort_values(["Agent", "date"]).reset_index(drop=True)
    # Confere que as duas têm as mesmas linhas.
    # Base para comparar as colunas.
    check("semanal: mesmas linhas", len(weekly) == len(r_weekly) and (weekly["Agent"] == r_weekly["Agent"]).all()
          and (weekly["date"] == r_weekly["date"]).all(), f"{len(weekly):,} linhas")
    # Passa por cada coluna inteira da tabela semanal.
    # Cada uma precisa ser idêntica.
    for col in ["barn", "S", "C", "legs_at_risk", "Ct", "exp_days", "complete"]:
        # Compara a coluna como inteiro.
        # Mesmo motivo do diário (TRUE/FALSE do R).
        check(f"semanal: coluna {col} igual", (weekly[col].astype(int) == r_weekly[col].astype(int)).all())
    # Compara a exposição somada com tolerância de 1e-12.
    # Mesma razão da exposição diária.
    check("semanal: exp igual (1e-12 relativo)", np.allclose(weekly["exp"].fillna(-1), r_weekly["exp"].fillna(-1), rtol=1e-12, atol=0))

    # Lê a tabela das definições de caso do Python.
    # Foi gravada por src/sensitivity.py.
    cases = pd.read_parquet(PROCESSED_DIR / "sensitivity_case_definition.parquet")
    # Lê a mesma tabela do R.
    # Gravada por R/run_analysis.R.
    r_cases = pd.read_csv(out / "case_definition.csv")
    # Confere semanas e casos iguais.
    # São contagens, então precisam ser idênticas.
    check("definição de caso: semanas e casos iguais",
          (cases[["weeks", "cases"]].to_numpy() == r_cases[["weeks", "cases"]].to_numpy()).all())
    # Passa pelas estimativas.
    # Vêm de otimizadores diferentes, então a comparação tem tolerância.
    for col in ["beta_without_background", "beta_high", "lambda0", "p_exposure", "dAIC_vs_constant"]:
        # Compara com tolerância relativa de 1e-4.
        # Otimizadores diferentes param em pontos muito próximos, mas não idênticos.
        check(f"definição de caso: {col} igual (1e-4 relativo)", np.allclose(cases[col], r_cases[col], rtol=1e-4, atol=1e-12))
    # Confere que o beta com fundo é zero nas duas versões.
    # Na janela original o melhor beta é zero; comparar zero com tolerância relativa não funciona.
    check("definição de caso: β com fundo é zero nos dois", (cases["beta"] < 1e-12).all() and (r_cases["beta"] < 1e-12).all())

    # Lê o resumo do atraso do Python.
    # Gravado por src/sensitivity.py.
    delay = pd.read_parquet(PROCESSED_DIR / "sensitivity_delay.parquet")
    # Lê o resumo do atraso do R.
    # Gravado por R/run_analysis.R.
    r_delay = pd.read_csv(out / "delay.csv")
    # Passa pelas colunas inteiras.
    # Contagens e atrasos precisam ser idênticos.
    for col in ["weeks", "cases", "best_delay", "delay_low", "delay_high"]:
        # Compara a coluna exatamente.
        # São números inteiros.
        check(f"atraso: {col} igual", (delay[col].to_numpy() == r_delay[col].to_numpy()).all())
    # Passa pelas estimativas do atraso.
    # Vêm de otimizadores, então com tolerância.
    for col in ["beta", "lr", "p_best_delay"]:
        # Compara com tolerância relativa de 1e-4.
        # Mesmo motivo das definições de caso.
        check(f"atraso: {col} igual (1e-4 relativo)", np.allclose(delay[col], r_delay[col], rtol=1e-4, atol=1e-12))
    # Diferença entre os p de permutação do Python e do R.
    # Os sorteios são diferentes nas duas linguagens, então os p não batem exatamente.
    gap = (delay["p_corrected"] - r_delay["p_corrected"]).abs()
    # Confere que a diferença é menor que 0,08 em todas as linhas.
    # Com 300 sorteios, essa variação é normal; acima disso seria sinal de erro.
    check("atraso: p de permutação próximo (sorteios diferentes, 300 cada)", (gap < 0.08).all(),
          "; ".join(f"{p:.3f}/{r:.3f}" for p, r in zip(delay["p_corrected"], r_delay["p_corrected"])))

    # Lê o perfil de mu do Python.
    # Gravado por src/profile.py.
    profile = pd.read_parquet(PROCESSED_DIR / "profile_mu.parquet")
    # Lê o perfil de mu do R.
    # Gravado por R/run_analysis.R.
    r_profile = pd.read_csv(out / "profile_mu.csv")
    # Troca os nomes dos modelos do R (inglês) pelos do Python (português).
    # Sem isso, a junção abaixo não acharia as linhas.
    r_profile["model"] = r_profile["model"].map({"with background": "com fundo", "without background": "sem fundo"})
    # Colunas que identificam cada linha do perfil.
    # A junção usa todas elas.
    keys = ["unit", "delay", "model", "mu"]
    # Junta as duas versões lado a lado (as do R ganham o sufixo _r).
    # Assim cada linha tem o valor do Python e o do R.
    both = profile.merge(r_profile, on=keys, suffixes=("", "_r"))
    # Confere que as duas têm as mesmas linhas.
    # Se a junção perdesse linhas, faltaria algum mu em uma das versões.
    check("perfil de mu: mesmas linhas", len(both) == len(profile) == len(r_profile), f"{len(both)} linhas")
    # Confere semanas e casos iguais.
    # São contagens.
    check("perfil de mu: semanas e casos iguais",
          (both["weeks"] == both["weeks_r"]).all() and (both["cases"] == both["cases_r"]).all())
    # Passa pelas estimativas do perfil.
    # Com tolerância.
    for col in ["loglik", "beta", "beta_high"]:
        # Compara com tolerância relativa de 1e-4.
        # Otimizadores diferentes.
        check(f"perfil de mu: {col} igual (1e-4 relativo)", np.allclose(both[col], both[f"{col}_r"], rtol=1e-4, atol=1e-12))

    # Resultado final.
    # Uma linha só, para ver de longe se tudo bateu.
    print(f"\n{len(failures)} falha(s)" if failures else "\nR e Python concordam em tudo.")
    # Devolve 1 se algo falhou e 0 se tudo passou.
    # O terminal usa esse número para saber se deu certo.
    return 1 if failures else 0


# Roda main só quando o arquivo é executado direto, com a pasta do R como argumento.
# sys.exit passa o 0 ou 1 para o terminal.
if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
