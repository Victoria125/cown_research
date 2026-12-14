# cown_research

> **Nota de versão:** este README descreve o pipeline anterior. Para a revisão de 3 de dezembro e suas ressalvas científicas, consulte [reanalysis_2026_12_03/README.md](reanalysis_2026_12_03/README.md). As alegações abaixo sobre a fórmula do simulador são hipóteses baseadas nos arquivos exportados, não uma verificação do código-fonte do PeDViS-BDD; a conclusão anterior de 16 dias não foi mantida na reanálise.

Transmissão ambiental de dermatite digital em vacas leiteiras (Dairy Campus), com Gustavo Monti
(WUR). A exposição de cada vaca vem do modelo PeDViS-BDD; o status das patas vem da avaliação
semanal. O objetivo é estimar a taxa de transmissão com um GLM binomial (link cloglog) e comparar
os valores de μ, como em Chang & de Jong (2023, Epidemics 42:100672).

## Como rodar

Os arquivos do e-mail "working files" (16/10/2026) ficam em `data/raw/`, que está fora do git.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\nbstripout.exe --install --attributes .gitattributes  # tira as saídas dos notebooks no commit

.\.venv\Scripts\python.exe -m src.daily 0.07    # data/processed/daily_mu0.07.parquet
.\.venv\Scripts\python.exe -m src.weekly 0.07   # data/processed/weekly_mu0.07.parquet
.\.venv\Scripts\python.exe -m src.glm           # data/processed/glm_*.parquet
.\.venv\Scripts\python.exe -m src.sensitivity   # data/processed/sensitivity_*.parquet (uns 20 min)
.\.venv\Scripts\python.exe -m src.export 0.07   # data/processed/for_gustavo/daily_mu0.07.xlsx
.\.venv\Scripts\python.exe -m src.profile       # data/processed/profile_mu.parquet (todos os mu de data/raw)
.\.venv\Scripts\pytest.exe
```

O resumo do trabalho em inglês, para o Gustavo e para o artigo, está em `docs/what_i_did.md`.

Para outros valores de μ, basta passar mais de um valor: `python -m src.weekly 0.07 0.1`.
Os resultados ficam em `notebooks/summary.ipynb` (dados) e `notebooks/glm.ipynb` (regressão).

## Versão em R

`R/dd_functions.R` e `R/run_analysis.R` refazem a análise inteira em R (R base e `readxl`), com comentários
em inglês: tabelas diária e semanal, os dois modelos, a definição de caso e o atraso.

```powershell
Rscript R/run_analysis.R                      # imprime as tabelas
Rscript R/run_analysis.R pasta                # também grava as tabelas em CSV na pasta
.\.venv\Scripts\python.exe -m verify.compare_r pasta   # confere o R contra o Python
```

As tabelas diária e semanal saem idênticas às do Python, e as estimativas iguais até 1e-4 relativo. Só os
p de permutação e os intervalos de bootstrap variam um pouco, porque os sorteios são diferentes.

## Arquivos gerados

- **daily**: uma linha por vaca por dia, com as colunas do exemplo do Gustavo (`Agent`, `barn`,
  `date`, `Exp`, `LA`, `RA`, `INFECTED`, `C`, `I`, `S`, `N`, `Ct`) e mais: `barn_move` (dia de
  troca de baia), `first_day`, `days_since_prev` (tamanho do buraco antes da linha), `at_risk`
  (vaca saudável no dia anterior), `legs_at_risk` (patas saudáveis no dia anterior) e o status por
  semana da reunião de 24/11: `NC` (a coluna NC original do arquivo de infecção, como o Gustavo
  pediu em 30/11; o único dia vazio vira 0), `NC_calc` (a mesma ideia recalculada de LA/RA, para
  conferir) e `S_legs`, `I_legs`, `NC_legs` (patas saudáveis, já infectadas e novas; somam 2).
- **for_gustavo/daily_mu\*.xlsx**: o mesmo arquivo diário para o Gustavo, no formato da reunião
  (S, I, NC por vaca e por pata, com I = infectada e não NC), com uma aba explicando cada coluna e
  uma aba com as conferências.
- **profile_mu**: os dois modelos, por vaca e por pata, com a janela original e com atraso de 16
  dias, para cada arquivo de exposição (cada μ), nas mesmas semanas: o perfil de verossimilhança.
- **weekly**: uma linha por vaca por avaliação (quinta), a unidade da regressão. `S` e
  `legs_at_risk` são o status na véspera, `C` e `Ct` os casos novos na avaliação, `exp` a exposição
  somada nos 7 dias antes (do arquivo de exposição inteiro), `exp_days` quantos desses dias têm
  exposição e `complete` se são os 7.
- **glm_pedvis_mu0.07**: os dois modelos com a exposição do PeDViS-BDD, com as semanas completas e
  com os dias disponíveis.
- **glm_barn_profile**: os dois modelos com a exposição por baia, para cada μ de 0,01 a 10 por dia.
- **sensitivity_case_definition**: os dois modelos com a janela original para cada definição de caso
  (1, 2 ou 3 avaliações saudáveis antes do caso).
- **sensitivity_delay** e **sensitivity_delay_profile**: o atraso entre infecção e lesão estimado para
  cada definição de caso, com e sem as 3 vacas de dados contraditórios: perfil da verossimilhança,
  IC do atraso, teste da exposição corrigido pela escolha do atraso (permutação) e IC de β e do
  atraso por bootstrap de vacas.

## Modelos

- **Exposição do PeDViS-BDD** (arquivo do Gustavo): por vaca, a partir do rastreamento. Não dá
  para recalcular: na mesma baia e no mesmo dia, as vacas têm exposições muito diferentes.
- **Exposição por baia** (`src/barn.py`): as equações 2 e 3 de Chang & de Jong, com a escala
  φ(μ) = μ² / (μ − 1 + e^−μ). A contaminação da baia cresce com as vacas infectadas e decai à taxa
  μ; cada vaca recebe a exposição da baia dividida pelo número de vacas. Calcula qualquer μ, mas é
  outro modelo: não reproduz o PeDViS-BDD.
- **Regressão** (`src/glm.py`), por semana em risco:
  - sem fundo, `p = 1 − exp(−β·exp)`: o GLM cloglog com offset log(exp) do artigo;
  - com fundo, `p = 1 − exp(−(λ₀·7 + β·exp))`: λ₀ é o risco que não vem do piso.
  Os dois são ajustados por máxima verossimilhança, com IC de β por perfil. μ é escolhido pelo
  AIC; dAIC < 2 é compatível com os dados.

## Decisões

- O status é recalculado a partir de LA e RA. As colunas NC, S e I do arquivo de infecção não são
  usadas (a NC marca a semana inteira depois de um caso).
- A avaliação é semanal, às quintas, e o status vale até a seguinte. Nenhuma pata muda de status
  fora de quinta, e `src/weekly.py` dá erro se isso acontecer.
- Linhas repetidas saem. No dia de troca de baia a vaca aparece nas duas baias; fica a de destino
  (a do próximo dia) e o dia é marcado em `barn_move`.
- Primeiro dia da vaca: não há dia anterior, então não há caso novo. Vaca já infectada no primeiro
  dia conta como I.
- Buraco na sequência de dias: compara com o último dia observado.
- Recuperação: a vaca volta a S e pode ter um caso novo depois.
- Pata nova numa vaca já infectada, ou troca de pata no mesmo dia: `Ct = 1`, mas `C = 0`.
- A regressão usa a tabela semanal, não as linhas diárias: os casos só aparecem nas quintas, então
  nos outros dias `C = 0` por construção.
- A exposição da semana soma os 7 dias antes da avaliação; o próprio dia da avaliação fica de fora.
  A soma é feita direto nos 7 valores, porque a soma móvel do pandas deixa resíduos de
  arredondamento onde deveria dar zero.
- A janela do PeDViS-BDD soma o arquivo de exposição inteiro, não só os dias do arquivo de infecção:
  a vaca pode sumir do arquivo de infecção por alguns dias com a exposição ainda registrada. O modelo
  por baia só existe nos dias do arquivo de infecção.
- Modelo por baia: a baia começa em equilíbrio com as vacas infectadas do primeiro dia, porque já
  havia infectadas antes do início dos dados. Dias sem vacas na baia contam como zero infectadas.
- O modelo sem fundo não admite caso com exposição zero, então essas semanas ficam de fora. No
  perfil por baia, entram só as semanas com exposição > 0 em todos os μ, para os AIC serem
  comparáveis. O modelo com fundo usa todas as semanas em risco.
- Para comparar o PeDViS-BDD com o modelo por baia, os dois são ajustados nas mesmas semanas.
- Definição de caso (`min_healthy` em `src/weekly.py`): metade das "recaídas" (10 de 20) vem depois de uma
  única avaliação saudável, o que pode ser a mesma lesão oscilando. Com `min_healthy = k`, a semana só está
  em risco se a vaca estava saudável nas k checagens anteriores (as quintas e o primeiro dia). O padrão é 1,
  a definição original. Com k ≥ 2, vacas recém-chegadas também precisam de k checagens antes de entrar.
- Atraso (`delay`): a janela pode terminar alguns dias antes da avaliação, para o tempo entre a infecção e
  a lesão ser vista. Em `src/sensitivity.py` o atraso é estimado pela verossimilhança (as mesmas semanas para
  todos os atrasos), e o teste da exposição é corrigido pela escolha do atraso.
- Vacas que só aparecem no arquivo de exposição ficam de fora (não têm status): o Gustavo
  confirmou na reunião de 24/11 que é dado faltando e deve sair. Vaca-dias sem exposição ficam com
  `Exp` vazio, para não quebrar a sequência de status.
- Vaca que chega já infectada (de outra baia) é caso (I), não caso novo (reunião de 24/11).
- `NC` é a coluna original do arquivo (pedido do Gustavo, 30/11). Na prática ela é "alguma pata
  nova na semana" (igual a `NC_legs > 0` em 99,84% dos vaca-dias): também marca a segunda pata de
  uma vaca já infectada (3150 e 3370) e as vacas já infectadas no primeiro dia (2941, 3370, 3733).
  Essas vacas não estavam em risco, então nas semanas em risco a NC é exatamente o `C` da
  regressão, que não muda (um teste confere isso).
- Modelo por pata: casos = patas novas (`Ct`), em risco = patas saudáveis na véspera
  (`legs_at_risk`), as duas patas com a exposição da vaca.
- A análise usa a exposição do PeDViS-BDD; o modelo por baia ficou só como comparação (reunião de
  24/11).

## Verificação

Ferramentas para conferir, por outro caminho, tudo o que o pipeline faz:

- `python -m verify.audit` grava `verify/report/audit_report.md` (fora do git, tem IDs de vacas). Confere
  que os arquivos brutos são os anexos do e-mail (sha256), que nenhuma linha some sem explicação, as regras
  contra o exemplo do Gustavo, o status contra as colunas NC/S/I do arquivo, uma reimplementação com laços
  simples, a exposição por baia contra a integração numérica da EDO, a regressão contra o statsmodels e
  contra dados simulados, e como o resultado muda com outras escolhas de janela.
- `verify/lean_status/` também prova que exigir mais avaliações saudáveis (`min_healthy`) só tira casos,
  nunca cria, e que k = 1 é a definição original; um teste confere o Python nas 90 combinações.
- `verify/lean_status/` prova em Lean 4 as regras de status (S + I + C = 1, caso novo só depois de dia
  saudável, primeiro dia nunca é caso etc.), para as 20 combinações possíveis de patas. `lake build` confere
  as provas; `tests/test_verification.py` confere que o Python dá a mesma resposta que o Lean.
- `tests/test_verification.py` roda as verificações principais com o `pytest`.
- `python -m verify.claims` grava `verify/report/claims_report.md`: confere, uma por uma, as afirmações sobre os
  dados, os resultados (com teste exato de Fisher, GEE por vaca e permutação para a escolha da janela) e o que
  foi achado na internet (GitHub, Zenodo, Software Heritage), com um veredito para cada uma.
- `python -m verify.flat_profile` confere o perfil plano de μ (2024): a variação, o limiar de 1,92, a
  proporcionalidade das exposições, a conta da prova em Lean nos dados, um controle negativo (μ
  verdadeiro 0,07 e ~5× mais casos: continua plano) e um controle positivo (exposição por baia, μ
  verdadeiro 0,05: o perfil tem pico). `lake build FlatProfile` em `verify/lean_math/` prova que
  exposições proporcionais dão exatamente o mesmo melhor log-likelihood (o β absorve a escala).
- `python -m verify.mu_files` confere os arquivos de 2023 (acumulados desde o início; o de 4.2e-06 é
  diário; o "T" está quebrado; as colunas a a f do "stable" são partes do estábulo) e mostra que, a
  cada minuto, o código guarda 1 − e^(−μ) (2023) ou 2(1 − e^(−μ)) (2024) da contaminação, não e^(−μ).
- `verify/lean_math/` prova em Lean 4 com Mathlib que a regressão cloglog com offset log(exp) é o próprio modelo
  de transmissão, que a exposição com um μ não determina a exposição com outro μ, a escala φ(μ) (incluindo a
  integral do primeiro dia), a meia-vida com μ = 0,01 e a aritmética das frases sobre os resultados. Usa a
  mesma versão da Mathlib de `cown_lean/` (`.lake/packages` pode ser um link para a pasta de lá).

Achados da auditoria (16/11/2026):

- **A janela de exposição perdia dias (corrigido).** Ela era montada a partir do arquivo diário, que só tem
  os dias do arquivo de infecção. Quando a vaca sumia desse arquivo, a exposição desses dias ficava de fora,
  mesmo existindo no arquivo de exposição: 165 semanas em risco (2 casos). Agora as semanas completas são
  1.965, não 1.802, com 33 casos em vez de 31. A conclusão não mudou: com fundo, o melhor β continua zero.
- **Com a exposição de 15 a 21 dias antes da avaliação**, o modelo com fundo prefere a exposição ao risco
  constante (ΔAIC ≈ −6, p ≈ 0,002). Pode ser o tempo entre a infecção e a lesão ser vista; várias janelas foram
  testadas, então só vale se houver motivo biológico para esse atraso.
- **O arquivo de infecção se contradiz em 32 vaca-dias** (vacas 2611, 2678 e 4065): LA/RA e S/I/NC dizem
  coisas diferentes. O código usa LA/RA.

## Pendências

Combinado na reunião de 24/11: o Gustavo manda os arquivos de exposição de 2024 para os outros μ
(e depois os de 2023, que ficam separados); ela manda o arquivo diário mesclado, o código em R
comentado e um documento do que foi feito (`docs/what_i_did.md`), tudo no Teams
"DD_NLAS_Vitoria-Gustavo". O código fica no GitHub.

Arquivos de 2024 (Teams, Data sets/2024, baixados em 30/11 para `data/raw`): 27 arquivos, μ de 0 a
0,196 de 0,007 em 0,007. O de μ = 0 só tem nan (o código pula); faltam 0,028 e 0,049. Resultado:
**o perfil é plano** (o log-likelihood muda no máximo 0,023 com fundo e 0,124 sem fundo, longe
dos 1,92 necessários; `python -m verify.flat_profile` confere isso e roda os controles), porque as exposições de μ diferentes são proporcionais (correlação 1,000, razão
~50 entre μ = 0,196 e 0,007 em toda vaca-semana): mudar μ só muda a escala, e o β compensa.
`data/processed/profile_mu.png` mostra o perfil.

Arquivos de 2023 (Teams, Data sets/2023, em `data/raw/2023`, separados de 2024): `infected_daily.xlsx`
(já no formato diário; 170 vacas, 23/02 a 06/05/2023, só 7 casos novos) e 99 arquivos de exposição,
μ de 0,007 a 0,693, **acumulados desde o início** (`load_exposure_2023` tira a diferença entre dias).
O perfil de 2023 também é plano (variação 0,074). **A causa está no código do PeDViS-BDD**: a cada
minuto ele guarda 1 − e^(−μ) da contaminação (2023) ou 2(1 − e^(−μ)) (2024), a fração que deveria
sumir, em vez de e^(−μ). Isso bate em todos os arquivos que dá para testar (os 98 de 2023 e os 25 de
2024, com erro de no máximo 0,00032; o de 4.2e-06 tem só um valor pequeno e não dá para testar; o erro
de cada arquivo fica em `verify/report/mu_formula_check.md`), e o arquivo
"T" (μ = 0,7, onde 2(1 − e^(−0,7)) = 1,007 > 1) cresce 9,80 por dia em log, exatamente o previsto com
passo de um minuto. Por isso a bactéria morre em minutos para todo μ, o μ só muda a escala e diminuir
o μ fez a bactéria viver menos, não mais. As colunas a a f do arquivo "stable" são a exposição em
partes do estábulo (a–c: baias 60–62; d–f: baias 70–73). Detalhes em `docs/what_i_did.md`, seção 6.

Perguntas para o Gustavo:

1. Se dá para corrigir o decaimento no código do PeDViS-BDD (guardar e^(−μ), não 1 − e^(−μ)) e
   refazer os arquivos, e se o μ fica por minuto ou por dia. Unidade de β (ele vai explicar).
2. ~~Por que 59 vacas só têm exposição~~: dado faltando, sai (reunião de 24/11). As 15 vacas que só
   têm status ficam, com `Exp` vazio.
3. A falta de exposição não é aleatória: exigir os 7 dias derruba 11% das semanas em risco (231 de
   2.196), mas 21% dos casos (9 de 42). O que faz o rastreamento falhar perto dos casos (vaca
   tratada ou separada, tag sem bateria)? Na regressão, rodar as duas versões: (a) só semanas
   completas; (b) com os dias disponíveis.
4. ~~Três vacas já infectadas no primeiro dia~~ (2941 e 3370 em 30/05/2024; 3733 em 17/10/2024):
   contam como I, não como caso novo (reunião de 24/11: vaca que chega infectada "is a case").
5. Vaca 3370 em 29/08/2024: a pata direita sara e a esquerda adoece no mesmo dia. Pode ser troca de
   lado na anotação, e não uma infecção nova. Aqui conta como `Ct = 1`, `C = 0`; a NC conta como
   caso novo.

A conferir no artigo: se o dia da avaliação e o da avaliação anterior entram na soma da exposição.

Limitação conhecida: há casos novos com exposição zero na semana (ordenha, vacas fora do estudo).
