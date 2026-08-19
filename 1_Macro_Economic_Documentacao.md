# Documentação — `1_Macro_Economic.py`

Pipeline de coleta de variáveis macroeconômicas utilizadas como features exógenas nos modelos de previsão (BiLSTM e Temporal Fusion Transformer) do projeto de TCC/IC.

Este documento contém o racional metodológico, as fontes de dados e as referências de cada função implementada em `1_Macro_Economic.py`. O código-fonte mantém apenas comentários mínimos apontando para as seções correspondentes deste arquivo.

---

## Visão geral do pipeline

| Variável | Fonte | Requer chave de API | Interpolação (trimestral → diária) |
|---|---|---|---|
| Selic | Bacen SGS | Não | Não |
| Fed Funds Rate | FRED | Sim | Não |
| Taxa BoJ | FRED | Sim | Não |
| Taxa BoC | Valet API (Bank of Canada) | Não | Não |
| PIB Brasil | Bacen SGS | Não | Sim |
| PIB EUA | FRED | Sim | Sim |
| PIB Japão | FRED | Sim | Sim |

**Diretório de saída dos dados:**
`C:\Users\Administrator\Desktop\UTF\TCC e IC\Dados\IndicesPaises`

**Diretório do código:**
`C:\Users\Administrator\Desktop\UTF\TCC e IC\Papilines\Forecasting`

Cada variável é salva em dois formatos, no diretório de saída acima:
- `{NOME_VARIAVEL}.csv` (separador tab, sem índice, UTF-8 — mesmo esquema já utilizado no projeto)
- `{NOME_VARIAVEL}.xlsx` (Excel, sem índice)

**Dependências:**
```bash
pip install requests pandas openpyxl
```

---

## Entrada de parâmetros

### `obter_parametros_execucao() -> tuple[datetime, datetime]`

Permite que o usuário informe a data inicial e a data final da coleta de duas formas:

1. **Via linha de comando**, no momento da execução:
   ```bash
   python 1_Macro_Economic.py --data_inicio 01/01/2021 --data_fim 10/11/2025
   ```
2. **Via entrada interativa**, caso os argumentos não sejam informados: o script solicita as datas no terminal, sugerindo um período padrão que pode ser aceito pressionando Enter.

O formato aceito é `DD/MM/AAAA`. A função valida se a data inicial é anterior à data final e encerra a execução (`sys.exit(1)`) com mensagem de erro caso o formato seja inválido ou a ordem das datas esteja incorreta — evitando que uma coleta com parâmetros inconsistentes prossiga silenciosamente.

---

## Funções de apoio (tratamento, verificação e persistência)

### `interpolar_diario(df, coluna, metodo="time") -> pd.DataFrame`

Interpola uma série de baixa frequência (tipicamente trimestral, como o PIB) para frequência diária. Aplicada exclusivamente a variáveis de fluxo contínuo, nas quais a suposição de uma trajetória suave entre observações é economicamente razoável. **Não é utilizada** para taxas de juros de política monetária, cujo comportamento é discreto (decisões pontuais de comitês de política monetária).

O método `'time'` pondera a interpolação pelo espaçamento real entre as datas, o que é mais adequado do que `'linear'` quando os trimestres não possuem exatamente o mesmo número de dias corridos.

### `verificar_dados(df, nome_variavel, coluna_valor, data_inicio, data_fim, tolerancia_dias=90) -> bool`

Centraliza as etapas de verificação da integridade dos dados retornados por qualquer uma das coletas, aplicadas de forma padronizada a todas as variáveis. As checagens realizadas são:

1. **Existência**: o DataFrame não pode ser `None`.
2. **Não vazio**: o DataFrame precisa conter ao menos uma observação.
3. **Colunas esperadas**: as colunas `time` e a coluna de valor da variável devem estar presentes.
4. **Valores ausentes**: emite alerta (não bloqueia a execução) caso existam `NaN` na coluna de valor após a coleta.
5. **Duplicidade temporal**: rejeita a série caso existam timestamps duplicados, o que indicaria erro na fonte ou no processamento.
6. **Ordenação cronológica**: rejeita a série caso não esteja ordenada de forma crescente no tempo — pré-requisito para qualquer uso posterior em modelos de série temporal.
7. **Cobertura do período solicitado**: compara a primeira e a última data disponível na série com o período solicitado (`data_inicio`/`data_fim`), emitindo alertas (não bloqueando) quando a diferença ultrapassa `tolerancia_dias`. Isso é esperado e normal em séries com defasagem de divulgação (ex.: PIB) ou que não existem antes de determinada data na fonte primária.

A função retorna `True` somente quando a série passa nas checagens bloqueantes (1–3, 5, 6), permitindo que a função de coleta decida se deve ou não prosseguir para a etapa de salvamento.

### `salvar_dados(df, nome_variavel, caminho_base=CAMINHO_DADOS) -> bool`

Persiste a série coletada em dois formatos no diretório configurado (`CAMINHO_DADOS`), replicando o nome da variável como prefixo dos arquivos:

```
{CAMINHO_DADOS}/{NOME_VARIAVEL}.csv
{CAMINHO_DADOS}/{NOME_VARIAVEL}.xlsx
```

O CSV segue o mesmo esquema já adotado no projeto para os pares de moeda (separador de tabulação, sem índice, codificação UTF-8). O Excel é gerado via `pandas.DataFrame.to_excel` com o engine `openpyxl`. Cria o diretório de destino automaticamente caso não exista (`os.makedirs(..., exist_ok=True)`).

### `buscar_serie_fred(series_id, nome_variavel, api_key, data_inicio, data_fim) -> pd.DataFrame | None`

Função genérica de requisição à API do FRED (Federal Reserve Economic Data, mantida pelo Federal Reserve Bank of St. Louis), reutilizada pelas coletas de Fed Funds, BoJ, PIB EUA e PIB Japão — todas fontes que diferem apenas no `series_id` consultado.

**Fonte:** https://fred.stlouisfed.org
**Documentação da API:** https://fred.stlouisfed.org/docs/api/fred/
**Chave de acesso (gratuita):** https://fredaccount.stlouisfed.org/apikeys

Observações não disponíveis no FRED são representadas pelo caractere `.` no campo `value`; a função converte essas ocorrências para `NaN` via `pd.to_numeric(..., errors="coerce")` e as descarta.

### `buscar_serie_bacen_sgs(codigo_serie, nome_variavel, data_inicio, data_fim) -> pd.DataFrame | None`

Função genérica de requisição ao Sistema Gerenciador de Séries Temporais (SGS) do Banco Central do Brasil, reutilizada pelas coletas de Selic e PIB Brasil.

**Fonte:** https://www3.bcb.gov.br/sgs
**API pública:** não exige chave de acesso ou autenticação.

---

## Funções de coleta (uma por variável macroeconômica)

### `coletar_selic_bacen(data_inicio, data_fim) -> pd.DataFrame | None`

Coleta a série da **Meta da Taxa Selic**, definida pelo Comitê de Política Monetária (Copom), junto ao SGS/Bacen (série `432`, % a.a.).

A Selic constitui uma decisão discreta de política monetária, divulgada em reuniões periódicas do Copom (aproximadamente a cada 45 dias). Diferentemente do PIB, **não é interpolada** — o valor vigente é considerado constante até a próxima decisão, o que já é a forma como a série é naturalmente publicada pela fonte (uma observação por data de vigência).

### `coletar_fed_funds_fred(data_inicio, data_fim, api_key) -> pd.DataFrame | None`

Coleta a **Fed Funds Rate** (taxa básica de juros dos Estados Unidos, definida pelo Federal Open Market Committee — FOMC) junto ao FRED, série `FEDFUNDS` (Effective Federal Funds Rate, frequência mensal).

**Alternativa possível:** a série `DFF` (Daily Federal Funds Rate) está disponível no FRED com frequência diária, caso se deseje maior granularidade na fonte primária.

### `coletar_boj_fred(data_inicio, data_fim, api_key) -> pd.DataFrame | None`

Coleta a taxa de juros de política monetária do **Bank of Japan (BoJ)** junto ao FRED.

> ⚠️ **Validação pendente**: o identificador de série utilizado (`IRSTCI01JPM156N`) foi definido como referência inicial e **deve ser confirmado manualmente** no buscador do FRED (https://fred.stlouisfed.org/search?st=japan+policy+rate) antes de uso em produção. Séries de bancos centrais estrangeiros no FRED apresentam variações de nomenclatura (taxa nominal de curto prazo vs. taxa-alvo de política vs. taxa overnight), e o código correto pode divergir conforme atualizações da base.
>
> **Fonte primária alternativa (dados oficiais):** https://www.boj.or.jp/en/statistics/index.htm/

### `coletar_boc_valet(data_inicio, data_fim) -> pd.DataFrame | None`

Coleta a taxa-alvo de política monetária do **Bank of Canada (BoC)** diretamente da **Valet API**, API oficial e gratuita do próprio banco central — preferida em relação ao espelhamento no FRED por não depender de terceiros e dispensar chave de acesso.

**Documentação:** https://www.bankofcanada.ca/valet/docs
**Série utilizada:** `V39079` — Target for the overnight rate

> ⚠️ **Validação pendente**: recomenda-se confirmar a vigência do código `V39079` na documentação oficial antes da execução em produção, dado que identificadores de séries podem ser reorganizados.

### `coletar_pib_brasil(data_inicio, data_fim) -> pd.DataFrame | None`

Coleta o **PIB trimestral do Brasil** junto ao SGS/Bacen (série `4380`) e o interpola para frequência diária via `interpolar_diario`.

> ⚠️ **Validação pendente**: o código `4380` deve ser confirmado no portal do SGS de acordo com a definição exata de PIB desejada (nível vs. variação, valores correntes vs. reais, dessazonalizado ou não), pois o SGS disponibiliza múltiplas variantes da série sob códigos distintos.
>
> **Fonte alternativa/complementar:** IBGE — Sistema SIDRA (https://sidra.ibge.gov.br), recomendado caso a variável de interesse seja o nível do PIB em valores correntes/encadeados.

### `coletar_pib_eua(data_inicio, data_fim, api_key) -> pd.DataFrame | None`

Coleta o **PIB real trimestral dos Estados Unidos** junto ao FRED, série `GDPC1` (Real Gross Domestic Product, encadeado em dólares de 2017, dessazonalizado), e o interpola para frequência diária.

**Alternativa:** a série `GDP` (PIB nominal, sem ajuste de inflação) pode ser utilizada caso o experimento exija valores correntes em vez de reais.

### `coletar_pib_japao(data_inicio, data_fim, api_key) -> pd.DataFrame | None`

Coleta o **PIB real trimestral do Japão** junto ao FRED e o interpola para frequência diária.

> ⚠️ **Validação pendente**: o identificador de série utilizado (`JPNRGDPEXP`) deve ser confirmado no buscador do FRED (https://fred.stlouisfed.org/search?st=japan+real+gdp) antes de uso em produção. Séries de PIB de países fora dos EUA frequentemente possuem múltiplas variantes (ajustada sazonalmente vs. não ajustada, moeda local vs. dólares, índice vs. nível).
>
> **Fonte primária alternativa (dados oficiais):** Cabinet Office, Government of Japan — National Accounts (https://www.esri.cao.go.jp/en/sna/sokuhou/sokuhou_top.html)

---

## Fundamentação metodológica geral

**Por que forward-fill para taxas de juros e interpolação para PIB?**

Taxas de política monetária (Selic, Fed Funds, BoJ, BoC) são decisões discretas de comitês de política monetária, que permanecem constantes entre uma reunião e a próxima. Não existe informação real "entre" duas decisões — logo, qualquer suavização (como interpolação) introduziria uma tendência artificial inexistente na realidade econômica. Por esse motivo, o tratamento correto é o preenchimento posterior (*forward-fill*), quando aplicável em granularidades mais finas que a própria fonte fornece.

O PIB, por outro lado, é uma medida de fluxo relativa a um trimestre, e é tratado como uma variável de evolução contínua ao longo do tempo — o que justifica a interpolação temporal (`interpolar_diario`) para aproximar sua trajetória diária a partir das observações trimestrais.

**Ausência de vazamento de dados (look-ahead bias):** em nenhuma etapa do pipeline uma observação futura é utilizada para preencher ou suavizar um ponto passado — tanto o forward-fill quanto a interpolação `'time'` operam exclusivamente com informação já disponível até o instante em questão (ou, no caso da interpolação, entre dois pontos trimestrais já observados, nunca extrapolando para o futuro).

---

## Execução principal

### `main() -> None`

Orquestra o pipeline completo:

1. Solicita o período de coleta via `obter_parametros_execucao`.
2. Verifica se a chave do FRED (`FRED_API_KEY`) foi configurada; caso não tenha sido, emite um alerta e **ignora automaticamente** as coletas dependentes do FRED (Fed Funds, BoJ, PIB EUA, PIB Japão), prosseguindo normalmente com as coletas que não exigem chave (Selic, BoC, PIB Brasil) — o pipeline não é interrompido por falta de credencial.
3. Executa cada função de coleta em sequência, registrando o resultado (sucesso/falha) de cada uma.
4. Ao final, imprime um resumo consolidado no log, indicando `OK` ou `FALHA` para cada variável.

**Como executar:**
```bash
# Interativo (solicita as datas no terminal)
python 1_Macro_Economic.py

# Via linha de comando
python 1_Macro_Economic.py --data_inicio 01/01/2021 --data_fim 10/11/2025
```

**Antes da primeira execução em produção:**
- Substituir `FRED_API_KEY` pela chave pessoal obtida em https://fredaccount.stlouisfed.org/apikeys.
- Confirmar os identificadores de série marcados com ⚠️ **Validação pendente** (BoJ, BoC, PIB Brasil, PIB Japão) diretamente nas fontes oficiais.
- Confirmar se `CAMINHO_DADOS` corresponde à estrutura de diretórios desejada no ambiente de execução.
