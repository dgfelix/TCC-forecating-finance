# ROADMAP DE EXECUÇÃO E ESCRITA DO TCC
## "Análise Comparativa entre os Modelos Preditivos BiLSTM e Transformer TFT em Séries Temporais Não-Lineares Financeiras"

---

## FASE 1: IMPLEMENTAÇÃO E EXECUÇÃO (SEMANAS 1-4)

### Semana 1: Setup e Coleta de Dados

#### O QUE EXECUTAR:
```
□ Criar ambiente Python com versões fixas
  - Python 3.10.12
  - TensorFlow 2.12.0
  - PyTorch 2.0.1
  - Pandas 1.5.3
  - NumPy 1.23.5
  - Scikit-learn 1.2.2
  
□ Definir seeds para reprodutibilidade
  - random.seed(42)
  - np.random.seed(42)
  - tf.random.set_seed(42)
  - torch.manual_seed(42)

□ Coletar dados históricos
  - USD/BRL: 01/01/2018 a 31/12/2024 (diário)
  - USD/JPY: 01/01/2018 a 31/12/2024 (diário)
  - USD/CAD: 01/01/2018 a 31/12/2024 (diário)
  
□ Coletar variáveis macroeconômicas
  - Taxa Selic (Brasil) - Bacen
  - Taxa Fed Funds (EUA) - FRED
  - Taxa BoJ (Japão) - FRED
  - Taxa BoC (Canadá) - FRED
  - PIB dos 3 países (trimestral, interpolar para diário)
  
□ Coletar commodities
  - Petróleo WTI
  - Ouro
  - Cobre
  
□ Salvar tudo em PostgreSQL com schema definido
```

#### O QUE ESCREVER:
```markdown
## 4.1 Descrição dos Dados

Os dados utilizados neste estudo compreendem séries temporais diárias 
no período de 01 de janeiro de 2018 a 31 de dezembro de 2024, 
totalizando 2.555 observações para cada série cambial.

### 4.1.1 Dados Cambiais
As taxas de câmbio foram obtidas via MetaTrader 5 utilizando a 
linguagem MQL5. Foram coletados os seguintes pares:

- **USD/BRL**: Dólar Americano vs Real Brasileiro
- **USD/JPY**: Dólar Americano vs Iene Japonês  
- **USD/CAD**: Dólar Americano vs Dólar Canadense

Para cada par, foram coletados: preço de abertura, máxima, mínima, 
fechamento e volume.

### 4.1.2 Variáveis Macroeconômicas
As seguintes variáveis foram obtidas do FRED (Federal Reserve 
Economic Data) e Banco Central do Brasil:

| Variável | Fonte | Frequência |
|----------|-------|------------|
| Taxa Selic | Bacen | Diária |
| Fed Funds Rate | FRED | Diária |
| Taxa BoJ | FRED | Diária |
| Taxa BoC | FRED | Diária |
| PIB Brasil | IBGE | Trimestral* |
| PIB EUA | FRED | Trimestral* |
| PIB Japão | FRED | Trimestral* |

*Variáveis trimestrais foram interpoladas linearmente para frequência 
diária.

### 4.1.3 Commodities
Os preços de commodities foram obtidos via Yahoo Finance:

- **WTI**: Petróleo bruto West Texas Intermediate (USD/barril)
- **GOLD**: Ouro (USD/onça troy)
- **COPPER**: Cobre (USD/libra)

### 4.1.4 Estatísticas Descritivas
[INSERIR TABELA COM: média, desvio padrão, mínimo, máximo, 
curtose, skewness de cada série]
```

---

### Semana 2: Pré-processamento

#### O QUE EXECUTAR:
```python
# Pipeline de pré-processamento completo

□ 1. Tratamento de valores ausentes
  - Forward fill para gaps pequenos (< 3 dias)
  - Interpolação linear para gaps maiores
  - Remover linhas se gap > 5 dias

□ 2. Detecção e tratamento de outliers
  - Método IQR (Interquartile Range)
  - Winsorização nos percentis 1% e 99%
  
□ 3. Cálculo de retornos
  - Retornos logarítmicos: r_t = ln(P_t / P_{t-1})
  
□ 4. Normalização
  - StandardScaler para cada série (média 0, desvio 1)
  - Salvar parâmetros para desnormalização posterior

□ 5. Feature Engineering
  - Médias móveis (7, 14, 30 dias)
  - Volatilidade móvel (desvio padrão 7 dias)
  - RSI (14 dias)
  - MACD (12, 26, 9)
  - Bollinger Bands (20 dias)
  
□ 6. Codificação temporal
  - Dia da semana: sin(2π * dia/7), cos(2π * dia/7)
  - Mês: sin(2π * mês/12), cos(2π * mês/12)
  - Trimestre: sin(2π * trimestre/4), cos(2π * trimestre/4)

□ 7. Criação de janelas
  - Input window: 60 dias
  - Output horizon: 7 dias
  - Passo: 1 dia
  
□ 8. Divisão treino/validação/teste
  - Treino: 2018-2021 (70%)
  - Validação: 2022 (15%)
  - Teste: 2023-2024 (15%)
```

#### O QUE ESCREVER:
```markdown
## 4.2 Pré-processamento dos Dados

### 4.2.1 Tratamento de Valores Ausentes
Valores ausentes foram tratados mediante forward fill para gaps 
menores que 3 dias e interpolação linear para gaps de 3 a 5 dias. 
Observações com gaps superiores a 5 dias foram removidas do 
conjunto de dados.

### 4.2.2 Tratamento de Outliers
Outliers foram identificados pelo método do Intervalo Interquartil 
(IQR) e tratados por winsorização nos percentis 1% e 99%. Esta 
abordagem preserva a informação ao limitar valores extremos sem 
removê-los completamente.

### 4.2.3 Transformações
As séries de preços foram convertidas para retornos logarítmicos 
para garantir estacionariedade aproximada:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

onde $P_t$ representa o preço de fechamento no dia $t$.

### 4.2.4 Normalização
Todas as variáveis foram padronizadas utilizando StandardScaler:

$$z = \frac{x - \mu}{\sigma}$$

Os parâmetros ($\mu$, $\sigma$) foram calculados apenas no 
conjunto de treino e aplicados em validação e teste para evitar 
vazamento de informação.

### 4.2.5 Feature Engineering
Foram criadas as seguintes features técnicas:

| Feature | Descrição | Período |
|---------|-----------|---------|
| SMA_7 | Média móvel simples | 7 dias |
| SMA_14 | Média móvel simples | 14 dias |
| SMA_30 | Média móvel simples | 30 dias |
| VOL_7 | Volatilidade (desvio padrão) | 7 dias |
| RSI | Relative Strength Index | 14 dias |
| MACD | Moving Average Convergence Divergence | 12, 26, 9 |
| BB_UPPER | Bollinger Band superior | 20 dias |
| BB_LOWER | Bollinger Band inferior | 20 dias |

### 4.2.6 Codificação Temporal
Variáveis cíclicas temporais foram codificadas usando funções 
trigonométricas para preservar a natureza cíclica:

$$\text{sin}_d = \sin\left(\frac{2\pi \cdot \text{dia}}{7}\right)$$
$$\text{cos}_d = \cos\left(\frac{2\pi \cdot \text{dia}}{7}\right)$$

Similarmente para mês e trimestre.

### 4.2.7 Estruturação das Janelas
Os dados foram estruturados em janelas deslizantes:

- **Janela de entrada (lookback):** 60 dias
- **Horizonte de previsão:** 7 dias
- **Passo:** 1 dia
- **Total de amostras:** [INSERIR NÚMERO]

### 4.2.8 Divisão dos Conjuntos
A divisão respeitou a ordem cronológica:

- **Treino:** 01/01/2018 a 31/12/2021 (1.826 dias)
- **Validação:** 01/01/2022 a 31/12/2022 (365 dias)
- **Teste:** 01/01/2023 a 31/12/2024 (730 dias)

Esta divisão garante que o modelo não tenha acesso a informações 
futuras durante o treinamento.
```

---

### Semana 3: Implementação dos Modelos

#### O QUE EXECUTAR:
```python
# Modelo 1: BiLSTM

□ Arquitetura BiLSTM:
  - Camada 1: Bidirectional LSTM (128 unidades, return_sequences=True)
  - Dropout: 0.2
  - Camada 2: Bidirectional LSTM (64 unidades, return_sequences=False)
  - Dropout: 0.2
  - Camada 3: Dense (32 unidades, activation='relu')
  - Camada 4: Dense (7 unidades, activation='linear')  # 7 dias

□ Hiperparâmetros:
  - Loss: Mean Squared Error (MSE)
  - Otimizador: Adam (learning_rate=0.001)
  - Batch size: 32
  - Epochs: 100 (com early stopping)
  - Patience: 10
  - Validation split: 0.1 (do treino)

# Modelo 2: TFT (usar pytorch-forecasting)

□ Arquitetura TFT:
  - Hidden size: 160
  - Attention head size: 4
  - Dropout: 0.1
  - Hidden continuous size: 80
  - Learning rate: 0.001
  - Max encoder length: 60
  - Max prediction length: 7

□ Hiperparâmetros:
  - Loss: QuantileLoss([0.1, 0.5, 0.9])
  - Otimizador: Adam
  - Batch size: 32
  - Epochs: 100 (com early stopping)
  - Patience: 10

# Modelos Baseline

□ Random Walk:
  - Previsão: y_hat(t+1) = y(t)
  
□ ARIMA(1,1,1):
  - Ajustar para cada série
  - Usar auto_arima para seleção de ordem
  
□ LSTM simples (unidirecional):
  - Mesma arquitetura do BiLSTM mas unidirecional
  
□ MLP:
  - 3 camadas densas (128, 64, 32)
  - Input: janela de 60 dias achatada
```

#### O QUE ESCREVER:
```markdown
## 4.3 Arquiteturas dos Modelos

### 4.3.1 BiLSTM (Bidirectional LSTM)

O modelo BiLSTM implementado possui a seguinte arquitetura:

```
Input (60, n_features)
    ↓
Bidirectional LSTM (128 unidades)
    ↓
Dropout (0.2)
    ↓
Bidirectional LSTM (64 unidades)
    ↓
Dropout (0.2)
    ↓
Dense (32, ReLU)
    ↓
Dense (7, Linear)  # Previsão 7 dias
```

**Hiperparâmetros:**
- Função de perda: Mean Squared Error (MSE)
- Otimizador: Adam (lr=0.001)
- Batch size: 32
- Early stopping: patience=10, monitor='val_loss'
- Total de parâmetros: [INSERIR]

### 4.3.2 Temporal Fusion Transformer (TFT)

O TFT foi implementado utilizando a biblioteca PyTorch Forecasting. 
A arquitetura inclui:

**Componentes:**
- Variable Selection Networks para seleção de features
- Gated Residual Networks (GRN) para processamento
- LSTM encoder-decoder para dependências locais
- Multi-head attention para dependências de longo prazo
- Quantile outputs para previsões probabilísticas

**Hiperparâmetros:**
- Hidden size: 160
- Attention head size: 4
- Dropout: 0.1
- Loss: QuantileLoss([0.1, 0.5, 0.9])
- Learning rate: 0.001
- Batch size: 32

### 4.3.3 Modelos Baseline

Para contextualização dos resultados, foram implementados:

**Random Walk:**
$$\hat{y}_{t+h} = y_t$$

**ARIMA:**
Modelo ARIMA(1,1,1) ajustado individualmente para cada série, 
com seleção de ordem via critério AIC.

**LSTM Unidirecional:**
Mesma arquitetura do BiLSTM, mas processando apenas na direção 
temporal direta (passado → futuro).

**MLP:**
Perceptron multicamadas com:
- Input: 60 × n_features (achatado)
- Hidden: [128, 64, 32]
- Output: 7
- Activation: ReLU
```

---

### Semana 4: Treinamento e Avaliação

#### O QUE EXECUTAR:
```python
# Treinamento

□ Treinar cada modelo 5 vezes com seeds diferentes
  - Salvar histórico de loss
  - Salvar melhores pesos (checkpoint)
  - Registrar tempo de treinamento

□ Validação Walk-Forward
  - Janela inicial: 3 anos
  - Passo: 1 mês
  - Total: 24 iterações
  - Estratégia: Expanding window

# Métricas de Avaliação

□ Métricas de Erro:
  - RMSE = sqrt(mean((y - y_hat)^2))
  - MAE = mean(|y - y_hat|)
  - MAPE = mean(|(y - y_hat)/y|) * 100
  - MDAPE = median(|(y - y_hat)/y|) * 100

□ Métricas Direcionais:
  - DA = mean(sign(y[t] - y[t-1]) == sign(y_hat[t] - y[t-1]))
  - Teste Pesaran-Timmermann

□ Métricas Financeiras:
  - Retorno acumulado
  - Sharpe Ratio
  - Maximum Drawdown
  - Win Rate

□ Testes Estatísticos:
  - Diebold-Mariano (comparar modelos)
  - Teste t pareado
  - Teste de Wilcoxon
```

#### O QUE ESCREVER:
```markdown
## 4.4 Treinamento e Validação

### 4.4.1 Procedimento de Treinamento
Cada modelo foi treinado 5 vezes com diferentes seeds aleatórios 
(42, 123, 456, 789, 101112) para avaliar a estabilidade dos 
resultados. Para cada execução:

- Utilizou-se early stopping com patience=10
- Salvou-se o melhor modelo baseado na loss de validação
- Registrou-se o tempo de treinamento

### 4.4.2 Validação Walk-Forward
Para avaliar a robustez em diferentes períodos, foi implementada 
validação walk-forward com as seguintes características:

- **Janela inicial:** 3 anos (2018-2020)
- **Horizonte de teste:** 1 mês
- **Passo:** 1 mês
- **Total de iterações:** 24
- **Estratégia:** Expanding window

Esta abordagem simula o uso do modelo em produção, onde o modelo 
é periodicamente re-treinado com novos dados.

### 4.4.3 Métricas de Avaliação

#### Métricas de Erro Pontual
**RMSE (Root Mean Squared Error):**
$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}$$

**MAE (Mean Absolute Error):**
$$MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$$

**MAPE (Mean Absolute Percentage Error):**
$$MAPE = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

**MDAPE (Median Absolute Percentage Error):**
$$MDAPE = \text{median}\left(\left|\frac{y_i - \hat{y}_i}{y_i}\right|\right) \times 100\%$$

#### Métricas Direcionais
**Directional Accuracy (DA):**
$$DA = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\left[\text{sign}(y_i - y_{i-1}) = \text{sign}(\hat{y}_i - y_{i-1})\right]$$

O teste de Pesaran-Timmermann (1992) foi aplicado para verificar 
se a DA é estatisticamente superior a 50% (acaso).

#### Métricas Financeiras
**Retorno Acumulado:**
$$R_{acum} = \prod_{t=1}^{T}(1 + r_t) - 1$$

**Sharpe Ratio:**
$$SR = \frac{\bar{r} - r_f}{\sigma_r}$$

**Maximum Drawdown:**
$$MDD = \max_{t}\left(\frac{P_{\max,t} - P_t}{P_{\max,t}}\right)$$

#### Testes Estatísticos
**Diebold-Mariano Test:**
Comparação estatística entre modelos baseada na diferença de 
perdas quadráticas:

$$DM = \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d})}}$$

onde $d_t = (y_t - \hat{y}_{1t})^2 - (y_t - \hat{y}_{2t})^2$.
```

---

## FASE 2: ANÁLISE E ESCRITA (SEMANAS 5-8)

### Semana 5: Resultados Quantitativos

#### O QUE EXECUTAR:
```python
□ Gerar tabelas de resultados
  - Tabela comparativa por modelo
  - Tabela por par de moedas
  - Tabela por horizonte (1, 3, 7 dias)
  
□ Gerar gráficos
  - Previsões vs Real (série temporal)
  - Scatter plot (previsto vs real)
  - Resíduos ao longo do tempo
  - Distribuição dos erros
  - Boxplot de métricas por modelo
  
□ Análise estatística
  - Intervalos de confiança (95%)
  - Testes de significância
```

#### O QUE ESCREVER:
```markdown
## 5. RESULTADOS

### 5.1 Resultados Gerais

A Tabela 1 apresenta as métricas médias (± desvio padrão) 
obtidas pelos modelos no conjunto de teste:

**Tabela 1 - Comparação de Modelos (Média dos 3 pares cambiais)**

| Modelo | RMSE | MAE | MAPE (%) | DA (%) | Sharpe |
|--------|------|-----|----------|--------|--------|
| Random Walk | 0.XXX | 0.XXX | X.XX | 50.0 | - |
| ARIMA | 0.XXX | 0.XXX | X.XX | XX.X | X.XX |
| MLP | 0.XXX | 0.XXX | X.XX | XX.X | X.XX |
| LSTM | 0.XXX | 0.XXX | X.XX | XX.X | X.XX |
| BiLSTM | 0.XXX | 0.XXX | X.XX | XX.X | X.XX |
| TFT | 0.XXX | 0.XXX | X.XX | XX.X | X.XX |

*Valores em negrito indicam melhor resultado. ± indica desvio 
padrão entre as 5 execuções.*

**Análise:**
O modelo TFT apresentou o menor RMSE (X.XXXX), superando o 
BiLSTM em X.XX%. Em termos de acurácia direcional, o BiLSTM 
obteve X.XX%, estatisticamente superior ao acaso (p < 0.05 
no teste de Pesaran-Timmermann).

### 5.2 Resultados por Par Cambial

**Tabela 2 - Resultados por Par Cambial**

[INSERIR TABELA]

**Análise:**
Observa-se que o par USD/BRL apresentou maior dificuldade de 
previsão (MAPE mais alto), provavelmente devido à maior 
volatilidade e exposição a choques externos.

### 5.3 Resultados por Horizonte

**Tabela 3 - Performance por Horizonte de Previsão**

| Horizonte | BiLSTM RMSE | TFT RMSE | BiLSTM DA | TFT DA |
|-----------|-------------|----------|-----------|--------|
| 1 dia | X.XXX | X.XXX | XX.X% | XX.X% |
| 3 dias | X.XXX | X.XXX | XX.X% | XX.X% |
| 7 dias | X.XXX | X.XXX | XX.X% | XX.X% |

**Análise:**
Conforme esperado, a performance degrada-se com o aumento do 
horizonte de previsão. Para 7 dias, o TFT mantém vantagem 
relativa sobre o BiLSTM.

### 5.4 Testes Estatísticos

**Tabela 4 - Teste Diebold-Mariano**

| Comparação | Estatística DM | p-valor | Conclusão |
|------------|----------------|---------|-----------|
| BiLSTM vs LSTM | X.XXX | 0.XXX | Significativo* |
| TFT vs BiLSTM | X.XXX | 0.XXX | Significativo* |
| TFT vs ARIMA | X.XXX | 0.XXX | Significativo* |

*Significativo a 5% (modelo da linha é superior)

### 5.5 Análise de Robustez (Walk-Forward)

**Figura X - Performance ao Longo do Tempo**

[INSERIR GRÁFICO]

A figura mostra a evolução do RMSE em cada iteração do 
walk-forward. Observa-se que [ANÁLISE].
```

---

### Semana 6: Análise de Interpretabilidade

#### O QUE EXECUTAR:
```python
□ Análise TFT
  - Variable importance (quais features mais importantes?)
  - Attention weights (quando o modelo está olhando?)
  - Sazonalidade identificada
  
□ Análise BiLSTM
  - Visualização de ativações
  - Análise de gradientes (saliency maps)
  
□ Comparativo
  - O que cada modelo aprendeu?
  - Diferenças de comportamento
```

#### O QUE ESCREVER:
```markdown
## 5.6 Interpretabilidade dos Modelos

### 5.6.1 Importância de Variáveis (TFT)

A Figura X apresenta a importância média das variáveis segundo 
o Variable Selection Network do TFT:

[INSERIR GRÁFICO DE BARRAS]

**Análise:**
As variáveis mais importantes foram:
1. Preço de fechamento anterior (XX%)
2. Volatilidade de 7 dias (XX%)
3. Taxa de juros diferencial (XX%)
4. Preço do petróleo (XX%)

### 5.6.2 Padrões de Atenção (TFT)

A Figura X mostra os pesos de atenção médios ao longo do tempo:

[INSERIR HEATMAP]

**Análise:**
O modelo concentra maior atenção nos últimos 10-15 dias, com 
picos de atenção em eventos de alta volatilidade.

### 5.6.3 Análise de Sazonalidade

O TFT identificou automaticamente padrões sazonais:
- Efeito dia-da-semana: maior volatilidade às segundas
- Efeito mensal: padrões no início/fim do mês

### 5.6.4 Comportamento em Eventos Extremos

**Figura X - Previsões durante períodos de crise**

[INSERIR GRÁFICO]

Durante o evento [NOME], o modelo [COMPORTAMENTO].
```

---

### Semana 7: Discussão e Limitações

#### O QUE ESCREVER:
```markdown
## 6. DISCUSSÃO

### 6.1 Principais Achados

Este estudo demonstrou que:

1. **Superioridade de Deep Learning:** Modelos de deep learning 
(BiLSTM, TFT) superaram significativamente modelos estatísticos 
tradicionais (ARIMA) e baseline (Random Walk), confirmando 
hypótese H1.

2. **Vantagem do TFT:** O TFT apresentou melhor performance 
geral, especialmente em horizontes mais longos, validando 
hypótese H2.

3. **Acurácia Direcional:** Ambos os modelos alcançaram acurácia 
direcional estatisticamente superior ao acaso (> 52%), 
indicando potencial para aplicações de trading.

### 6.2 Comparação com a Literatura

Os resultados estão alinhados com Siami-Namini et al. (2019), 
que também encontraram vantagem do BiLSTM sobre LSTM. No 
entanto, nosso estudo estende esses achados ao contexto cambial 
e inclui o TFT, não avaliado em trabalhos anteriores.

Lim et al. (2021) reportaram ganhos de 7-9% do TFT sobre 
concorrentes em dados de energia. Nossos resultados mostram 
ganhos similares (X%) em séries cambiais, validando a 
generalização da arquitetura.

### 6.3 Implicações Práticas

Para profissionais de finanças:
- Modelos de deep learning podem melhorar previsões cambiais
- O TFT oferece interpretabilidade valiosa para entender drivers
- Acurácia direcional sugere valor para estratégias de hedge

### 6.4 Limitações

**Limitações do Estudo:**
1. **Dados:** Apenas 3 pares cambiais; não inclui criptomoedas
2. **Features:** Não inclui dados de sentimento (notícias, Twitter)
3. **Horizonte:** Limitado a 7 dias; não avaliou previsões mensais
4. **Custos:** Não considerou custos de transação em métricas financeiras
5. **Overfitting:** Risco de overfitting apesar das técnicas de regularização

**Limitações dos Modelos:**
1. **BiLSTM:** Viés de look-ahead em treinamento; não causa 
problema em inferência se implementado corretamente
2. **TFT:** Maior complexidade computacional; tempo de treinamento 
X vezes maior que BiLSTM
3. **Ambos:** Sensibilidade a mudanças de regime; performance 
pode degradar em crises não vistas no treino

### 6.5 Trabalhos Futuros

Sugestões para pesquisas futuras:
1. Expandir para mais pares cambiais e criptomoedas
2. Incorporar dados de sentimento (NLP em notícias)
3. Testar arquiteturas híbridas (ensemble TFT + BiLSTM)
4. Implementar online learning para adaptação contínua
5. Avaliar em cenário de trading real (backtest completo)
```

---

### Semana 8: Conclusão e Revisão Final

#### O QUE ESCREVER:
```markdown
## 7. CONCLUSÃO

### 7.1 Resumo do Trabalho

Este trabalho apresentou uma análise comparativa entre dois 
modelos de deep learning (BiLSTM e TFT) para previsão de séries 
temporais cambiais em contexto de tensões comerciais globais. 
Foram avaliados 3 pares cambiais (USD/BRL, USD/JPY, USD/CAD) 
no período 2018-2024, com comparação contra modelos baseline.

### 7.2 Contribuições

**Contribuições Teóricas:**
- Extensão da literatura sobre BiLSTM para mercados cambiais
- Primeira aplicação do TFT em previsão cambial multivariada
- Análise comparativa sistemática com testes estatísticos

**Contribuições Práticas:**
- Pipeline reprodutível de previsão cambial
- Evidência empírica de superioridade de deep learning
- Insights sobre interpretabilidade de modelos

### 7.3 Considerações Finais

Os resultados demonstram que modelos de deep learning, 
especialmente o TFT, oferecem vantagens significativas para 
previsão cambial em ambientes voláteis. A capacidade de capturar 
dependências não lineares e de longo prazo, combinada com 
interpretabilidade, torna essas arquiteturas ferramentas valiosas 
para análise financeira.

No entanto, é importante reconhecer que nenhum modelo é perfeito. 
A natureza inerentemente imprevisível dos mercados financeiros 
implica que previsões devem ser usadas como input para decisão, 
não como verdades absolutas. A combinação de modelos 
quantitativos com julgamento humano experiente permanece a 
melhor abordagem para navegar a complexidade dos mercados cambiais.
```

---

## FASE 3: APÊNDICES E DOCUMENTAÇÃO (SEMANAS 9-10)

### O QUE EXECUTAR:
```
□ Criar repositório GitHub
  - Código organizado em módulos
  - README.md completo
  - requirements.txt
  - Dockerfile
  
□ Criar notebook Jupyter
  - Demonstração completa do pipeline
  - Visualizações interativas
  
□ Documentar hiperparâmetros finais
  - Grid search realizado
  - Melhores configurações encontradas
  
□ Preparar apresentação
  - Slides para defesa
  - Gráficos de alta qualidade
```

### O QUE ESCREVER:
```markdown
## APÊNDICE A - Código Fonte

O código completo está disponível em: 
https://github.com/[usuário]/tcc-cambial-deep-learning

Estrutura do repositório:
```
/
├── data/               # Dados brutos e processados
├── models/             # Modelos treinados
├── notebooks/          # Notebooks de análise
├── src/                # Código fonte
│   ├── data/           # Coleta e pré-processamento
│   ├── models/         # Arquiteturas
│   ├── training/       # Treinamento
│   └── evaluation/     # Avaliação
├── config/             # Arquivos de configuração
├── docker/             # Dockerfile
├── requirements.txt    # Dependências
└── README.md           # Documentação
```

## APÊNDICE B - Hiperparâmetros Finais

[INSERIR TABELA COM TODOS OS HIPERPARÂMETROS]

## APÊNDICE C - Resultados Completos

[INSERIR TABELAS DETALHADAS COM TODOS OS RESULTADOS]

## APÊNDICE D - Licenças e Dependências

[Listar todas as bibliotecas e suas licenças]
```

---

## CRONOGRAMA RESUMIDO

| Semana | Foco | Entregável |
|--------|------|------------|
| 1 | Setup + Dados | Banco de dados populado |
| 2 | Pré-processamento | Dados prontos para modelagem |
| 3 | Modelos | Código dos modelos implementado |
| 4 | Treinamento | Modelos treinados e avaliados |
| 5 | Resultados | Tabelas e gráficos gerados |
| 6 | Interpretabilidade | Análise de features e atenção |
| 7 | Discussão | Seção de discussão escrita |
| 8 | Conclusão | Texto finalizado |
| 9 | Documentação | GitHub + README |
| 10 | Revisão | Trabalho pronto para defesa |

---

## CHECKLIST FINAL

### Antes da Defesa:
- [ ] Todos os modelos implementados e treinados
- [ ] Resultados quantitativos completos
- [ ] Testes estatísticos realizados
- [ ] Análise de interpretabilidade incluída
- [ ] Código no GitHub com documentação
- [ ] Revisão ortográfica e gramatical
- [ ] Formatação conforme normas da UTFPR
- [ ] Slides de apresentação prontos
- [ ] Ensaio da apresentação realizado
