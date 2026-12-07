# Pacote de treino portatil

Treina BiLSTM e TFT em qualquer maquina Windows, sem rede e sem conta em
servico nenhum. Copiar, instalar, rodar.

Os scripts aqui dentro sao **copias** de `BiLSTM/` e `TFT/`. Mexer neles nao
afeta o projeto original.

---

## 1. Montar o pacote (so na maquina que tem os dados)

```
MONTAR.bat "C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados" "E:\Pacote_Treino"
```

Copia os scripts, a documentacao e os dados tratados de D1 e H1 para o destino.
Sao cerca de **147 MB**. O destino pode ser um pendrive, e e o que se leva para
a outra maquina.

Nada e gravado no disco de origem alem do que ja esta nesta pasta. Isso e
proposital: a maquina de origem esta com o disco no limite.

## 2. Instalar na maquina nova

As maquinas ja tem Python. Quem cuida do resto e o `instalar_dependencias.py`.

Tres caminhos para o mesmo resultado, escolha um:

- **`COMANDOS.txt`** — os comandos avulsos, para copiar e colar no PowerShell
  um bloco por vez. E o caminho para quem quer ver cada passo.
- **`py -3.11 instalar_dependencias.py`** — o script faz tudo sozinho.
- **`INSTALAR.bat`** — atalho de duplo clique; acha o Python, chama o script e
  no fim pergunta a letra da maquina.

**Pela linha de comando**, com mais controle:

```
python instalar_dependencias.py                 tudo, escolhendo a roda sozinho
python instalar_dependencias.py --minimo        so numpy, pandas e torch
python instalar_dependencias.py --cpu           forca a roda de CPU
python instalar_dependencias.py --gpu           forca CUDA 11.8
python instalar_dependencias.py --sem-venv      instala no Python atual
python instalar_dependencias.py --simular       mostra os comandos, nao executa
python instalar_dependencias.py --conferir      so diz o que ja esta instalado
```

O `INSTALAR.bat` repassa esses argumentos: `INSTALAR.bat --minimo` funciona.

### O que ele faz, nessa ordem

1. **Confere a versao do Python.** Aceita de 3.9 a 3.12. No 3.13 ele para e
   explica: o torch 2.5.1 nao publica roda para essa versao, e a mensagem que o
   pip daria sozinho (`no matching distribution`) nao diz o motivo.
2. **Procura a placa** com `nvidia-smi`. Achou, usa a roda CUDA 11.8; nao achou,
   usa a de CPU. `--gpu` e `--cpu` mandam mais que a deteccao.
3. **Confere o espaco em disco** antes de baixar. A roda de CUDA precisa de
   cerca de 7 GB contando download mais descompactacao; a de CPU, 1,5 GB. Se
   nao couber, ele para antes de gastar a banda e sugere `--minimo` ou `--cpu`.
4. **Cria o `.venv`** e instala: numpy e pandas, depois o torch do indice certo,
   depois TFT e TensorFlow. Os dois ultimos nao sao obrigatorios: se falharem,
   o BiLSTM/PyTorch continua utilizavel e o script avisa em vez de abortar.
5. **Confere de verdade.** Importa cada pacote, imprime as versoes, diz se o
   CUDA esta disponivel, o nome e a capacidade da placa, e faz uma multiplicacao
   de matrizes na GPU. Instalar sem erro e uma coisa; funcionar e outra.
6. **Grava `ambiente.txt`** com o `pip freeze` e os dados da maquina. E o que
   vai para a secao de reprodutibilidade do trabalho.

### Por que CUDA 11.8 e nao uma mais nova

A GTX 1050 e Pascal, capacidade 6.1. As rodas cu12x foram cortando as
arquiteturas antigas: numa placa Pascal elas instalam 2,5 GB e depois falham com
`no kernel image is available for execution on the device`. A cu118 ainda
compila para 6.1.

### Maquina sem internet

Em duas etapas. Numa maquina com internet:

```
BAIXAR_DEPENDENCIAS.bat
```

ou

```
python instalar_dependencias.py --baixar --gpu
```

Isso enche a pasta `wheels\`. Copie o pacote inteiro, com ela dentro, e na
maquina de destino:

```
INSTALAR.bat --offline
```

Atencao: a roda baixada carrega a versao do Python e o sistema no nome do
arquivo. Rodas baixadas num Python 3.11 nao servem num 3.12. Baixe na mesma
versao que as maquinas de destino usam.

## 3. Rodar

```
RODAR.bat                      -> executa rodadas\fila.txt
RODAR.bat rodadas\d1.txt       -> executa outro arquivo
```

Cada linha do arquivo de fila e uma rodada. Linha com `#` na frente e ignorada,
entao da para deixar varias prontas e ir liberando.

O `RODAR.bat` ja passa sozinho `--raiz`, `--maquina`, `--saida`, `--forcar`,
`--salvar-previsoes` e `--no-salvar-modelo`. Se uma rodada falhar, ele avisa e
segue para a proxima em vez de parar a fila.

**Por que `--no-salvar-modelo` por padrao:** cinco treinos de SARIMAX em H1
geraram 6,8 GB de `modelo.pkl`. O `resumo.txt`, o `metricas.json`, o
`parametros.json` e o `previsoes.csv` de cada treino somam menos de 1 MB e e o
que interessa para analisar. Para guardar o modelo de uma rodada especifica,
ponha `--salvar-modelo` no fim da linha dela.

## 4. Colunas disponiveis

### Conjunto 03 (tecnico), H1 - 60 colunas

Controle: `time` `janela` `symbol` `timeframe`

Base: `M_close` `C_log_return` `C_amplitude`

Calendario: `C_fracao_semana` `C_hora_sin` `C_hora_cos` `C_diasemana_sin`
`C_diasemana_cos` `C_pos_gap`

Indicadores: `C_dist_sma_24` `C_dist_sma_120` `C_vol_realizada_24`
`C_vol_realizada_120` `C_atr_pct_14` `C_bb_pct_20` `C_bb_largura_20`

S&P500: `C_sp_log_return` `C_sp_amplitude` `C_sp_vol_realizada_120`
`C_sp_dist_sma_120` `C_sp_disponivel`

Sazonal: `C_sazonal_vol_hora` `C_sazonal_vol_diasemana` `C_sazonal_media_hora`

MinMax: `T_close_minmax` `T_log_return_minmax` `T_amplitude_minmax`
`T_dist_sma_24_minmax` `T_dist_sma_120_minmax` `T_vol_realizada_24_minmax`
`T_vol_realizada_120_minmax` `T_atr_pct_14_minmax` `T_bb_largura_20_minmax`
`T_sp_log_return_minmax` `T_sp_amplitude_minmax` `T_sp_vol_realizada_120_minmax`
`T_sp_dist_sma_120_minmax` `T_sazonal_vol_hora_minmax`
`T_sazonal_vol_diasemana_minmax` `T_sazonal_media_hora_minmax`

z-score: `T_close_zscore` `T_log_return_zscore` `T_amplitude_zscore`
`T_dist_sma_24_zscore` `T_dist_sma_120_zscore` `T_vol_realizada_24_zscore`
`T_vol_realizada_120_zscore` `T_atr_pct_14_zscore` `T_bb_largura_20_zscore`
`T_sp_log_return_zscore` `T_sp_amplitude_zscore` `T_sp_vol_realizada_120_zscore`
`T_sp_dist_sma_120_zscore` `T_sazonal_vol_hora_zscore`
`T_sazonal_vol_diasemana_zscore` `T_sazonal_media_hora_zscore`

### Conjunto 03 (tecnico), D1 - 52 colunas

Igual ao H1 com tres diferencas: as janelas sao 5 e 22 em vez de 24 e 120
(`C_dist_sma_5` `C_dist_sma_22` `C_vol_realizada_5` `C_vol_realizada_22`
`C_sp_vol_realizada_22` `C_sp_dist_sma_22` e as versoes `T_`), nao existem
`C_hora_sin` `C_hora_cos`, e das sazonais so sobra
`C_sazonal_vol_diasemana` (D1 tem uma barra por dia, entao hora nao existe).

### Conjunto 02 (base), H1 - 40 colunas

`time` `janela` `C_data_trat` `C_hora_sin` `C_hora_cos` `M_alta` `M_minima`
`M_fechamento` `C_mm_curta` `C_mm_longa` `C_volatilidade` `C_posicao_banda`
`M_sp_fechamento` `C_sp_volatilidade` `C_sp_disponivel` `C_sazonal_vol_hora`
`C_sazonal_vol_diasemana` `C_sazonal_media_hora` `T_alta_minmax`
`T_minima_minmax` `T_fechamento_minmax` `T_mm_curta_minmax` `T_mm_longa_minmax`
`T_volatilidade_minmax` `T_sp_fechamento_minmax` `T_sp_volatilidade_minmax`
`T_sazonal_vol_hora_minmax` `T_sazonal_vol_diasemana_minmax`
`T_sazonal_media_hora_minmax` `T_alta_zscore` `T_minima_zscore`
`T_fechamento_zscore` `T_mm_curta_zscore` `T_mm_longa_zscore`
`T_volatilidade_zscore` `T_sp_fechamento_zscore` `T_sp_volatilidade_zscore`
`T_sazonal_vol_hora_zscore` `T_sazonal_vol_diasemana_zscore`
`T_sazonal_media_hora_zscore`

### Conjunto 02 (base), D1 - 32 colunas

O mesmo sem `C_hora_sin` `C_hora_cos` `C_sazonal_vol_hora`
`C_sazonal_media_hora` e sem as versoes `T_` dessas duas ultimas.

### Cuidado ao escolher

`M_alta`, `M_minima` e `M_fechamento` (e as versoes `T_`) sao praticamente a
mesma serie: a correlacao entre elas em H1 fica entre 0,9993 e 0,9996, e o VIF
passa de 4.000. Escolher as tres juntas nao traz informacao nova, so
instabilidade. O mesmo vale para `C_mm_curta` com `M_fechamento`.

Minimo de colunas por modelo: BiLSTM 3, Keras 3, TFT 4 (e o TFT exige ao menos
uma coluna de calendario).

## 5. Trazer os resultados de volta

Copie a pasta `treinos\` inteira. Sem os `modelo.pkl`, cada treino ocupa menos
de 1 MB.

Na maquina principal, junte os catalogos:

```
python juntar_catalogos.py "E:\treinos" "F:\treinos" -o catalogo_geral.csv
```

O script avisa se algum ID aparecer duas vezes, o que so acontece se duas
maquinas tiverem recebido a mesma letra.

## 6. O que este pacote nao faz

Nao agenda, nao retoma sozinho depois que a maquina reinicia, e nao sabe o que
as outras maquinas ja fizeram. Para isso existe a pasta `Docker_Treino/`.

## 7. Antes de analisar os resultados

Leia o `COBERTURA.md` que esta aqui ao lado. Tres dos cinco pares tem buraco de
historico, e um deles (USDCHF) tem o buraco dentro de uma janela de avaliacao.
Isso muda como os numeros daquela janela devem ser lidos.
