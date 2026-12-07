# Treino em container

Uma imagem que, em qualquer maquina com Docker, baixa os dados, le a fila,
treina o que ainda nao foi treinado, sobe o resultado e repete.

Os scripts em `scripts/` sao **copias** de `BiLSTM/` e `TFT/`. O projeto
original nao e tocado.

---

## 1. As tres pecas

**Os dados entram por manifesto.** `manifesto.json` lista caminho, tamanho e
sha256 de cada CSV tratado. Na partida o container compara com o que ja tem no
volume `dados` e baixa so o que falta. Primeira subida leva minutos; as
seguintes, segundos. O volume e montado somente leitura para os treinos.

**Os resultados saem por tarefa.** Cada item da fila vira um `tarefa` de 12
caracteres, o sha1 dos parametros normalizados. Antes de treinar, o runner
pergunta se existe `treinos/<modelo>/<tarefa>/concluido.json`. Se existe, pula.
E isso que deixa seguro rodar em laco e ter varias maquinas na mesma fila.

**O catalogo nunca e escrito em concorrencia.** Cada treino sobe o seu
`catalogo_linha.json`. O `consolidar.py` junta tudo depois. Append concorrente
num CSV compartilhado corrompe linha no meio do arquivo e so aparece meses
depois.

## 2. Preparar (uma vez, na maquina que tem os dados)

```
copy .env.exemplo .env
```

Abra o `.env` e preencha. Ele esta comentado campo por campo, inclusive onde
achar cada credencial da Cloudflare e do Google Drive.

Gere e envie os dados:

```
python runner\manifesto.py gerar "C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados" --timeframes 1d 1h -o manifesto.json
python runner\manifesto.py enviar "C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados" manifesto.json
```

Sao cerca de 147 MB em D1 e H1, subindo uma vez so.

Mande tambem a fila, para as maquinas lerem a versao central em vez da que veio
na imagem:

```
python -c "import sys;sys.path.insert(0,'runner');import armazenamento;armazenamento.abrir().subir('fila.yaml','fila.yaml')"
```

## 3. Rodar

```
docker compose build treino
docker compose run --rm treino listar     # mostra o que esta pendente
docker compose run --rm treino fila       # roda e sai
docker compose up -d treino-laco          # fica rodando, volta sozinho no boot
```

Maquina com NVIDIA:

```
docker compose --profile gpu build treino-gpu
docker compose --profile gpu run --rm treino-gpu fila
```

Consolidar o catalogo quando quiser olhar os numeros:

```
docker compose run --rm treino python runner/consolidar.py -o /treinos/catalogo.csv
```

## 4. Cloudflare R2 ou Google Drive

Troca-se com uma linha: `ARMAZENAMENTO=r2` ou `ARMAZENAMENTO=gdrive`. O resto do
runner nao sabe qual esta em uso.

| | Cloudflare R2 | Google Drive |
|---|---|---|
| credencial | 4 variaveis no `.env` | `token.json` montado em `/credenciais` |
| gerar a credencial | painel da Cloudflare, 2 minutos | `runner/autorizar_drive.py`, uma vez |
| exige cartao | sim, no cadastro | nao |
| gratis | 10 GB, egresso zero | 15 GB, dividido com Gmail e Fotos |
| listar por prefixo | nativo | lista a pasta inteira e filtra |
| subir o mesmo nome | sobrescreve | o runner sobrescreve pelo ID |

**Recomendo o R2.** O motivo nao e preco nem espaco: e que o Drive, pela API
ingenua, cria uma segunda copia quando dois clientes sobem o mesmo nome. Num
laco automatico isso vira trinta `catalogo (7).csv` em uma semana. O back-end
daqui contorna, procurando o arquivo pelo nome e dando `update` no ID em vez de
`create`, mas e contorno — no R2 o comportamento correto e o padrao.

**Se o seu Drive for pessoal, nao use conta de servico.** Conta de servico nao
tem cota de armazenamento propria: o upload falha com `storageQuotaExceeded`.
Use o `token.json` do `autorizar_drive.py`, que autoriza com o seu usuario.
Conta de servico so funciona bem em Shared Drive corporativo.

**Para testar sem nuvem nenhuma:** `ARMAZENAMENTO=local`. A pasta
`armazenamento/` do projeto vira o "bucket". Tudo funciona igual, incluindo a
deduplicacao por tarefa.

## 5. Editar a fila

`fila.yaml`. Um item por rodada. Para desligar um item sem apagar, ponha
`ativo: false`.

Mudar qualquer campo gera outra tarefa e o treino roda de novo. Repetir um item
identico nao faz nada. Isso significa que **corrigir um erro de digitacao numa
rodada ja concluida faz ela rodar outra vez** — o que normalmente e o que se
quer.

## 6. Variaveis que mudam o comportamento

| variavel | padrao | o que faz |
|---|---|---|
| `MAQUINA` | `A` | prefixo do ID. Uma letra por maquina |
| `INTERVALO` | `600` | segundos entre releituras no modo laco |
| `SALVAR_MODELO` | `0` | `1` guarda o modelo junto. Cuidado: em H1 sao gigabytes |
| `SALVAR_PREVISOES` | `1` | guarda o `previsoes.csv` |
| `ARMAZENAMENTO` | `local` | `local`, `r2` ou `gdrive` |

## 7. O que esperar que de errado

**Docker Desktop no Windows** exige WSL2 e Hyper-V. Em maquina corporativa isso
costuma depender do administrador.

**A imagem de GPU tem cerca de 6 GB**; a de CPU, cerca de 1,5 GB. Confira o
espaco antes de buildar.

**Se o `build` falhar baixando o torch**, quase sempre e disco. O `pip` precisa
do espaco do download mais o da descompactacao.

**Se duas maquinas receberem a mesma letra**, os IDs colidem. O
`consolidar.py` nao detecta isso; o `juntar_catalogos.py` do `Pacote_Treino`
detecta.

## 8. Antes de analisar os resultados

Leia o `COBERTURA.md` na raiz do projeto. Tres dos cinco pares tem buraco de
historico, e no USDCHF o buraco cai dentro de uma janela de avaliacao.
