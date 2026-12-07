"""Testa as partes do 1_tft.py que nao dependem do torch.

As bibliotecas pesadas entram como stub em sys.modules: o que esta sendo
testado e a logica de metricas, cobertura e catalogo, nao a rede.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd


def _stub(nome, **atributos):
    mod = types.ModuleType(nome)
    for k, v in atributos.items():
        setattr(mod, k, v)
    sys.modules[nome] = mod
    return mod


class _Qualquer:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, nome):
        return _Qualquer()

    def __call__(self, *a, **k):
        return _Qualquer()


_stub("torch", Tensor=_Qualquer, cuda=_Qualquer(), manual_seed=lambda *a: None)
_stub("lightning")
_stub("lightning.pytorch", Trainer=_Qualquer, Callback=_Qualquer,
      seed_everything=lambda *a, **k: None)
_stub("lightning.pytorch.callbacks", EarlyStopping=_Qualquer)
_stub("lightning.fabric")
_stub("lightning.fabric.utilities")
_stub("pytorch_forecasting", TemporalFusionTransformer=_Qualquer,
      TimeSeriesDataSet=_Qualquer)
_stub("pytorch_forecasting.data")
_stub("pytorch_forecasting.data.encoders", TorchNormalizer=_Qualquer)
_stub("pytorch_forecasting.metrics", QuantileLoss=_Qualquer, RMSE=_Qualquer)

import importlib.util
spec = importlib.util.spec_from_file_location("tft", Path(__file__).parent / "1_tft.py")
tft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tft)

falhas = []


def checar(nome, condicao, detalhe=""):
    marca = "ok  " if condicao else "FALHA"
    print(f"  {marca} {nome}" + (f"   {detalhe}" if detalhe and not condicao else ""))
    if not condicao:
        falhas.append(nome)


print("\n1) quantis")
checar("padrao tem 5 quantis", len(tft.QUANTIS) == 5, str(tft.QUANTIS))
checar("padrao igualmente espacado",
       len({round(b - a, 10) for a, b in zip(tft.QUANTIS, tft.QUANTIS[1:])}) == 1,
       str(tft.QUANTIS))
checar("mediana no centro", tft.QUANTIS[len(tft.QUANTIS) // 2] == 0.5)
checar("2 intervalos aninhados", len(tft.pares_de_intervalo(tft.QUANTIS)) == 2,
       str(tft.pares_de_intervalo(tft.QUANTIS)))
checar("pares de fora para dentro",
       tft.pares_de_intervalo(tft.QUANTIS) == [(0.1, 0.9), (0.3, 0.7)])
checar("nomes sem colisao",
       len({tft.nome_quantil(q) for q in tft.QUANTIS}) == len(tft.QUANTIS))
checar("nome_quantil arredonda certo", tft.nome_quantil(0.05) == "q05"
       and tft.nome_quantil(0.3) == "q30" and tft.nome_quantil(0.95) == "q95")

for ruim, motivo in (([0.1, 0.9], "sem mediana"),
                     ([0.9, 0.5, 0.1], "fora de ordem"),
                     ([0.1, 0.1, 0.5], "repetido"),
                     ([0.0, 0.5, 1.0], "fora de (0,1)")):
    try:
        tft.validar_quantis(ruim)
        checar(f"rejeita {motivo}", False, str(ruim))
    except ValueError:
        checar(f"rejeita {motivo}", True)
checar("aceita lista valida",
       tft.validar_quantis([0.1, 0.3, 0.5, 0.7, 0.9]) == [0.1, 0.3, 0.5, 0.7, 0.9])


print("\n2) metricas por serie nao misturam unidades")
rng = np.random.default_rng(7)
n = 400
linhas = []
# EURUSD na casa de 1,12 e USDJPY na casa de 157: escalas muito diferentes
for simbolo, nivel, passo in (("EURUSD", 1.12, 0.0008), ("USDJPY", 157.0, 0.09)):
    real = nivel + np.cumsum(rng.normal(0, passo, n))
    naive = np.concatenate([[real[0]], real[:-1]])
    previsto = naive + rng.normal(0, passo * 0.9, n)
    linhas.append(pd.DataFrame({
        "symbol": simbolo, "time_idx": np.arange(n),
        "janela": np.repeat(np.arange(n // 20), 20),
        "real": real, "previsto": previsto, "naive": naive}))
previsoes = pd.concat(linhas, ignore_index=True)
passos = {"EURUSD": np.full(200, 0.0008), "USDJPY": np.full(200, 0.09)}

por_serie = tft.avaliar_por_serie(previsoes, passos, "nivel")
checar("uma entrada por moeda", sorted(por_serie) == ["EURUSD", "USDJPY"])
checar("RMSE do EURUSD na escala do EURUSD", por_serie["EURUSD"]["rmse"] < 0.01,
       f"{por_serie['EURUSD']['rmse']:.6g}")
checar("RMSE do USDJPY na escala do USDJPY", por_serie["USDJPY"]["rmse"] > 0.01,
       f"{por_serie['USDJPY']['rmse']:.6g}")
checar("n por serie correto", all(m["n"] == n for m in por_serie.values()))

# o que o codigo antigo fazia: empilhar tudo e medir junto
misturado = tft.avaliar(previsoes["real"].to_numpy(), previsoes["previsto"].to_numpy(),
                        previsoes["naive"].to_numpy(),
                        np.concatenate(list(passos.values())), "nivel")
checar("agregado antigo era dominado pela maior escala",
       abs(misturado["rmse"] - por_serie["USDJPY"]["rmse"]) <
       abs(misturado["rmse"] - por_serie["EURUSD"]["rmse"]),
       f"misturado {misturado['rmse']:.6g}")

ag = tft.resumo_entre_series(por_serie)
checar("agregado nao traz RMSE", ag["rmse"] is None)
checar("agregado nao traz MAE", ag["mae"] is None)
checar("agregado nao traz DM", ag["dm_p_valor"] is None)
checar("agregado traz MASE medio",
       abs(ag["mase"] - np.mean([m["mase"] for m in por_serie.values()])) < 1e-12)
checar("agregado conta quem bate o naive", 0 <= ag["series_que_batem_naive"] <= 2)
checar("agregado tem aviso", "nao se somam" in ag["aviso"])
checar("agregado de uma serie so nao existe",
       tft.resumo_entre_series({"EURUSD": por_serie["EURUSD"]})["n_series"] == 1)


print("\n3) cobertura dos intervalos")
ruido = rng.normal(0, 1.0, 20000)
base = pd.DataFrame({"symbol": "X", "real": ruido})
from scipy.stats import norm
for q in tft.QUANTIS:
    base[tft.nome_quantil(q)] = norm.ppf(q)
cob = tft.cobertura_intervalos(base, tft.QUANTIS)
checar("uma entrada por moeda", list(cob) == ["X"])
checar("dois intervalos", len(cob["X"]) == 2)
q10_90 = cob["X"][0]
q30_70 = cob["X"][1]
checar("intervalo externo rotulado q10-q90", q10_90["intervalo"] == "q10-q90")
checar("nominal do externo = 0.8", abs(q10_90["nominal"] - 0.8) < 1e-9)
checar("observado do externo bate o nominal",
       abs(q10_90["observado"] - 0.8) < 0.02, f"{q10_90['observado']:.4f}")
checar("observado do interno bate o nominal",
       abs(q30_70["observado"] - 0.4) < 0.02, f"{q30_70['observado']:.4f}")
checar("externo mais largo que o interno",
       q10_90["largura_media"] > q30_70["largura_media"])

estreito = base.copy()
for q in tft.QUANTIS:
    estreito[tft.nome_quantil(q)] = norm.ppf(q) * 0.3
cob_ruim = tft.cobertura_intervalos(estreito, tft.QUANTIS)
checar("intervalo estreito demais e detectado",
       cob_ruim["X"][0]["observado"] < 0.5, f"{cob_ruim['X'][0]['observado']:.4f}")

checar("sem quantis no quadro, cobertura vazia",
       tft.cobertura_intervalos(pd.DataFrame({"symbol": ["X"], "real": [1.0]}),
                                tft.QUANTIS) == {})


print("\n4) catalogo")
checar("4 colunas novas",
       [c for c in tft.COLUNAS_CATALOGO
        if c in ("modo", "n_series", "series", "agregado")] ==
       ["modo", "n_series", "series", "agregado"])
checar("versao 2", tft.VERSAO_CATALOGO == "2")
checar("sem coluna repetida",
       len(tft.COLUNAS_CATALOGO) == len(set(tft.COLUNAS_CATALOGO)))

import tempfile
import json

with tempfile.TemporaryDirectory() as tmp:
    pasta = Path(tmp)

    # catalogo da versao 1, como o que ja existe na maquina
    antigo = [c for c in tft.COLUNAS_CATALOGO
              if c not in ("modo", "n_series", "series", "agregado")]
    pd.DataFrame([{**{c: "" for c in antigo}, "id": "A0001",
                   "simbolo": "EURUSD", "rmse": "0.0009",
                   "versao_catalogo": "1"}],
                 columns=antigo).to_csv(pasta / "catalogo.csv", sep="\t", index=False)

    precisa_cab = tft.migrar_catalogo(pasta / "catalogo.csv")
    migrado = pd.read_csv(pasta / "catalogo.csv", sep="\t", dtype=str)
    checar("migracao nao pede cabecalho novo", precisa_cab is False)
    checar("migracao preserva a linha antiga", len(migrado) == 1)
    checar("migracao poe as colunas na ordem certa",
           migrado.columns.tolist() == tft.COLUNAS_CATALOGO)
    checar("migracao preenche modo", migrado.loc[0, "modo"] == "separado")
    checar("migracao preenche series com o simbolo",
           migrado.loc[0, "series"] == "EURUSD")
    checar("migracao guarda copia do anterior",
           (pasta / "catalogo_antes_v2.csv").exists())
    checar("migracao preserva o dado antigo", migrado.loc[0, "rmse"] == "0.0009")

    # treino conjunto: 2 linhas por moeda + 1 agregada
    parametros = {"id": "A0002", "modelo": "TFT", "variante": "quantil",
                  "diretorio_dados": "Moedas", "simbolo": "TODAS",
                  "modo": "conjunto", "timeframe": "D1", "conjunto": "03",
                  "escala": "zscore", "alvo": "T_close_zscore",
                  "features": ["a", "b", "c", "d"], "ordem": "", "sazonal": "",
                  "series": ["EURUSD", "USDJPY"], "janelas": 56,
                  "linhas_treino": 100, "linhas_avaliacao": 50, "segundos": 12.3,
                  "fingerprint": "deadbeef"}
    relatorio = {"metricas": por_serie, "metricas_agregado": ag,
                 "cobertura_intervalos": cob, "rmse_por_janela": {}}
    tft.registrar(pasta, "A0002_TODAS_D1_03_quantil_conjunto", parametros, relatorio)

    cat = pd.read_csv(pasta / "catalogo.csv", sep="\t", dtype=str)
    novas = cat[cat["id"] == "A0002"]
    checar("treino conjunto grava 3 linhas", len(novas) == 3, str(len(novas)))
    checar("uma linha por moeda",
           sorted(novas[novas["agregado"] == "0"]["simbolo"]) == ["EURUSD", "USDJPY"])
    checar("uma linha agregada",
           list(novas[novas["agregado"] == "1"]["simbolo"]) == ["TODAS"])
    checar("linha agregada sem RMSE",
           novas[novas["agregado"] == "1"]["rmse"].isna().all())
    checar("linha por moeda com RMSE",
           novas[novas["agregado"] == "0"]["rmse"].notna().all())
    checar("modo gravado", set(novas["modo"]) == {"conjunto"})
    checar("n_series gravado", set(novas["n_series"]) == {"2"})
    checar("series gravado", set(novas["series"]) == {"EURUSD,USDJPY"})
    checar("cabecalho segue identico", cat.columns.tolist() == tft.COLUNAS_CATALOGO)

    # treino separado: 1 linha, sem agregado
    p2 = {**parametros, "id": "A0003", "simbolo": "EURUSD", "modo": "separado",
          "series": ["EURUSD"]}
    r2 = {"metricas": {"EURUSD": por_serie["EURUSD"]}, "metricas_agregado": None,
          "cobertura_intervalos": {}, "rmse_por_janela": {}}
    tft.registrar(pasta, "A0003_EURUSD_D1_03_quantil_separado", p2, r2)
    cat = pd.read_csv(pasta / "catalogo.csv", sep="\t", dtype=str)
    so = cat[cat["id"] == "A0003"]
    checar("treino separado grava 1 linha", len(so) == 1)
    checar("separado sem linha agregada", list(so["agregado"]) == ["0"])
    checar("separado com n_series 1", list(so["n_series"]) == ["1"])

    # as duas medicoes do EURUSD convivem e sao comparaveis
    eur = cat[(cat["simbolo"] == "EURUSD") & (cat["agregado"] == "0")
              & cat["id"].isin(["A0002", "A0003"])]
    checar("EURUSD aparece nos dois modos",
           sorted(eur["modo"]) == ["conjunto", "separado"])
    checar("mesmo RMSE nos dois (mesma metrica, mesma escala)",
           len(set(eur["rmse"])) == 1, str(list(eur["rmse"])))

    # resumo.txt
    texto = tft.resumir({**relatorio, "alvo": "T_close_zscore", "n_features": 4,
                         "arquitetura": "quantil", "modo": "conjunto",
                         "treino": {"epocas_rodadas": 12, "segundos": 12.3}},
                        "A0002_TODAS_D1_03_quantil_conjunto")
    checar("resumo lista as duas moedas",
           "EURUSD" in texto and "USDJPY" in texto)
    checar("resumo tem bloco de cobertura", "COBERTURA DOS INTERVALOS" in texto)
    checar("resumo avisa sobre RMSE agregado", "nao se somam entre moedas" in texto)

print()
if falhas:
    print(f"{len(falhas)} FALHA(S): {', '.join(falhas)}")
    sys.exit(1)
print("todos os testes passaram")
