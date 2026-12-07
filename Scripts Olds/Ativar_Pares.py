import MetaTrader5 as mt5
from datetime import datetime
import pandas as pd
import os  

# Dados para pegar direto do MQL5
# ------------------------------------------------------------------------------------------------
# Credenciais centralizadas em credenciais.py (raiz do projeto) - nao versionado
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from credenciais import MT5_LOGIN as login, MT5_PASSWORD as passw, MT5_SERVER as server

# Inicializando a conta ao MQL5
try:
    if not mt5.initialize(login=login, password=passw, server=server):
        print("Falha ao inicializar o MetaTrader 5. Verifique suas credenciais e conexão.")
        mt5.shutdown()
        exit()
    else:
        print("MetaTrader 5 inicializado com sucesso!")
except Exception as e:
    print(f"Erro ao inicializar o MetaTrader 5: {e}")
    exit()


# ------------------------------------------------------------------------------
# Definir pares de moedas (todos com USD)
pares = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD']

# Timeframes com PROBLEMA (M1, M5, M15)
timeframes = {
    'M1': mt5.TIMEFRAME_M1,
    'M5': mt5.TIMEFRAME_M5,
    'M15': mt5.TIMEFRAME_M15,
    'M30': mt5.TIMEFRAME_M30
}

print("="*70)
print("ETAPA 1: Ativando símbolos no Market Watch")
print("="*70)

# Ativar todos os pares no Market Watch
for par in pares:
    if mt5.symbol_select(par, True):
        print(f"  ✅ {par} ativado")
    else:
        print(f"  ⚠️  {par} já estava ativo ou erro")

print("\n" + "="*70)