import MetaTrader5 as mt5
from datetime import datetime
import pandas as pd
import os  

# Dados para pegar direto do MQL5
# ------------------------------------------------------------------------------------------------
login = 50040584
passw = "J)%4~Jcv"
server = "GrandCapital-Demo"

# Inicializando a conta ao MQL5
try:
    if not mt5.initialize(login=login, password=passw, server=server):
        print("Falha ao inicializar o MetaTrader 5. "
              "Verifique suas credenciais e conexão.")
        mt5.shutdown()
        exit()
    else:
        print("MetaTrader 5 inicializado com sucesso!")
except Exception as e:
    print(f"Erro ao inicializar o MetaTrader 5: {e}")
    exit()
    

# Listando todos os simbolos disponiveis na corretora
symbols = mt5.symbols_get()
for s in symbols:
    print(s.name)


#Buscando um em especifico
filtro = "SP"
for s in mt5.symbols_get():
    if filtro.upper() in s.name.upper():
        print(s.name)




