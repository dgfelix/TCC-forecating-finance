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

# Definir pares de moedas (todos com USD)
pares = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'SP500']

# Timeframes
timeframes = {
    '1min': mt5.TIMEFRAME_M1,
    '5min': mt5.TIMEFRAME_M5,
    '15min': mt5.TIMEFRAME_M15,
    '30min': mt5.TIMEFRAME_M30,
    '1h': mt5.TIMEFRAME_H1,
    '4h': mt5.TIMEFRAME_H4,
    '1d': mt5.TIMEFRAME_D1
}

# ------------------------------------------------------------------------------
# Período de coleta
data_inicio = datetime(2021, 1, 1)
data_fim = datetime(2026, 7, 30)
# Caminho base das pastas
caminho_base = r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados\Moedas"
# Contador de arquivos salvos
arquivos_salvos = 0


# ------------------------------------------------------------------------------
# Buscando dados de EURUSD
# A busca é feite por estipulação de Data, problema é justamente se não houver dados no total da data
dados_completos = {}
for par in pares:
    print(f"\n{'='*50}")
    print(f"Processando par: {par}")
    print(f"{'='*50}")
    
    # Loop pelos timeframes
    for pasta_tf, timeframe in timeframes.items():
        try:
            # Buscar dados
            rates = mt5.copy_rates_range(
                par,
                timeframe,
                data_inicio,
                data_fim
            )
            
            # Verificar se retornou dados
            if rates is None or len(rates) == 0:
                print(f"  ⚠️  {pasta_tf}: Nenhum dado encontrado")
                continue
            
            # Converter para DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Construir caminho completo do arquivo
            caminho_pasta = os.path.join(caminho_base, pasta_tf)
            nome_arquivo = f"{par}_{pasta_tf}.csv"
            caminho_completo = os.path.join(caminho_pasta, nome_arquivo)
            
            # Criar pasta se não existir
            os.makedirs(caminho_pasta, exist_ok=True)
            
            #Salvandos dados no CSV
            #------------------------------------------------------------------
            df.to_csv(caminho_completo, sep='\t', index=False, encoding='utf-8')
            
            arquivos_salvos += 1
            print(f"  ✅ {pasta_tf}: {len(df)} candles salvos em {nome_arquivo}")
            
            # Exibir informações
            print(f"  ✅ {pasta_tf}: {len(df)} candles | Período: {df['time'].min()} até {df['time'].max()}")
            
        except Exception as e:
            print(f"  ❌ {pasta_tf}: Erro ao buscar dados - {e}")


#------------------------------------------------------------------------------





