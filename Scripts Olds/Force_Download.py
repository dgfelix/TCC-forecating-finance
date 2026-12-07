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
    'M5': mt5.TIMEFRAME_M5
}

print("Forçando download de histórico para M1, M5 e M15...\n")
print("="*70)

'''
for par in pares:
    print(f"\n📥 Processando: {par}")
    print("-"*70)
    
    for nome_tf, tf in timeframes.items():
        # Forçar download desde 2023 até hoje
        rates = mt5.copy_rates_range(
            par,
            tf,
            datetime(2022, 9, 28),  # Data antiga para forçar download
            datetime.now()
        )
        
        if rates is None:
            erro = mt5.last_error()
            print(f"  ❌ {nome_tf}: Erro - {erro}")
        else:
            print(f"  ✅ {nome_tf}: {len(rates)} candles baixados")

print("\n" + "="*70)
print("Sincronização concluída!")
print("Aguarde alguns segundos e execute o código de coleta novamente.")
'''

def buscar_historico_completo(par, timeframe, candles_total=200000):
    """
    Busca histórico em lotes para ultrapassar limitações
    """
    lote_tamanho = 50000  # Tamanho de cada lote
    todos_dados = []
    posicao_atual = 0
    
    print(f"    🔄 Buscando {candles_total:,} candles em lotes de {lote_tamanho:,}...")
    
    while posicao_atual < candles_total:
        qtd_buscar = min(lote_tamanho, candles_total - posicao_atual)
        
        rates = mt5.copy_rates_from_pos(
            par,
            timeframe,
            posicao_atual,
            qtd_buscar
        )
        
        if rates is None or len(rates) == 0:
            break
        
        todos_dados.append(pd.DataFrame(rates))
        posicao_atual += len(rates)
        print(f"    ⏳ Coletados: {posicao_atual:,} candles...")
        
        # Se retornou menos que o esperado, chegou no fim do histórico
        if len(rates) < qtd_buscar:
            print(f"    ⚠️  Fim do histórico disponível")
            break
    
    if todos_dados:
        df_completo = pd.concat(todos_dados, ignore_index=True)
        # Remover duplicatas se houver
        df_completo = df_completo.drop_duplicates(subset=['time'])
        df_completo = df_completo.sort_values('time').reset_index(drop=True)
        return df_completo
    return None



# Caminho base das pastas
caminho_base = r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Dados\Moedas"

# Contador de arquivos salvos
arquivos_salvos = 0

for par in pares:
    print(f"\n{'='*50}")
    print(f"Processando par: {par}")
    print(f"{'='*50}")
    
    # Loop pelos timeframes
    for pasta_tf, timeframe in timeframes.items():
        try:
            # BUSCAR DADOS EM LOTES (200 mil candles)
            df = buscar_historico_completo(par, timeframe, candles_total=200000)
            
            # Verificar se retornou dados
            if df is None or len(df) == 0:
                print(f"  ⚠️  {pasta_tf}: Nenhum dado encontrado")
                continue
            
            # Converter time para datetime
            df['time'] = pd.to_datetime(df['time'], unit='s')
            
            # Construir caminho completo do arquivo
            caminho_pasta = os.path.join(caminho_base, pasta_tf)
            nome_arquivo = f"{par}_{pasta_tf}.csv"
            caminho_completo = os.path.join(caminho_pasta, nome_arquivo)
            
            # Criar pasta se não existir
            os.makedirs(caminho_pasta, exist_ok=True)
            
            # Salvando dados no CSV
            df.to_csv(caminho_completo, sep='\t', index=False, encoding='utf-8')
            
            arquivos_salvos += 1
            
            # Exibir informações
            dias_aprox = len(df) / (1440 if pasta_tf == 'M1' else 288)
            print(f"  ✅ {pasta_tf}: {len(df):,} candles salvos em {nome_arquivo}")
            print(f"  📅 Período: {df['time'].min()} até {df['time'].max()} (~{dias_aprox:.0f} dias)")
            
        except Exception as e:
            print(f"  ❌ {pasta_tf}: Erro ao buscar dados - {e}")



















