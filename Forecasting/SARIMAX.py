import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose


from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")  # Ignorar avisos para facilitar a leitura

# Verificar versões instaladas (bom para depuração)
print("Versões instaladas:")
print(f"Pandas: {pd.__version__}")
print(f"Numpy: {np.__version__}")
print(f"Statsmodels: {SARIMAX.__module__.split('.')[0]} - v{SARIMAX.__module__.split('.')[-1]}")
print(f"Seaborn: {sns.__version__}")


#---------------------------------------------------------------------------------------------------------

