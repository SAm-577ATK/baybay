import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = yf.download('NVDA', period='12mo')

Y = np.array(data['Close'].pct_change())
X = np.array(data.index)

plt.plot(X, Y)
plt.title('NVDA Daily Returns')
plt.show()
