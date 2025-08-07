# Random Forest Regression Example
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

X = np.arange(1, 11).reshape(-1, 1)
y = X**2 + np.random.randn(10, 1) * 10

regressor = RandomForestRegressor(n_estimators=10, random_state=0)
regressor.fit(X, y.ravel())

X_grid = np.arange(1, 10.1, 0.1).reshape(-1, 1)
plt.scatter(X, y, color='blue')
plt.plot(X_grid, regressor.predict(X_grid), color='red')
plt.title("Random Forest Regression")
plt.show()
