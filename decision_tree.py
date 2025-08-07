# Decision Tree Regression Example
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt

X = np.arange(1, 11).reshape(-1, 1)
y = X**2 + np.random.randn(10, 1) * 10

regressor = DecisionTreeRegressor()
regressor.fit(X, y)

X_grid = np.arange(1, 10.1, 0.1).reshape(-1, 1)
plt.scatter(X, y, color='blue')
plt.plot(X_grid, regressor.predict(X_grid), color='red')
plt.title("Decision Tree Regression")
plt.show()
