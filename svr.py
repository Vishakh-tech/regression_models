# Support Vector Regression Example
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

X = np.arange(1, 11).reshape(-1, 1)
y = X**2 + np.random.randn(10, 1) * 10

sc_X = StandardScaler()
sc_y = StandardScaler()

X_scaled = sc_X.fit_transform(X)
y_scaled = sc_y.fit_transform(y)

regressor = SVR(kernel='rbf')
regressor.fit(X_scaled, y_scaled.ravel())

plt.scatter(X_scaled, y_scaled, color='blue')
plt.plot(X_scaled, regressor.predict(X_scaled), color='red')
plt.title("SVR Regression")
plt.show()
