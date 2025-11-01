import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv
import RBF

data = np.loadtxt("./data/spiral_d.csv", delimiter=",")
X = data[:, :2].T   # 2 x N
y = data[:, 2]      # N
y = np.where(y==1, 1, -1)

plt.figure(figsize=(6,6))
plt.scatter(X[0, y==1], X[1, y==1], marker='s', color='r', label='Classe 1')
plt.scatter(X[0, y==-1], X[1, y==-1], marker='o', color='b', label='Classe -1')
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Distribuição dos dados")
plt.legend()
#plt.show()

N = X.shape[1]
indices = np.arange(N)
np.random.shuffle(indices)
N_train = int(0.8*N)
train_idx = indices[:N_train]
test_idx  = indices[N_train:]

X_train = X[:, train_idx]
y_train = y[train_idx]

X_test  = X[:, test_idx]
y_test  = y[test_idx]

Y_train_rbf = y_train.reshape(1, -1)
Y_test_rbf  = y_test.reshape(1, -1)

rbf = RBF.RBF(X_train, Y_train_rbf, n_centers=50, sigma=1.0, learning_rate=1e-2, max_epoch=500)
rbf.fit()
Y_pred = rbf.predict(X_train)

# Visualização simples
plt.figure()
plt.scatter(X_train[0, :], X_train[1, :], c=Y_pred.ravel(), cmap='coolwarm')
plt.title("Classificação pela RBF")
plt.show()
bp=1