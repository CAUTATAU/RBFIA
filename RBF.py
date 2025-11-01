import numpy as np
import matplotlib.pyplot as plt
from time import time

class RBF:
    def __init__(self, X_train: np.ndarray, Y_train: np.ndarray,
                 n_centers: int, learning_rate=1e-3, max_epoch=1000, tol=1e-6, sigma=None):
        self.X_train = X_train
        self.Y_train = Y_train
        self.p, self.N = X_train.shape
        self.m = Y_train.shape[0]  # número de saídas (1 se binário)
        self.n_centers = n_centers
        self.lr = learning_rate
        self.max_epoch = max_epoch
        self.tol = tol
        self.sigma = sigma
        self.centers = self.kmeans(X_train.T, n_centers)
        if sigma is None:
            # Distância média entre centros como base para o sigma
            dists = np.linalg.norm(self.centers[:, None, :] - self.centers[None, :, :], axis=2)
            self.sigma = np.mean(dists) / np.sqrt(2 * n_centers)
        
        # Pesos de saída (m x n_centers+1) — inclui bias
        self.W = np.random.randn(self.m, n_centers + 1) * 0.1

        print(f"Rede RBF com {n_centers} centros e {self.W.size} parâmetros.")
        print(f"Sigma inicial = {self.sigma:.5f}")

    def kmeans(self, X, k, max_iter=100):
        """Implementação simples de K-means para encontrar centros."""
        idx = np.random.choice(X.shape[0], k, replace=False)
        centers = X[idx, :]
        for _ in range(max_iter):
            dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(dist, axis=1)
            new_centers = np.array([X[labels == i].mean(axis=0) if np.any(labels == i)
                                    else centers[i] for i in range(k)])
            if np.allclose(centers, new_centers, atol=1e-5):
                break
            centers = new_centers
        return centers

    def gaussian(self, x):
        """Calcula as ativações das funções de base radial."""
        diff = x - self.centers.T[:, :, None]
        norm = np.sum(diff ** 2, axis=0)
        return np.exp(-norm / (2 * self.sigma ** 2))
    
    def forward(self, X):
        """Executa o forward pass."""
        G = np.zeros((self.n_centers, X.shape[1]))
        for i in range(X.shape[1]):
            for j in range(self.n_centers):
                diff = X[:, i] - self.centers[j]
                G[j, i] = np.exp(-np.linalg.norm(diff) ** 2 / (2 * self.sigma ** 2))
        G = np.vstack((-np.ones((1, X.shape[1])), G))
        Y_hat = self.W @ G
        return Y_hat, G
    
    def EQM(self):
        """Erro médio quadrático."""
        Y_hat, _ = self.forward(self.X_train)
        e = self.Y_train - Y_hat
        return np.sum(e ** 2) / (2 * self.N)
    
    def fit(self, show_plot=True):
        """Treina os pesos de saída via gradiente descendente."""
        epoch = 0
        EQM1 = self.EQM()
        erros = [EQM1]
        print(f"Época 0 - EQM inicial: {EQM1:.8f}")

        while epoch < self.max_epoch and EQM1 > self.tol:
            t1 = time()
            Y_hat, G = self.forward(self.X_train)
            e = self.Y_train - Y_hat
            # Gradiente descendente sobre W
            grad = -(e @ G.T) / self.N
            self.W -= self.lr * grad
            EQM1 = self.EQM()
            erros.append(EQM1)
            epoch += 1
            t2 = time()
            if epoch % 50 == 0 or epoch == 1:
                print(f"Época: {epoch:5d} | EQM: {EQM1:.8f} | Tempo: {t2 - t1:.3f}s")

        if show_plot:
            plt.figure(figsize=(6, 4))
            plt.plot(erros, 'b-', lw=2)
            plt.title("Curva de aprendizado (EQM)")
            plt.xlabel("Época")
            plt.ylabel("EQM")
            plt.grid(True)
            plt.show()

    def predict(self, X):
        """Predição."""
        Y_hat, _ = self.forward(X)
        return np.sign(Y_hat)