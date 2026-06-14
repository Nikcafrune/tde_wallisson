# =============================================================================
# Atividade Prática – Fluxo Básico de Machine Learning em Python
# Ferramenta: PyCharm
# =============================================================================
# Instalação das dependências (execute no terminal do PyCharm):
#   pip install pandas numpy matplotlib scikit-learn tensorflow
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# =============================================================================
# PARTE 1 – MANIPULAÇÃO DE DADOS
# =============================================================================

print("=" * 60)
print("PARTE 1 – MANIPULAÇÃO DE DADOS")
print("=" * 60)

# Criação do DataFrame com 20 registros
dados = {
    "Idade": [17, 18, 19, 20, 21, 22, 17, 18, 19, 20,
              21, 22, 23, 18, 19, 20, 21, 17, 22, 23],

    "Horas_Estudo": [1.0, 2.5, 3.0, 4.5, 5.0, 6.0, 1.5, 3.5, 4.0, 5.5,
                     6.5, 7.0, 7.5, 2.0, 3.0, 4.0, 5.0, 1.0, 6.0, 8.0],

    "Nota": [4.0, 5.5, 6.0, 7.0, 7.5, 8.0, 4.5, 6.5, 6.8, 7.8,
             8.2, 8.5, 9.0, 5.0, 6.2, 7.2, 7.6, 3.5, 8.0, 9.5],

    "Aprovado": [0, 0, 1, 1, 1, 1, 0, 1, 1, 1,
                 1, 1, 1, 0, 1, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(dados)

# Exibindo as cinco primeiras linhas
print("\n Cinco primeiras linhas do DataFrame:")
print(df.head())

# Quantidade total de registros
print(f"\n Total de registros: {len(df)}")

# Média da coluna Nota
media_nota = df["Nota"].mean()
print(f" Média da coluna Nota: {media_nota:.2f}")

# =============================================================================
# PARTE 2 – VISUALIZAÇÃO DE DADOS
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 2 – VISUALIZAÇÃO DE DADOS")
print("=" * 60)

# Gráfico de dispersão: Horas_Estudo x Nota
plt.figure(figsize=(8, 5))

# Colorindo por aprovação para enriquecer o gráfico
cores = df["Aprovado"].map({0: "red", 1: "green"})
scatter = plt.scatter(
    df["Horas_Estudo"],
    df["Nota"],
    c=cores,
    s=80,
    edgecolors="black",
    linewidths=0.5
)

# Legenda manual
from matplotlib.lines import Line2D
legenda = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
           markersize=10, label='Aprovado'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
           markersize=10, label='Reprovado')
]
plt.legend(handles=legenda, loc="upper left")

plt.title("Relação entre Horas de Estudo e Nota", fontsize=14)
plt.xlabel("Horas de Estudo", fontsize=12)
plt.ylabel("Nota", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("grafico_dispersao.png", dpi=150)  # Salva o gráfico como imagem
plt.show()
print("✅ Gráfico gerado e salvo como 'grafico_dispersao.png'")

# =============================================================================
# PARTE 3 – PRÉ-PROCESSAMENTO
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 3 – PRÉ-PROCESSAMENTO")
print("=" * 60)

# Atributos de entrada (features) e saída (target)
X = df[["Idade", "Horas_Estudo", "Nota"]].values
y = df["Aprovado"].values

# Normalização com MinMaxScaler (todos os valores entre 0 e 1)
scaler = MinMaxScaler()
X_normalizado = scaler.fit_transform(X)

print("\n Dados normalizados (MinMaxScaler) – primeiras 5 linhas:")
print(pd.DataFrame(X_normalizado, columns=["Idade", "Horas_Estudo", "Nota"]).head())

# =============================================================================
# PARTE 4 – CLASSIFICAÇÃO COM k-NN
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 4 – CLASSIFICAÇÃO COM k-NN")
print("=" * 60)

# Divisão: 70% treino / 30% teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X_normalizado, y,
    test_size=0.30,
    random_state=42
)

print(f"\n Amostras de treino : {len(X_treino)}")
print(f" Amostras de teste  : {len(X_teste)}")

# Criação e treinamento do classificador k-NN com k=3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_treino, y_treino)          # Treinamento do modelo

# Previsões no conjunto de teste
y_pred = knn.predict(X_teste)        # Realização de previsões

# Acurácia do modelo
acuracia = accuracy_score(y_teste, y_pred)
print(f"\n Acurácia do modelo k-NN: {acuracia * 100:.2f}%")

print("\n Comparação: Real vs Previsto")
for real, previsto in zip(y_teste, y_pred):
    status = "✅" if real == previsto else "❌"
    print(f"   Real: {real}  |  Previsto: {previsto}  {status}")

# =============================================================================
# PARTE 5 – REDE NEURAL COM TENSORFLOW/KERAS
# =============================================================================

print("\n" + "=" * 60)
print("PARTE 5 – REDE NEURAL COM TENSORFLOW/KERAS")
print("=" * 60)

# Construção do modelo sequencial
model = Sequential([
    Input(shape=(3,)),              # Entrada com 3 variáveis: Idade, Horas_Estudo, Nota
    Dense(8, activation="relu"),    # Camada oculta: 8 neurônios, ativação ReLU
    Dense(1, activation="sigmoid")  # Camada de saída: 1 neurônio, ativação Sigmoid (classificação binária)
])

# Compilação do modelo
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Exibindo o resumo da arquitetura
print("\n Arquitetura da Rede Neural:")
model.summary()

# Treinamento rápido (demonstrativo)
print("\n  Treinando a rede neural (20 épocas)...")
historico = model.fit(
    X_treino, y_treino,
    epochs=20,
    batch_size=4,
    verbose=0,               # verbose=0 para não poluir a saída
    validation_split=0.1
)

# Avaliação no conjunto de teste
loss, acc_keras = model.evaluate(X_teste, y_teste, verbose=0)
print(f"\n Acurácia da Rede Neural (Keras): {acc_keras * 100:.2f}%")
print(f" Loss final: {loss:.4f}")

print("\n" + "=" * 60)
print("✅ Fluxo de Machine Learning concluído com sucesso!")
print("=" * 60)
