import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

#Generate synthetic stock data
np.random.seed(42)
prices = [100.0]
for _ in range(499):
    prices.append(max(50, prices[-1] + np.random.normal(0, 2) + 0.05))

scaler = MinMaxScaler()
scaled = scaler.fit_transform(np.array(prices).reshape(-1, 1))

#Sequences
SEQ_LEN = 60
def make_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i])
    return np.array(X), np.array(y)

X, y = make_sequences(scaled, SEQ_LEN)
split = int(0.8 * len(X))
X_train, X_test = torch.FloatTensor(X[:split]), torch.FloatTensor(X[split:])
y_train, y_test = torch.FloatTensor(y[:split]), torch.FloatTensor(y[split:])

#LSTM Model
class StockLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50, num_layers=2,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(50, 25), nn.ReLU(), nn.Linear(25, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = StockLSTM()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

#Train
for epoch in range(30):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/30 — Loss: {loss.item():.6f}")

#Predict
model.eval()
with torch.no_grad():
    preds = model(X_test).numpy()

preds_inv = scaler.inverse_transform(preds)
y_test_inv = scaler.inverse_transform(y_test.numpy())

plt.figure(figsize=(12, 5))
plt.plot(y_test_inv, label='Actual', color='blue')
plt.plot(preds_inv, label='Predicted', color='red', linestyle='--')
plt.title('Stock Price — LSTM Prediction')
plt.legend()
plt.savefig('stock_lstm.png', dpi=100)
print("Done! Plot saved.")