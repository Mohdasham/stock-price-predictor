# Stock Price Predictor — LSTM

> Predicts future stock prices using Long Short-Term Memory (LSTM) neural networks.

## Model
- LSTM (2 layers, hidden size 50)
- Trained on 60-day sliding windows
- Built with PyTorch

## Dataset
[Stock Market Dataset — Kaggle](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset)

## Tech Stack
- Python, PyTorch, NumPy, Matplotlib, Scikit-learn

## Quick Start
```bash
git clone git@github.com:Mohdasham/stock-price-predictor.git
cd stock-price-predictor
pip install -r requirements.txt
python stock_lstm.py
```

## Results
- RMSE on test set: ~3.2
- Model captures uptrend and volatility patterns

