import yfinance as yf
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import xgboost as xgb
import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ml_model_features = ["ret_1", "ret_2", "mom_5", "mom_10",
                     "vol_5", "vol_20", "ma_short", "ma_medium", "rsi"]
# Paneme kirja neid tunnnuseid mida mudel hakkab treenimise kaigus kasutama

def load_data(stock):
    df = yf.download(stock, start="2020-01-01", end="2025-01-01")
    if df is None or df.empty:
        raise ValueError(f"Tickerile {stock} ei leitud andmeid")
    df.columns = df.columns.get_level_values(0)
    # Abifunktsioon andmete laadimiseks
    return df  

def add_ml_features(df, rsi, ma_short, ma_medium):

    df = df.copy()
    # Lisame asseti protsentuaalse muutuse naitajatL
    df["ret_1"] = df["Close"].pct_change()
    df["ret_2"] = df["Close"].pct_change(2)
    # Lisame asseti keskmise protsentuaalse muutuse naitajat
    df["mom_5"] = df["Close"].pct_change(5)
    df["mom_10"] = df["Close"].pct_change(10)
    # Kauplemismahtu lisamine
    df["vol_5"] = df["ret_1"].rolling(5).std()
    df["vol_20"] = df["ret_1"].rolling(20).std()
    # Keskmise liikuja indikaatori lisamine
    df["ma_short"] = df["Close"].rolling(ma_short).mean()
    df["ma_medium"] = df["Close"].rolling(ma_medium).mean()

    # RSI arvutamine
    delta = df["Close"].diff()
    gain = delta.clip(lower = 0).rolling(rsi).mean()
    loss = (-delta.clip(upper = 0)).rolling(rsi).mean()
    df["rsi"] = 100 * gain / (gain + loss).replace(0, np.nan)
    df.loc[(gain + loss) == 0, "rsi"] = 50

    return df

def train_xgb(df ,ml_model_features, train_window):
    #Abifunktsioon, mis treenib mudelit

    df = df.copy()
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int) 
    df = df.dropna().copy()

    x_full = df[ml_model_features] # Maarame, missuguste tunnuste peal mudel oppima hakkab
    y_full = df["target"] # Anname sihe mudelile

    df["ml_signal"] = 0 # Tulevikus see on mudeli output
    step = 10 # Treenimissamm

    n = len(df)
    train_start = train_window

    if n <= train_window:
        raise ValueError(f"Liiga vahe andmeid: {n} paeva, vaja on ule {train_window}")
    #Tsukkel mis treenib mudelit umber mitu kordi et tulemused olid realistlikud
    for train_end in range(train_start, n, step):
        train_start = train_end - train_window
        test_start = train_end
        test_end = min(train_end + step, n)

        x_train = x_full.iloc[train_start:train_end]
        y_train = y_full.iloc[train_start:train_end]
        x_test = x_full.iloc[test_start:test_end]

        model = xgb.XGBClassifier(n_estimators = 200, learning_rate = 0.05,
                                  max_depth = 3, eval_metric = "logloss")
        model.fit(x_train, y_train)
        signal = model.predict(x_test)
        df.loc[x_test.index, "ml_signal"] = signal

    return df.iloc[train_window:].copy()

def add_strategies(df): # Abifunktsioon maarab meie strateegiate positsiooniveergu
    
    df = df.copy()
    df["buy_hold"] = 1
    df["ma_crossover"] = np.where(df["ma_short"] > df["ma_medium"], 1, 0)
    df["momentum_strategy"] = np.where(df["mom_10"] > 0, 1, 0)
    df["rsi_strategy"] = np.where(df["rsi"] < 30, 1, 0)
    
    return df

def backtest(df, strat): # Arvutab valja equity, et kuvada graafikut

    pos = df[strat].shift(1).fillna(0)
    ml_pos = pos * df["ml_signal"].shift(1).fillna(0)

    df[f"ret_{strat}"] = df["ret_1"] * pos
    df[f"ret_ml_{strat}"] = df["ret_1"] * ml_pos

    df[f"eq_{strat}"] = (1 + df[f"ret_{strat}"]).cumprod()
    df[f"eq_ml_{strat}"] = (1 + df[f"ret_ml_{strat}"]).cumprod()

    return df

def calculate_metrics(df, strat): # Hindab strateegiate tulemusi
    r = df[f"ret_{strat}"].dropna()
    r_ml = df[f"ret_ml_{strat}"].dropna()

    def sharpe(x):
        if x.std() == 0:
            return 0
        else:
            return x.mean() / x.std() * np.sqrt(252)

    eq = df[f"eq_{strat}"]
    eq_ml = df[f"eq_ml_{strat}"]

    dd = ((eq - eq.cummax()) / eq.cummax()).min()
    dd_ml = ((eq_ml - eq_ml.cummax()) / eq_ml.cummax()).min()

    return sharpe(r), sharpe(r_ml), dd, dd_ml
# Interfaci algus
root = tk.Tk()
root.title("Trading Tool")

# Need 4 sarnast koodijuppi tekkitavad insert aknaid
tk.Label(root, text = "Ticker").grid(row=0, column =0, sticky="w")
ticker_e = tk.Entry(root)
ticker_e.insert(0,"AAPL")
ticker_e.grid(row= 0, column = 1)

tk.Label(root, text="MA short").grid(row=1, column=0, sticky ="w")
ma_s_e = tk.Entry(root)
ma_s_e.insert(0, "10")
ma_s_e.grid(row=1, column=1)

tk.Label(root, text="MA medium").grid(row=2, column=0, sticky="w")
ma_m_e = tk.Entry(root)
ma_m_e.insert(0, "50")
ma_m_e.grid(row=2, column=1)

tk.Label(root, text="RSI").grid(row=3, column=0, sticky="w")
rsi_e = tk.Entry(root)
rsi_e.insert(0, "14")
rsi_e.grid(row=3, column = 1)

results = tk.Text(root, height=15, width = 45)
results.grid(row=5, column = 0, columnspan=2, pady=5)
# Tekstikast kuhu kuvatakse strateegiate meetrikad

fig = Figure(figsize=(6,4))
ax = fig.add_subplot(111)
fig.patch.set_facecolor("#222222")
ax.set_facecolor("#222222")
ax.tick_params(colors = "white")
ax.title.set_color("white")
# Matplotlibi figuur equity graafikute jaoks

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().grid(row=0, column = 2, rowspan=8, padx=10)
# Seome matplotlibi figuuri Tkinteri aknaga

def run():
    results.delete("1.0", tk.END) 
    # Kustutab eelmise jooksu tulemused

    try:
        df = load_data(ticker_e.get())
        # Laadime andmeid vastava tickeri jaoks

        df = add_ml_features(df, int(rsi_e.get()), int(ma_s_e.get()), int(ma_m_e.get()))
        # Lisame ML tunnused vastavalt kasutaja parameetritele

        df = df.dropna()
        # Viskame valja teadmatuid ridasid, et mudel tootaks hasti

        df = train_xgb(df, ml_model_features, 500)
        # Treenime XGBoost mudelit rolling window meetodil

        df = add_strategies(df)
        # Lisame klassikaliste strateegiate positsioonid

        strategies = ["buy_hold", "ma_crossover", "momentum_strategy", "rsi_strategy"]
        # List strateegiatest mida backtestime

        ax.clear()
        ax.set_facecolor("#222222")
        # Puhastame eelmise graafiku

        for s in strategies:
            df = backtest(df, s)
            # Arvutame tootlused ja equity curve antud strateegiale

            sh, sh_ml, dd, dd_ml = calculate_metrics(df,s)
            # Arvutame Sharpe ja max drawdown nii tavalisele kui ML variandile

            results.insert(tk.END, f"{s}\n")
            results.insert(tk.END, f"  Sharpe: {sh:.2f}\n")
            results.insert(tk.END, f"  ML Sharpe: {sh_ml:.2f}\n")
            results.insert(tk.END, f"  Max DD: {dd:.2%}\n")
            results.insert(tk.END, f"  ML Max DD: {dd_ml:.2%}\n\n")
            # Kuvame meetrikad tekstikasti

            ax.plot(df[f"eq_{s}"], linewidth=1, label=f"{s}")
            ax.plot(df[f"eq_ml_{s}"], linestyle="--", linewidth=1, label=f"{s} ML")
            # Joonistame equity curve nii ilma ML-ita kui ML filtriga

        ax.set_title("Equity Curves", color="white")
        ax.legend(fontsize= 8)
        ax.tick_params(colors = "white")
        fig.autofmt_xdate()
        canvas.draw()
        # Uuendame graafiku aknas

    except Exception as e:
        messagebox.showerror("Error", str(e))
        # Kui midagi läheb katki, kuvame errori popupis

tk.Button(root, text = "Run", command=run).grid(row=4, column=0, columnspan=2)
# Nupp mis paneb programmi tootama 

if __name__ == "__main__":
    root.mainloop()
    # Jookseme event loopi
