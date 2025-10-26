from flask import Flask, render_template_string, request
import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt
import io
import base64
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

app = Flask(__name__)

COMPANY_NAMES = {
    'AAPL': 'Apple Inc.',
    'AMZN': 'Amazon.com, Inc.',
    'GOOG': 'Alphabet Inc. (Google)',
    'TSLA': 'Tesla, Inc.',
    'MSFT': 'Microsoft Corporation',
    'INTC': 'Intel Corporation',
    'IBM': 'International Business Machines',
}
TEMPLATE = '''
<!doctype html>
<html>
<head>
    <title>Stock LSTM Prediction Dashboard</title>
    <style>
      body { font-family: 'Segoe UI', Arial, sans-serif; background: #f6f7fb; color: #223366; margin: 0; padding: 0; }
      .container { max-width: 900px; margin: 32px auto; padding: 32px; background: white; border-radius: 15px; box-shadow: 0 2px 25px #aaa;}
      h1 { background: linear-gradient(to right, #70b9fb, #14519b); color: white; font-size: 2.2em; padding: 20px 0px 15px 25px; border-radius: 10px; margin: -32px -32px 36px -32px;}
      table { font-size: 1.12em; margin: 8px 0 18px 0; border-collapse: collapse; }
      th, td { text-align: left; padding: 5px 10px; }
      th { background: #f0f6ff; color: #14519b; }
      td { background: #f8fcff; }
      .formrow { margin-bottom: 18px; }
      select, input[type=submit] {
        padding: 10px 15px;
        margin: 5px 8px 5px 0px;
        font-size: 1.18em;
        border-radius: 8px;
        border: 1.5px solid #14519b;
      }
      input[type=submit] {
        background: #14519b;
        color: white;
        cursor: pointer;
        font-weight: bold;
      }
      input[type=submit]:hover {
        background: #0d325c;
      }
      .error { color: #b91414; font-weight: bold; font-size: 1.17em; margin-top: 16px; }
      img { border: 1.5px solid #14519b; margin-top: 28px; border-radius: 10px;}
      .metrics { font-size: 1.14em; margin:12px 0 8px 0;}
    </style>
</head>
<body>
  <div class="container">
  <h1>LSTM Stock Price Prediction</h1>
  <form method="post">
      <div class="formrow">
      <label style="font-size:1.14em;">Select Company Stock:</label>
      <select name="csvfile" required>
        {% for file,name in csvfiles %}
          <option value="{{file}}" {% if file == csvfile %}selected{% endif %}>{{name}}</option>
        {% endfor %}
      </select>
      <input type="submit" value="Analyze">
      </div>
  </form>
  {% if plot_url %}
      <table>
        <tr><th>Company</th><td>{{ company_name }}</td></tr>
        <tr><th>Data Points</th><td>{{ samples }}</td></tr>
        <tr><th>Date Range</th><td>{{ firstdate }} to {{ lastdate }}</td></tr>
        <tr><th>Model Test RMSE</th><td>{{ rmse | round(2) }}</td></tr>
      </table>
      <img src="{{ plot_url }}" width="800"/>
  {% elif error %}
    <div class="error">{{ error }}</div>
  {% endif %}
  <div class="metrics">
    <b>Model:</b> 2-layer LSTM, 7 epochs.<br>
    
    <b>Supported companies:</b> Apple, Amazon, Google, Tesla, Microsoft, Intel, IBM .
  </div>
  </div>
</body>
</html>
'''

def get_company_name_from_file(filename):
    for ticker, name in COMPANY_NAMES.items():
        if filename.upper().startswith(ticker):
            return name
    return filename.replace('_stock.csv','').replace('_data.csv','').replace('.csv','').replace('_',' ').title()

def analyze_stock_csv(filepath):
    try:
        df = pd.read_csv(filepath)
        close_col = None
        for cname in ['Close', 'close', 'Adj Close', 'Adj_Close', 'adjclose', 'closing']:
            if cname in df.columns:
                close_col = cname
                break
        if close_col is None:
            return None, None, None, None, None, "No close price column found in file."
        df[close_col] = pd.to_numeric(df[close_col], errors='coerce')
        df = df[[close_col]].dropna()
        scaler = MinMaxScaler()
        df['Close_Scaled'] = scaler.fit_transform(df[[close_col]])
        SEQ_LEN = 60
        d = df['Close_Scaled'].values
        X, y = [], []
        for i in range(SEQ_LEN, len(d)):
            X.append(d[i-SEQ_LEN:i])
            y.append(d[i])
        X, y = np.array(X), np.array(y)
        if len(X) < 30:
            return None, None, None, None, None, "Not enough data for prediction in this file."
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(SEQ_LEN, 1)),
            LSTM(50),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, y_train, epochs=7, batch_size=32, verbose=0)
        y_pred = model.predict(X_test)
        y_pred_unscaled = scaler.inverse_transform(y_pred.reshape(-1, 1))
        y_test_unscaled = scaler.inverse_transform(y_test.reshape(-1, 1))
        fig, ax = plt.subplots(figsize=(12,6))
        ax.plot(y_test_unscaled, label='Actual')
        ax.plot(y_pred_unscaled, label='Predicted')
        ax.set_title(f"{get_company_name_from_file(filepath)}: Actual vs Predicted Closing Price", size=16)
        ax.legend(fontsize=13)
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plot_data = base64.b64encode(buf.getvalue()).decode()
        plot_url = f'data:image/png;base64,{plot_data}'
        plt.close(fig)
        rmse = np.sqrt(mean_squared_error(y_test_unscaled, y_pred_unscaled))
        firstdate, lastdate = 'Today', 'Tomowrow'
        if "Date" in df.columns:
            firstdate = str(df["Date"].iloc[0])
            lastdate = str(df["Date"].iloc[-1])
        return plot_url, len(df), firstdate, lastdate, rmse, None
    except Exception as e:
        return None, None, None, None, None, f"Error: {e}"


@app.route('/', methods=['GET', 'POST'])
def home():
    all_csvs = glob.glob("*_stock.csv") + glob.glob("*_data.csv")
    csvfiles = [(f, get_company_name_from_file(f)) for f in all_csvs]
    selected_file = csvfiles[0][0] if csvfiles else ""
    plot_url=error=company_name=samples=firstdate=lastdate=rmse=None
    if request.method == 'POST':
        selected_file = request.form['csvfile']
        company_name = get_company_name_from_file(selected_file)
        plot_url, samples, firstdate, lastdate, rmse, error = analyze_stock_csv(selected_file)
    return render_template_string(TEMPLATE,
        csvfiles=csvfiles, csvfile=selected_file,
        plot_url=plot_url, error=error, company_name=company_name,
        samples=samples, firstdate=firstdate, lastdate=lastdate, rmse=rmse)

if __name__ == "__main__":
    app.run(debug=True)
