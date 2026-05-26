import yfinance as yf
import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
import logging

# Configuración de logs
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_historical_data(ticker="^GSPC", start="2010-01-01"):
    """
    Descarga datos históricos utilizando yfinance.
    """
    logging.info(f"Descargando datos para {ticker} desde {start}...")
    df = yf.download(ticker, start=start)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Close']].copy()
    df.index = pd.to_datetime(df.index)
    return df

def feature_engineering(df):
    """
    Crea características (moving averages, lags) para el modelo.
    """
    df = df.copy()
    # Medias móviles
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()

    # Lags
    df['Lag1'] = df['Close'].shift(1)
    df['Lag5'] = df['Close'].shift(5)

    df = df.dropna()
    return df

def train_and_evaluate_models(df):
    """
    Entrena y compara modelos usando TimeSeriesSplit.
    """
    features = ['MA10', 'MA50', 'MA200', 'Lag1', 'Lag5']
    X = df[features]
    y = df['Close']

    split_idx = int(len(df) * 0.8)
    X_train_full, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_full, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models_config = {
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5)
    }

    results = []
    best_pipeline = None
    best_rmse = float('inf')
    best_model_name = ""

    tscv = TimeSeriesSplit(n_splits=5)

    for name, model in models_config.items():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', model)
        ])

        cv_rmses = []
        for train_index, val_index in tscv.split(X_train_full):
            X_tr, X_val = X_train_full.iloc[train_index], X_train_full.iloc[val_index]
            y_tr, y_val = y_train_full.iloc[train_index], y_train_full.iloc[val_index]
            pipeline.fit(X_tr, y_tr)
            preds = pipeline.predict(X_val)
            cv_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))

        pipeline.fit(X_train_full, y_train_full)
        test_preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        mae = mean_absolute_error(y_test, test_preds)
        r2 = r2_score(y_test, test_preds)

        results.append({
            'Model': name,
            'CV_RMSE_Mean': np.mean(cv_rmses),
            'Test_RMSE': rmse,
            'Test_MAE': mae,
            'Test_R2': r2
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_pipeline = pipeline
            best_model_name = name

    logging.info(f"Ganador: {best_model_name} con RMSE: {best_rmse:.4f}")

    test_preds = best_pipeline.predict(X_test)
    residuals = y_test - test_preds
    sigma_residuals = np.std(residuals)

    return best_pipeline, pd.DataFrame(results), X_test, y_test, test_preds, sigma_residuals, features

def run_forecast(df_historical, model, features, sigma, end_date="2027-12-31"):
    """
    Realiza la proyección futura de forma autorregresiva con choques estocásticos.
    """
    logging.info(f"Iniciando proyección hasta {end_date}...")

    last_date = df_historical.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), end=end_date, freq='B')

    forecast_df = pd.DataFrame(index=future_dates, columns=['Close', 'Upper_CI', 'Lower_CI'])

    current_data = df_historical[['Close']].copy()

    for date in future_dates:
        temp_df = current_data.tail(250).copy()

        ma10 = temp_df['Close'].rolling(window=10).mean().iloc[-1]
        ma50 = temp_df['Close'].rolling(window=50).mean().iloc[-1]
        ma200 = temp_df['Close'].rolling(window=200).mean().iloc[-1]
        lag1 = temp_df['Close'].iloc[-1]
        lag5 = temp_df['Close'].iloc[-5] if len(temp_df) >= 5 else temp_df['Close'].iloc[0]

        X_curr = pd.DataFrame([[ma10, ma50, ma200, lag1, lag5]], columns=features)

        pred_base = model.predict(X_curr)[0]
        shock = np.random.normal(0, sigma)
        pred_final = pred_base + shock

        forecast_df.loc[date, 'Close'] = pred_final
        forecast_df.loc[date, 'Upper_CI'] = pred_final + 1.96 * sigma
        forecast_df.loc[date, 'Lower_CI'] = pred_final - 1.96 * sigma

        new_row = pd.DataFrame({'Close': [pred_final]}, index=[date])
        current_data = pd.concat([current_data, new_row])

    return forecast_df

def export_to_excel(metrics_df, backtest_df, forecast_df, filename="financial_forecast_report.xlsx"):
    """
    Exporta los resultados a un archivo Excel con formato financiero.
    """
    logging.info(f"Exportando resultados a {filename}...")

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        metrics_df.to_excel(writer, sheet_name='Model_Evaluation', index=False)
        backtest_df.to_excel(writer, sheet_name='Backtesting_Historical')
        forecast_df.to_excel(writer, sheet_name='Future_Projections')

        workbook = writer.book

        # Estilos
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
        alignment = Alignment(horizontal="center")
        border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))

        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]

            # Formato de cabecera
            for cell in sheet[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = alignment
                cell.border = border

            # Ajustar ancho de columnas
            for col in sheet.columns:
                max_length = 0
                column = col[0].column_letter
                for cell in col:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = (max_length + 2)
                sheet.column_dimensions[column].width = adjusted_width

            # Formato numérico para datos financieros
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = '#,##0.00'
                    cell.alignment = Alignment(horizontal="right")

    logging.info("Exportación completada exitosamente.")

if __name__ == "__main__":
    # 1. Obtener datos
    data = get_historical_data()
    data_feat = feature_engineering(data)

    # 2. Entrenar y evaluar
    best_mod, metrics, X_test, y_test, y_pred, sigma, feat_cols = train_and_evaluate_models(data_feat)

    # 3. Backtesting data frame
    backtest_results = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred,
        'Error': y_test - y_pred
    }, index=y_test.index)

    # 4. Proyección futura
    forecast = run_forecast(data[['Close']], best_mod, feat_cols, sigma)

    # 5. Exportar
    export_to_excel(metrics, backtest_results, forecast)
