import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

VALUES = [
    2162.63, 3001.93, 3234.33, 2462.30, 2501.28, 2713.12,
    1932.94, 2144.89, 2039.75, 2046.48, 2799.64, 3023.08,
    2148.04, 2418.20, 3270.28, 2490.74, 2721.82, 2771.07,
    2733.86, 3319.04, 3295.29, 3426.39, 3456.56, 4076.33,
    2718.06, 3513.89, 3852.14, 4159.69, 3737.97, 4190.91,
    4362.77, 4280.15, 4748.92, 5135.77, 5050.02, 6117.25,
    4515.88, 4840.17, 5489.39, 4996.29, 5133.85, 5255.99,
    5329.30, 4750.05, 5198.96, 5009.32
]


def build_initial_dataframe(values=None, start_period: str = "2022-01") -> pd.DataFrame:
    """
    Create the base DataFrame with a PeriodIndex and a single 'y' column.
    """
    if values is None:
        values = VALUES

    idx = pd.period_range(start=start_period, periods=len(values), freq="M")
    df = pd.DataFrame({"y": values}, index=idx)
    df.index.name = "Period"
    return df

def compute_basic_dynamics(df: pd.DataFrame) -> dict:
    """
    Adds Δy, chain indices and base indices to df and prints the table.
    Returns a dict with summary statistics.
    """
    df["Δy"] = df["y"].diff()
    df["I_chain_%"] = df["y"] / df["y"].shift(1) * 100
    df["I_base_%"] = df["y"] / df["y"].iloc[0] * 100

    print("\n=== Table 1: Original series with chain and base indices ===")
    print(df[["y", "Δy", "I_chain_%", "I_base_%"]].round(2))

    avg_level = df["y"].mean()
    avg_abs_change = df["Δy"].mean()
    growth_factors = df["y"] / df["y"].shift(1)
    avg_growth_rate = growth_factors[1:].prod() ** (1 / (len(df) - 1))

    print("\nAverage level (mean y): {:.2f} mil. lei".format(avg_level))
    print("Average absolute change (mean Δy): {:.2f} mil. lei/month".format(avg_abs_change))
    print("Average multiplicative growth rate: {:.5f}  (~{:.3f}%/month)".format(
        avg_growth_rate, (avg_growth_rate - 1) * 100))

    return {
        "avg_level": avg_level,
        "avg_abs_change": avg_abs_change,
        "avg_growth_rate": avg_growth_rate,
    }

def compute_seasonal_indices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Computes 12-term centered moving average, seasonal ratios and monthly
    seasonal indices (multiplicative, normalized to mean=1).

    Returns:
        seasonal_table (DataFrame): indices by month 1..12
        seasonal_index (Series): index by month number usable for mapping
    """
    ma12 = df["y"].rolling(window=12).mean()
    cma = (ma12 + ma12.shift(-1)) / 2
    df["CMA"] = cma

    df["ratio"] = df["y"] / df["CMA"]

    df["month"] = df.index.month
    seasonal_raw = df.dropna(subset=["ratio"]).groupby("month")["ratio"].mean()

    seasonal_index = seasonal_raw / seasonal_raw.mean()

    print("\n=== Table 2: Seasonal indices (multiplicative, normalized) ===")
    seasonal_table = pd.DataFrame({
        "Month": range(1, 13),
        "S_m": [seasonal_index.get(m) for m in range(1, 13)]
    }).set_index("Month")
    print(seasonal_table.round(3))

    df["S_t"] = df["month"].map(seasonal_index)
    df["y_deseason"] = df["y"] / df["S_t"]

    print("\n=== First 12 deseasonalised values ===")
    print(df[["y", "S_t", "y_deseason"]].head(12).round(2))

    return seasonal_table, seasonal_index

def fit_trend(df: pd.DataFrame) -> dict:
    """
    Fits linear trend y_deseason = a0 + a1 * t.
    Adds columns 't', 'T_t', 'trend_resid'.
    Returns dict with a0, a1, R2.
    """
    n = len(df)
    t = np.arange(1, n + 1)
    df["t"] = t

    coeffs = np.polyfit(df["t"], df["y_deseason"], 1)
    a1 = coeffs[0]
    a0 = coeffs[1]

    df["T_t"] = a0 + a1 * df["t"]
    df["trend_resid"] = df["y_deseason"] - df["T_t"]

    ss_tot = ((df["y_deseason"] - df["y_deseason"].mean()) ** 2).sum()
    ss_res = (df["trend_resid"] ** 2).sum()
    R2 = 1 - ss_res / ss_tot

    print("\n=== Trend on deseasonalised series ===")
    print("Trend equation: T_t = a0 + a1 * t")
    print("a0 (intercept) = {:.4f}".format(a0))
    print("a1 (slope)     = {:.4f}".format(a1))
    print("R^2            = {:.4f}".format(R2))

    print("\nSample of trend vs deseasonalised data:")
    print(df[["y_deseason", "T_t", "trend_resid"]].head(12).round(2))

    return {"a0": a0, "a1": a1, "R2": R2}

def forecast_next_months(
    df: pd.DataFrame,
    seasonal_index: pd.Series,
    a0: float,
    a1: float,
    horizon: int = 12,
) -> pd.DataFrame:
    """
    Forecasts the next `horizon` months using the trend + seasonal model.

    Returns:
        forecast_df: DataFrame indexed by Period with t, Seasonal_index,
                     Trend_T_t, Forecast_y.
    """
    last_t = df["t"].iloc[-1]
    future_t = np.arange(last_t + 1, last_t + horizon + 1)

    future_periods = pd.period_range(start=df.index[-1] + 1, periods=horizon, freq="M")

    T_future = a0 + a1 * future_t

    future_months = future_periods.month
    S_future = future_months.map(seasonal_index).to_numpy()

    Y_forecast = T_future * S_future

    forecast_df = pd.DataFrame(
        {
            "t": future_t,
            "Seasonal_index": S_future,
            "Trend_T_t": T_future,
            "Forecast_y": Y_forecast,
        },
        index=future_periods,
    )
    forecast_df.index.name = "Period"

    print("\n=== Forecasts for next {} months ===".format(horizon))
    print(forecast_df.round(2))

    return forecast_df

def plot_results(df: pd.DataFrame, seasonal_table: pd.DataFrame) -> None:
    """
    Produces:
        1) Plot of observed vs fitted trend*seasonal
        2) Bar chart of seasonal indices.
    """
    fitted_y = df["T_t"] * df["S_t"]

    plt.figure(figsize=(10, 4))
    plt.plot(df.index.to_timestamp(), df["y"], marker="o", label="Observed y_t")
    plt.plot(df.index.to_timestamp(), fitted_y, label="Fitted trend*seasonal")
    plt.title("Observed volumes vs fitted trend-seasonal")
    plt.xlabel("Time")
    plt.ylabel("Volume (mil. lei)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.bar(seasonal_table.index, seasonal_table["S_m"])
    plt.xticks(range(1, 13))
    plt.title("Seasonal indices S_m")
    plt.xlabel("Month")
    plt.ylabel("Index (multiplicative)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
