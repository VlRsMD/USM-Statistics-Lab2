from analysis_and_adjustment_of_time_series import (
    build_initial_dataframe,
    compute_basic_dynamics,
    compute_seasonal_indices,
    fit_trend,
    forecast_next_months,
    plot_results,
)

def main():
    df = build_initial_dataframe()
    _summary = compute_basic_dynamics(df)
    seasonal_table, seasonal_index = compute_seasonal_indices(df)
    trend_info = fit_trend(df)
    a0, a1 = trend_info["a0"], trend_info["a1"]
    _forecast_df = forecast_next_months(df, seasonal_index, a0, a1, horizon=12)
    plot_results(df, seasonal_table)

    print("\nDone.")

if __name__ == "__main__":
    main()
