"""
Compare Simple Multiple Regression (Normal Equation) vs Full Pipeline (Gradient Descent)
- Simple: Basic preprocessing only, no feature engineering, normal equation
- Full: Feature engineering, log transforms, gradient descent (from house_price_regression.py)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Import full pipeline components
from house_price_regression import (
    load_data, preprocess_data, scale_features,
    normal_equation, gradient_descent, predict,
    compute_all_metrics, add_bias_column,
)

# =============================================================================
# SIMPLE PREPROCESSING (no feature engineering)
# =============================================================================

def encode_ordinal_quality(series, order=['Po', 'Fa', 'TA', 'Gd', 'Ex']):
    """Ordinal encoding for quality columns."""
    mapping = {val: i + 1 for i, val in enumerate(order)}
    return series.map(mapping)


def simple_preprocess(df, fit_encoders=None):
    """
    Basic preprocessing only: fill missing, encode categoricals.
    No feature engineering (no TotalBathrooms, HouseAge, GarageScore, KitchenScore).
    No log transforms. Raw SalePrice as target.
    """
    df = df.copy()
    if fit_encoders is None:
        fit_encoders = {}

    # Fill missing
    numerical_cols = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath',
                     'OverallCond', 'YearBuilt', 'KitchenAbvGr', 'GarageCars']
    for col in numerical_cols:
        if col in df.columns and df[col].isnull().any():
            if f'median_{col}' not in fit_encoders:
                fit_encoders[f'median_{col}'] = df[col].median()
            df[col] = df[col].fillna(fit_encoders[f'median_{col}'])

    categorical_cols = ['BldgType', 'HouseStyle', 'ExterQual', 'KitchenQual', 'GarageQual']
    for col in categorical_cols:
        if col in df.columns and df[col].isnull().any():
            if f'mode_{col}' not in fit_encoders:
                fit_encoders[f'mode_{col}'] = df[col].mode()[0]
            df[col] = df[col].fillna(fit_encoders[f'mode_{col}'])

    # Ordinal encode quality
    qual_order = ['Po', 'Fa', 'TA', 'Gd', 'Ex']
    df['ExterQual_enc'] = encode_ordinal_quality(df['ExterQual'], qual_order)
    df['KitchenQual_enc'] = encode_ordinal_quality(df['KitchenQual'], qual_order)
    df['GarageQual_enc'] = encode_ordinal_quality(df['GarageQual'], qual_order)
    df['ExterQual_enc'] = df['ExterQual_enc'].fillna(3)
    df['KitchenQual_enc'] = df['KitchenQual_enc'].fillna(3)
    df['GarageQual_enc'] = df['GarageQual_enc'].fillna(0)

    # Label encode
    for col in ['BldgType', 'HouseStyle']:
        le = fit_encoders.get(f'le_{col}')
        if le is None:
            le = LabelEncoder()
            df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
            fit_encoders[f'le_{col}'] = le
        else:
            def safe_transform(x):
                if x in le.classes_:
                    return le.transform([x])[0]
                return 0
            df[f'{col}_enc'] = df[col].astype(str).apply(safe_transform)

    # Raw features only - no derived features
    feature_cols = [
        'BldgType_enc', 'HouseStyle_enc', 'GrLivArea', 'BedroomAbvGr',
        'FullBath', 'HalfBath', 'OverallCond', 'YearBuilt',
        'ExterQual_enc', 'KitchenAbvGr', 'KitchenQual_enc', 'GarageCars', 'GarageQual_enc'
    ]
    X = df[feature_cols].astype(float)
    y = df['SalePrice'].values  # Raw target, no log
    return X, y, fit_encoders


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("Model Comparison: Simple (Normal Eq) vs Full (Gradient Descent)")
    print("=" * 70)

    df = load_data('AmesHousing.csv')
    # Same split as house_price_regression
    train_idx, temp_idx = train_test_split(np.arange(len(df)), test_size=0.4, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)

    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()
    df_test = df.iloc[test_idx].copy()

    # -------------------------------------------------------------------------
    # 1. SIMPLE MODEL: basic preprocessing + normal equation
    # -------------------------------------------------------------------------
    print("\n--- Simple Model (No feature eng, Normal Equation) ---")
    X_train_simple, y_train_simple, enc_simple = simple_preprocess(df_train, None)
    X_val_simple, y_val_simple, _ = simple_preprocess(df_val, enc_simple)
    X_test_simple, y_test_simple, _ = simple_preprocess(df_test, enc_simple)

    X_train_s, X_val_s, X_test_s, _, _ = scale_features(
        X_train_simple.values, X_val_simple.values, X_test_simple.values
    )
    y_train_s = y_train_simple
    y_val_s = y_val_simple
    y_test_s = y_test_simple

    theta_simple = normal_equation(X_train_s, y_train_s)
    pred_simple_test = predict(X_test_s, theta_simple)

    metrics_simple = compute_all_metrics(y_test_s, pred_simple_test)
    print(f"  Test: MSE = ${metrics_simple['MSE']:,.0f}, RMSE = ${metrics_simple['RMSE']:,.0f}, "
          f"R2 = {metrics_simple['R2']:.4f}, Accuracy = {metrics_simple['Accuracy']:.2f}%")

    # -------------------------------------------------------------------------
    # 2. FULL MODEL: feature engineering + gradient descent
    # -------------------------------------------------------------------------
    print("\n--- Full Model (Feature eng, Gradient Descent) ---")
    X_train_full, y_train_full, enc_full = preprocess_data(df_train, None)
    X_val_full, y_val_full, _ = preprocess_data(df_val, enc_full)
    X_test_full, y_test_full, _ = preprocess_data(df_test, enc_full)

    X_train_f, X_val_f, X_test_f, _, _ = scale_features(
        X_train_full.values, X_val_full.values, X_test_full.values
    )
    y_train_f = y_train_full.values
    y_test_f = y_test_full.values

    # Full model uses log(target) - convert predictions back to $
    from house_price_regression import USE_LOG_TARGET
    to_dollars = (lambda x: np.exp(x)) if USE_LOG_TARGET else (lambda x: x)
    y_test_full_dollars = to_dollars(y_test_f)

    # Train GD (use same best params as main pipeline: lr=0.1, iters=8000; 3000 suffices for convergence)
    theta_full, _ = gradient_descent(X_train_f, y_train_f, learning_rate=0.1, iterations=3000)
    pred_full_test = to_dollars(predict(X_test_f, theta_full))

    metrics_full = compute_all_metrics(y_test_full_dollars, pred_full_test)
    print(f"  Test: MSE = ${metrics_full['MSE']:,.0f}, RMSE = ${metrics_full['RMSE']:,.0f}, "
          f"R2 = {metrics_full['R2']:.4f}, Accuracy = {metrics_full['Accuracy']:.2f}%")

    # -------------------------------------------------------------------------
    # 3. COMPARISON TABLE
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("COMPARISON - Test Set")
    print("-" * 70)
    print(f"\n{'Metric':<12} {'Simple (Normal Eq)':>20} {'Full (Gradient Desc)':>20} {'Difference':>14}")
    print("-" * 70)
    for key in ['MSE', 'RMSE', 'MAE']:
        diff = metrics_full[key] - metrics_simple[key]
        print(f"{key:<12} {metrics_simple[key]:>17,.0f}   {metrics_full[key]:>17,.0f}   {diff:>+12,.0f}")
    for key in ['R2', 'MAPE', 'Accuracy']:
        diff = metrics_full[key] - metrics_simple[key]
        if key == 'R2':
            print(f"{key:<12} {metrics_simple[key]:>20.4f} {metrics_full[key]:>20.4f} {diff:>+14.4f}")
        else:
            print(f"{key:<12} {metrics_simple[key]:>19.2f}% {metrics_full[key]:>19.2f}% {diff:>+13.2f}%")

    # -------------------------------------------------------------------------
    # 4. SCATTER PLOTS: Actual vs Predicted
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    all_vals = np.concatenate([y_test_s, pred_simple_test, pred_full_test])
    lim_lo = all_vals.min() - 5000
    lim_hi = all_vals.max() + 5000
    ideal = [lim_lo, lim_hi]

    axes[0].scatter(y_test_s, pred_simple_test, alpha=0.5, color='#2E86AB', s=25, edgecolors='white')
    axes[0].plot(ideal, ideal, 'k--', linewidth=2, label='Perfect prediction')
    axes[0].set_xlabel('Actual Sale Price ($)')
    axes[0].set_ylabel('Predicted Sale Price ($)')
    axes[0].set_title(f'Simple - Normal Equation (R2 = {metrics_simple["R2"]:.4f})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(lim_lo, lim_hi)
    axes[0].set_ylim(lim_lo, lim_hi)

    axes[1].scatter(y_test_full_dollars, pred_full_test, alpha=0.5, color='#E94F37', s=25, edgecolors='white')
    axes[1].plot(ideal, ideal, 'k--', linewidth=2, label='Perfect prediction')
    axes[1].set_xlabel('Actual Sale Price ($)')
    axes[1].set_ylabel('Predicted Sale Price ($)')
    axes[1].set_title(f'Full - Gradient Descent (R2 = {metrics_full["R2"]:.4f})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(lim_lo, lim_hi)
    axes[1].set_ylim(lim_lo, lim_hi)

    plt.tight_layout()
    plt.savefig('compare_simple_vs_full.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nPlot saved to: compare_simple_vs_full.png")
    print("=" * 70)


if __name__ == '__main__':
    main()
