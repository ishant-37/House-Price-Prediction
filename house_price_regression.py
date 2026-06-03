"""
House Price Prediction - Multiple Linear Regression with Gradient Descent
Ames Housing Dataset - Complete ML Pipeline with Feature Engineering
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. DATA LOADING & FEATURE ENGINEERING
# =============================================================================

def load_data(filepath='AmesHousing.csv'):
    """Load the Ames Housing dataset."""
    df = pd.read_csv(filepath)
    return df


# -----------------------------------------------------------------------------
# Linearity / heteroscedasticity preprocessing
# Log transforms: stabilize variance (reduce heteroscedasticity) & make relationships linear
# -----------------------------------------------------------------------------
USE_LOG_TARGET = True       # log(SalePrice) - main fix for heteroscedasticity; variance in $ scales with price
USE_LOG_GRLIVAREA = True    # log1p(GrLivArea) - linearizes area vs price (diminishing returns)
USE_LOG_HOUSEAGE = True     # log1p(HouseAge) - linearizes age effect; raw age is right-skewed
USE_SQRT_TOTALBATH = False  # sqrt(TotalBathrooms) - mild skew; usually log target is enough
WINSORIZE_PERCENTILE = (1, 99)  # Cap extremes; reduces outlier leverage & variance inflation


def create_derived_features(df):
    """
    Feature engineering: Create derived features to improve model performance.
    - TotalBathrooms = FullBath + 0.5 * HalfBath
    - HouseAge = CurrentYear - YearBuilt
    - GarageScore = GarageCars * GarageQual (ordinal)
    - KitchenScore = KitchenAbvGr * KitchenQual (ordinal)
    """
    df = df.copy()
    
    # TotalBathrooms: half bathrooms contribute 0.5 value
    df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']
    
    # HouseAge: years since built
    CURRENT_YEAR = 2026  # Current year 2026
    df['HouseAge'] = CURRENT_YEAR - df['YearBuilt']
    
    return df


def encode_ordinal_quality(series, order=['Po', 'Fa', 'TA', 'Gd', 'Ex']):
    """
    Ordinal encoding for quality columns.
    Order: Po(1) < Fa(2) < TA(3) < Gd(4) < Ex(5)
    """
    mapping = {val: i + 1 for i, val in enumerate(order)}
    return series.map(mapping)


def create_garage_score(df, garage_qual_encoded):
    """GarageScore = GarageCars * GarageQual. Use 0 when no garage."""
    garage_cars = df['GarageCars'].fillna(0)
    garage_qual = garage_qual_encoded.fillna(0)  # No garage = 0
    return garage_cars * garage_qual


def create_kitchen_score(df, kitchen_qual_encoded):
    """KitchenScore = KitchenAbvGr * KitchenQual."""
    return df['KitchenAbvGr'] * kitchen_qual_encoded


def preprocess_data(df, fit_encoders=None):
    """
    Full preprocessing: cleaning, encoding, derived features.
    fit_encoders: dict of fitted encoders (from training). If None, fit new ones.
    Returns: (X, y, encoders)
    """
    df = df.copy()
    if fit_encoders is None:
        fit_encoders = {}
    
    # ---- Data Cleaning (handle missing values) ----
    # Numerical: fill with median (fit on train only)
    numerical_cols = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 
                     'OverallCond', 'YearBuilt', 'KitchenAbvGr', 'GarageCars']
    for col in numerical_cols:
        if col in df.columns and df[col].isnull().any():
            if f'median_{col}' not in fit_encoders:
                fit_encoders[f'median_{col}'] = df[col].median()
            df[col] = df[col].fillna(fit_encoders[f'median_{col}'])
    
    # Categorical: fill with mode (fit on train only)
    categorical_cols = ['BldgType', 'HouseStyle', 'ExterQual', 'KitchenQual', 'GarageQual']
    for col in categorical_cols:
        if col in df.columns and df[col].isnull().any():
            if f'mode_{col}' not in fit_encoders:
                fit_encoders[f'mode_{col}'] = df[col].mode()[0]
            df[col] = df[col].fillna(fit_encoders[f'mode_{col}'])
    
    # ---- Derived Features ----
    df = create_derived_features(df)
    
    # ---- Winsorization: cap extremes to reduce outlier leverage (fit on train only) ----
    if WINSORIZE_PERCENTILE is not None:
        lo, hi = WINSORIZE_PERCENTILE
        for col, key in [('SalePrice', 'win_SalePrice'), ('GrLivArea', 'win_GrLivArea')]:
            if col not in df.columns:
                continue
            if key not in fit_encoders:
                fit_encoders[key] = (df[col].quantile(lo / 100), df[col].quantile(hi / 100))
            low_b, high_b = fit_encoders[key]
            df[col] = df[col].clip(lower=low_b, upper=high_b)
    
    # ---- Linearity / heteroscedasticity: transform skewed predictors ----
    # log1p reduces skew & stabilizes variance; makes relationship with (log) price more linear
    if USE_LOG_GRLIVAREA:
        df['GrLivArea_lin'] = np.log1p(df['GrLivArea'])
    else:
        df['GrLivArea_lin'] = df['GrLivArea']
    if USE_LOG_HOUSEAGE:
        df['HouseAge_lin'] = np.log1p(df['HouseAge'].clip(lower=0))
    else:
        df['HouseAge_lin'] = df['HouseAge']
    if USE_SQRT_TOTALBATH:
        df['TotalBathrooms_lin'] = np.sqrt(df['TotalBathrooms'])
    else:
        df['TotalBathrooms_lin'] = df['TotalBathrooms']
    
    # ---- Ordinal Encoding (quality columns) ----
    qual_order = ['Po', 'Fa', 'TA', 'Gd', 'Ex']
    df['ExterQual_enc'] = encode_ordinal_quality(df['ExterQual'], qual_order)
    df['KitchenQual_enc'] = encode_ordinal_quality(df['KitchenQual'], qual_order)
    df['GarageQual_enc'] = encode_ordinal_quality(df['GarageQual'], qual_order)
    
    # Handle any NaN in encoded (e.g. unknown categories)
    df['ExterQual_enc'] = df['ExterQual_enc'].fillna(3)  # TA as default
    df['KitchenQual_enc'] = df['KitchenQual_enc'].fillna(3)
    df['GarageQual_enc'] = df['GarageQual_enc'].fillna(0)
    
    # GarageScore and KitchenScore
    df['GarageScore'] = create_garage_score(df, df['GarageQual_enc'])
    df['KitchenScore'] = create_kitchen_score(df, df['KitchenQual_enc'])
    
    # ---- Label Encoding (BldgType, HouseStyle) ----
    for col in ['BldgType', 'HouseStyle']:
        le = fit_encoders.get(f'le_{col}')
        if le is None:
            le = LabelEncoder()
            df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
            fit_encoders[f'le_{col}'] = le
        else:
            # Transform: handle unseen labels (use mode encoding from train)
            def safe_transform(x):
                if x in le.classes_:
                    return le.transform([x])[0]
                return fit_encoders.get(f'le_{col}_fallback', 0)
            df[f'{col}_enc'] = df[col].astype(str).apply(safe_transform)
    
    # ---- Final feature set ----
    feature_cols = [
        'BldgType_enc', 'HouseStyle_enc',
        'GrLivArea_lin', 'BedroomAbvGr', 'OverallCond',
        'ExterQual_enc',
        'TotalBathrooms_lin', 'HouseAge_lin', 'GarageScore', 'KitchenScore'
    ]
    
    X = df[feature_cols].astype(float)
    y = df['SalePrice'].copy()
    
    # ---- Optional: log-transform target for more linear relationship ----
    if USE_LOG_TARGET:
        y = np.log(y)
    
    return X, y, fit_encoders


# =============================================================================
# 2. DATA SPLITTING & SCALING (No Data Leakage)
# =============================================================================

def split_data(X, y, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42):
    """Split into train (60%), validation (20%), test (20%)."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(1 - train_ratio), random_state=random_state
    )
    val_ratio_adj = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio_adj), random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    """
    Standardize: (x - mean) / std
    Fit on training data only to prevent data leakage.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero
    
    X_train_scaled = (X_train - mean) / std
    X_val_scaled = (X_val - mean) / std
    X_test_scaled = (X_test - mean) / std
    
    return X_train_scaled, X_val_scaled, X_test_scaled, mean, std


# =============================================================================
# 3. NORMAL EQUATION - BASELINE MODEL
# =============================================================================

def add_bias_column(X):
    """Add column of 1s for intercept term."""
    return np.column_stack([np.ones(len(X)), X])


def normal_equation(X, y):
    """
    Solve for coefficients: θ = (X^T X)^{-1} X^T y
    Closed-form solution for linear regression.
    """
    X_b = add_bias_column(X)
    XtX = X_b.T @ X_b
    Xty = X_b.T @ y
    theta = np.linalg.solve(XtX, Xty)
    return theta


def predict(X, theta):
    """Linear hypothesis: h(x) = X @ theta"""
    X_b = add_bias_column(X)
    return X_b @ theta


# =============================================================================
# 4. GRADIENT DESCENT - MANUAL IMPLEMENTATION
# =============================================================================

def compute_cost(X, y, theta):
    """
    Cost function: J(θ) = (1/(2m)) * Σ(h(x) - y)^2
    Mean Squared Error.
    """
    m = len(y)
    h = predict(X, theta)
    return np.sum((h - y) ** 2) / (2 * m)


def gradient_descent(X, y, learning_rate=0.01, iterations=1000, verbose=False):
    """
    Batch gradient descent.
    Update rule: θ_j := θ_j - α * (1/m) * Σ(h(x) - y) * x_j
    """
    m = len(y)
    n_features = X.shape[1] + 1  # +1 for bias
    theta = np.zeros(n_features)
    cost_history = []
    
    for i in range(iterations):
        h = predict(X, theta)
        error = h - y
        X_b = add_bias_column(X)
        gradient = (1 / m) * (X_b.T @ error)
        theta = theta - learning_rate * gradient
        cost = compute_cost(X, y, theta)
        cost_history.append(cost)
        if verbose and (i + 1) % 200 == 0:
            print(f"  Iteration {i+1}: Cost = {cost:.2f}")
    
    return theta, cost_history


# =============================================================================
# 5. EVALUATION METRICS
# =============================================================================

def mse(y_true, y_pred):
    """Mean Squared Error"""
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    """Root Mean Squared Error"""
    return np.sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """R² (coefficient of determination)"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error (%) - lower is better; 100 - MAPE = approximate 'accuracy'"""
    mask = y_true != 0
    return 100 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))


def compute_all_metrics(y_true, y_pred):
    """Return dict of MSE, RMSE, MAE, R2, MAPE, Accuracy (100 - MAPE)."""
    m = mse(y_true, y_pred)
    r = rmse(y_true, y_pred)
    ma = mae(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape_val = mape(y_true, y_pred)
    acc = 100 - mape_val  # regression "accuracy" as 100 - MAPE
    return {'MSE': m, 'RMSE': r, 'MAE': ma, 'R2': r2, 'MAPE': mape_val, 'Accuracy': acc}


def evaluate_model(y_true, y_pred, dataset_name=""):
    """Compute and print MSE, RMSE, MAE, R², MAPE, Accuracy."""
    metrics = compute_all_metrics(y_true, y_pred)
    if dataset_name:
        print(f"  {dataset_name}: MSE = ${metrics['MSE']:,.0f}, RMSE = ${metrics['RMSE']:,.0f}, "
              f"MAE = ${metrics['MAE']:,.0f}, R² = {metrics['R2']:.4f}, MAPE = {metrics['MAPE']:.2f}%, Accuracy = {metrics['Accuracy']:.2f}%")
    return metrics


# =============================================================================
# 6. HYPERPARAMETER TUNING
# =============================================================================

def tune_hyperparameters(X_train, y_train, X_val, y_val, learning_rates, iterations_list, to_dollars_fn=None):
    """
    Grid search over learning_rate and iterations.
    Select best based on validation R² (in dollar space if to_dollars_fn provided).
    """
    if to_dollars_fn is None:
        to_dollars_fn = lambda x: x
    best_r2 = -np.inf
    best_params = None
    best_theta = None
    
    for lr in learning_rates:
        for iters in iterations_list:
            theta, _ = gradient_descent(X_train, y_train, learning_rate=lr, iterations=iters)
            y_val_pred = to_dollars_fn(predict(X_val, theta))
            y_val_d = to_dollars_fn(y_val)
            r2 = r2_score(y_val_d, y_val_pred)
            if r2 > best_r2:
                best_r2 = r2
                best_params = {'learning_rate': lr, 'iterations': iters}
                best_theta = theta
    
    return best_theta, best_params, best_r2


# =============================================================================
# 7. MAIN PIPELINE
# =============================================================================

def main():
    print("=" * 70)
    print("House Price Prediction - Multiple Linear Regression")
    print("Ames Housing Dataset | Feature Engineering + Gradient Descent")
    print("=" * 70)
    
    # Load data
    df = load_data('AmesHousing.csv')
    print(f"\nDataset: {len(df)} samples, {len(df.columns)} columns")
    
    # Preprocess (fit encoders on full data for simplicity - in production, fit only on train)
    # For strict no-leakage: we need to split first, then preprocess train, and apply to val/test
    # Split first (stratify not needed for regression)
    from sklearn.model_selection import train_test_split
    train_idx, temp_idx = train_test_split(
        np.arange(len(df)), test_size=0.4, random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=42
    )
    
    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()
    df_test = df.iloc[test_idx].copy()
    
    # Preprocess training data and fit encoders
    X_train, y_train, encoders = preprocess_data(df_train, fit_encoders=None)
    X_val, y_val, _ = preprocess_data(df_val, fit_encoders=encoders)
    X_test, y_test, _ = preprocess_data(df_test, fit_encoders=encoders)
    
    # Convert to numpy
    X_train = X_train.values
    X_val = X_val.values
    X_test = X_test.values
    y_train = y_train.values
    y_val = y_val.values
    y_test = y_test.values
    
    # Scale (fit on train only)
    X_train_s, X_val_s, X_test_s, mean, std = scale_features(X_train, X_val, X_test)
    
    feature_names = [
        'BldgType', 'HouseStyle',
        'LogGrLivArea' if USE_LOG_GRLIVAREA else 'GrLivArea',
        'BedroomAbvGr', 'OverallCond', 'ExterQual',
        ('SqrtTotalBath' if USE_SQRT_TOTALBATH else 'TotalBathrooms'),
        ('LogHouseAge' if USE_LOG_HOUSEAGE else 'HouseAge'),
        'GarageScore', 'KitchenScore'
    ]
    
    # Convert predictions from log($) back to $ when we used log-target
    def to_dollars(y_pred):
        return np.exp(y_pred) if USE_LOG_TARGET else y_pred
    
    print(f"\nPreprocessing: log_target={USE_LOG_TARGET}, log_GrLivArea={USE_LOG_GRLIVAREA}, "
          f"log_HouseAge={USE_LOG_HOUSEAGE}, sqrt_TotalBath={USE_SQRT_TOTALBATH}, winsorize={WINSORIZE_PERCENTILE}")
    print(f"Features after engineering: {feature_names}")
    print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    
    # ---- Baseline: Normal Equation ----
    print("\n" + "-" * 70)
    print("BASELINE MODEL - Normal Equation")
    print("-" * 70)
    
    theta_normal = normal_equation(X_train_s, y_train)
    print("Predictions on Train, Val, Test (metrics in $):")
    evaluate_model(to_dollars(y_train), to_dollars(predict(X_train_s, theta_normal)), "Train")
    evaluate_model(to_dollars(y_val), to_dollars(predict(X_val_s, theta_normal)), "Validation")
    evaluate_model(to_dollars(y_test), to_dollars(predict(X_test_s, theta_normal)), "Test")
    
    # ---- Gradient Descent ----
    print("\n" + "-" * 70)
    print("GRADIENT DESCENT - Hyperparameter Tuning")
    print("-" * 70)
    
    learning_rates = [0.01, 0.1]
    iterations_list = [3000, 8000]
    theta_gd, best_params, best_val_r2 = tune_hyperparameters(
        X_train_s, y_train, X_val_s, y_val, learning_rates, iterations_list, to_dollars_fn=to_dollars
    )
    print(f"Best params: learning_rate={best_params['learning_rate']}, iterations={best_params['iterations']}")
    print(f"Best validation R²: {best_val_r2:.4f}")
    
    # Train final model with best params
    print("\nTraining final model with best hyperparameters...")
    theta_final, cost_history = gradient_descent(
        X_train_s, y_train,
        learning_rate=best_params['learning_rate'],
        iterations=best_params['iterations'],
        verbose=True
    )

    # ---- Save model for web app (model + preprocessor) ----
    try:
        import os
        import joblib
        import tensorflow as tf
        keras = tf.keras
        save_dir = 'saved_models'
        os.makedirs(save_dir, exist_ok=True)
        n_features = X_train_s.shape[1]
        keras_model = keras.Sequential([
            keras.layers.Input(shape=(n_features,)),
            keras.layers.Dense(1, use_bias=True)
        ])
        keras_model.layers[0].set_weights([
            theta_final[1:].reshape(n_features, 1).astype(np.float32),
            np.array([theta_final[0]], dtype=np.float32)
        ])
        model_path = os.path.join(save_dir, 'house_price_model.keras')
        keras_model.save(model_path)
        preprocessor = {
            'encoders': encoders,
            'mean': mean,
            'std': std,
            'use_log_target': USE_LOG_TARGET,
            'use_log_grlivarea': USE_LOG_GRLIVAREA,
            'use_log_houseage': USE_LOG_HOUSEAGE,
            'use_sqrt_totalbath': USE_SQRT_TOTALBATH,
            'winsorize_percentile': WINSORIZE_PERCENTILE,
        }
        preprocessor_path = os.path.join(save_dir, 'preprocessor.joblib')
        joblib.dump(preprocessor, preprocessor_path)
        print(f"\nWeb app assets saved to {save_dir}/:")
        print(f"  - house_price_model.keras")
        print(f"  - preprocessor.joblib")
    except ImportError as e:
        print(f"\nCould not save for web app: {e}")
        print("Install: pip install tensorflow joblib")

    # ---- Final Evaluation ----
    print("\n" + "-" * 70)
    print("FINAL MODEL - Gradient Descent (on Test Set)")
    print("-" * 70)
    
    print("\nGradient Descent Model:")
    evaluate_model(to_dollars(y_train), to_dollars(predict(X_train_s, theta_final)), "Train")
    evaluate_model(to_dollars(y_val), to_dollars(predict(X_val_s, theta_final)), "Validation")
    evaluate_model(to_dollars(y_test), to_dollars(predict(X_test_s, theta_final)), "Test")
    
    print("\nBaseline (Normal Equation) on Test:")
    evaluate_model(to_dollars(y_test), to_dollars(predict(X_test_s, theta_normal)), "Test")
    
    # ---- Model Comparison (Test Set) ----
    y_test_d = to_dollars(y_test)
    pred_normal = to_dollars(predict(X_test_s, theta_normal))
    pred_gd = to_dollars(predict(X_test_s, theta_final))
    
    metrics_normal = compute_all_metrics(y_test_d, pred_normal)
    metrics_gd = compute_all_metrics(y_test_d, pred_gd)
    
    print("\n" + "-" * 70)
    print("MODEL COMPARISON - Test Set")
    print("-" * 70)
    print(f"\n{'Metric':<12} {'Normal Equation':>18} {'Gradient Descent':>18} {'Difference':>14}")
    print("-" * 65)
    for key in ['MSE', 'RMSE', 'MAE']:
        diff = metrics_gd[key] - metrics_normal[key]
        print(f"{key:<12} {metrics_normal[key]:>15,.0f}   {metrics_gd[key]:>15,.0f}   {diff:>+12,.0f}")
    for key in ['R2', 'MAPE', 'Accuracy']:
        diff = metrics_gd[key] - metrics_normal[key]
        if key == 'R2':
            print(f"{key:<12} {metrics_normal[key]:>18.4f} {metrics_gd[key]:>18.4f} {diff:>+14.4f}")
        else:
            print(f"{key:<12} {metrics_normal[key]:>17.2f}% {metrics_gd[key]:>17.2f}% {diff:>+13.2f}%")
    
    # ---- Plots ----
    n_plots = 3 if USE_LOG_TARGET else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 2:
        axes = [axes[0], axes[1]]
    
    # Cost vs Iterations
    axes[0].plot(cost_history, color='#2E86AB', linewidth=2)
    axes[0].set_xlabel('Iterations')
    axes[0].set_ylabel('Cost (MSE/2)')
    axes[0].set_title('Gradient Descent - Cost vs Iterations')
    axes[0].grid(True, alpha=0.3)
    
    # Residual plot in dollars
    y_test_pred = to_dollars(predict(X_test_s, theta_final))
    y_test_d = to_dollars(y_test)
    residuals = y_test_d - y_test_pred
    axes[1].scatter(y_test_pred, residuals, alpha=0.5, color='#E94F37', edgecolors='white', s=20)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted Sale Price ($)')
    axes[1].set_ylabel('Residual ($)')
    axes[1].set_title('Residuals vs Fitted ($)')
    axes[1].grid(True, alpha=0.3)
    
    # Residual plot in log-space (shows reduced heteroscedasticity)
    if USE_LOG_TARGET:
        log_resid = y_test - predict(X_test_s, theta_final)  # residuals in log space
        log_fitted = predict(X_test_s, theta_final)
        axes[2].scatter(log_fitted, log_resid, alpha=0.5, color='#2E86AB', edgecolors='white', s=20)
        axes[2].axhline(y=0, color='black', linestyle='--', linewidth=2)
        axes[2].set_xlabel('Fitted log(SalePrice)')
        axes[2].set_ylabel('Residual (log space)')
        axes[2].set_title('Residuals vs Fitted (log) - Homoscedastic')
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ml_pipeline_plots.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nPlots saved to: ml_pipeline_plots.png")
    # Save metrics and plots for web app
    try:
        import json
        import shutil
        save_dir = 'saved_models'
        os.makedirs(save_dir, exist_ok=True)
        json.dump({
            'test': {k: float(v) for k, v in metrics_gd.items()},
            'model_info': {'algorithm': 'Gradient Descent', 'features': 10}
        }, open(os.path.join(save_dir, 'metrics.json'), 'w'), indent=2)
        plots_dir = os.path.join('static', 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        for f in ['ml_pipeline_plots.png', 'actual_vs_predicted.png']:
            if os.path.exists(f):
                shutil.copy(f, os.path.join(plots_dir, f))
        print(f"Metrics and plots saved for web app.")
    except Exception as e:
        print(f"Web app metrics/plots save skipped: {e}")
    
    # ---- Model Interpretation ----
    print("\n" + "-" * 70)
    print("MODEL INTERPRETATION")
    print("-" * 70)
    
    theta = theta_final
    print("\nRegression Equation:")
    if USE_LOG_TARGET:
        print("  log(SalePrice) = b0 + b1*BldgType + ... ; predictions converted to $ via exp().")
    else:
        print("  SalePrice = b0 + b1*BldgType + b2*HouseStyle + ... + bn*KitchenScore")
    print(f"\n  Intercept (b0): {theta[0]:.4f}" + (" (in log-$)" if USE_LOG_TARGET else f" (${theta[0]:,.2f})"))
    print("\n  Learned Coefficients:")
    for i, name in enumerate(feature_names):
        print(f"    {name} (b{i+1}): {theta[i+1]:.2f}")
    
    # Feature importance (absolute coefficient magnitude - on scaled features)
    coef_abs = np.abs(theta[1:])
    importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': theta[1:],
        'Abs_Importance': coef_abs
    }).sort_values('Abs_Importance', ascending=False)
    
    print("\n  Feature Importance (by |coefficient|):")
    for _, row in importance.iterrows():
        direction = "(+)" if row['Coefficient'] > 0 else "(-)"
        print(f"    {row['Feature']}: {row['Coefficient']:+.2f} {direction}")
    
    print("\n" + "=" * 70)
    print("Pipeline complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
