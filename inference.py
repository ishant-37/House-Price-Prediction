"""
House Price Prediction - Inference for Web App
Loads saved model + preprocessor, takes raw user input, returns predicted price ($).
"""

import numpy as np
import pandas as pd
import os

# Expected input schema for web form
INPUT_SCHEMA = {
    'BldgType': {
        'type': 'select',
        'options': ['1Fam', 'TwnhsE', 'Twnhs', 'Duplex', '2fmCon'],
        'label': 'Building Type',
    },
    'GrLivArea': {'type': 'number', 'min': 334, 'max': 5642, 'label': 'Above Ground Living Area (sq ft)'},
    'BedroomAbvGr': {'type': 'number', 'min': 0, 'max': 8, 'label': 'Bedrooms Above Grade'},
    'FullBath': {'type': 'number', 'min': 0, 'max': 4, 'label': 'Full Bathrooms'},
    'HalfBath': {'type': 'number', 'min': 0, 'max': 2, 'label': 'Half Bathrooms'},
    'OverallCond': {'type': 'number', 'min': 1, 'max': 9, 'label': 'Overall Condition (1-9)'},
    'YearBuilt': {'type': 'number', 'min': 1872, 'max': 2010, 'label': 'Year Built'},
    'HouseStyle': {
        'type': 'select',
        'options': ['1Story', '2Story', '1.5Fin', '1.5Unf', 'SFoyer', 'SLvl', '2.5Unf', '2.5Fin'],
        'label': 'House Style',
    },
    'ExterQual': {
        'type': 'select',
        'options': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
        'label': 'Exterior Quality',
    },
    'KitchenAbvGr': {'type': 'number', 'min': 0, 'max': 3, 'label': 'Kitchens Above Grade'},
    'KitchenQual': {
        'type': 'select',
        'options': ['Po', 'Fa', 'TA', 'Gd', 'Ex'],
        'label': 'Kitchen Quality',
    },
    'GarageCars': {'type': 'number', 'min': 0, 'max': 4, 'label': 'Garage Cars', 'step': 0.5},
    'GarageQual': {
        'type': 'select',
        'options': ['Po', 'Fa', 'TA', 'Gd', 'Ex', ''],
        'label': 'Garage Quality (blank if no garage)',
    },
}

# Default values for missing inputs
DEFAULT_INPUT = {
    'BldgType': '1Fam',
    'GrLivArea': 1500,
    'BedroomAbvGr': 3,
    'FullBath': 2,
    'HalfBath': 0,
    'OverallCond': 5,
    'YearBuilt': 2000,
    'HouseStyle': '2Story',
    'ExterQual': 'TA',
    'KitchenAbvGr': 1,
    'KitchenQual': 'TA',
    'GarageCars': 2,
    'GarageQual': 'TA',
}


def _transform_raw_input(raw: dict, preprocessor: dict) -> np.ndarray:
    """Convert raw user input to scaled feature array for model prediction."""
    enc = preprocessor['encoders']
    mean = preprocessor['mean']
    std = preprocessor['std']
    use_log_grlivarea = preprocessor.get('use_log_grlivarea', True)
    use_log_houseage = preprocessor.get('use_log_houseage', True)
    use_sqrt_totalbath = preprocessor.get('use_sqrt_totalbath', False)
    winsorize = preprocessor.get('winsorize_percentile')
    qual_order = ['Po', 'Fa', 'TA', 'Gd', 'Ex']
    qual_map = {v: i + 1 for i, v in enumerate(qual_order)}

    # Fill missing with defaults
    for k, v in DEFAULT_INPUT.items():
        if k not in raw or raw[k] is None or raw[k] == '':
            raw[k] = v
    if raw.get('GarageQual') in ('', None) and float(raw.get('GarageCars', 0) or 0) == 0:
        raw['GarageQual'] = ''  # No garage

    df = pd.DataFrame([raw])

    # Fill numerical
    for col in ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 'OverallCond', 'YearBuilt', 'KitchenAbvGr', 'GarageCars']:
        val = df[col].iloc[0]
        if pd.isna(val):
            df[col] = enc.get(f'median_{col}', df[col].median())
        else:
            df[col] = float(val)

    # Fill categorical
    for col in ['BldgType', 'HouseStyle', 'ExterQual', 'KitchenQual', 'GarageQual']:
        if pd.isna(df[col].iloc[0]) or df[col].iloc[0] == '':
            df[col] = enc.get(f'mode_{col}', 'TA')

    # Derived features
    df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']
    CURRENT_YEAR = 2026
    df['HouseAge'] = CURRENT_YEAR - df['YearBuilt']

    # Winsorization
    if winsorize:
        for col, key in [('GrLivArea', 'win_GrLivArea')]:
            if key in enc:
                lo, hi = enc[key]
                df[col] = df[col].clip(lower=lo, upper=hi)

    # Transforms
    if use_log_grlivarea:
        df['GrLivArea_lin'] = np.log1p(df['GrLivArea'])
    else:
        df['GrLivArea_lin'] = df['GrLivArea']
    if use_log_houseage:
        df['HouseAge_lin'] = np.log1p(df['HouseAge'].clip(lower=0))
    else:
        df['HouseAge_lin'] = df['HouseAge']
    if use_sqrt_totalbath:
        df['TotalBathrooms_lin'] = np.sqrt(df['TotalBathrooms'])
    else:
        df['TotalBathrooms_lin'] = df['TotalBathrooms']

    # Ordinal encode
    for col, enc_col in [('ExterQual', 'ExterQual_enc'), ('KitchenQual', 'KitchenQual_enc')]:
        val = str(df[col].iloc[0]).strip()
        df[enc_col] = qual_map.get(val, 3)
    gq_val = str(df['GarageQual'].iloc[0]).strip()
    df['GarageQual_enc'] = 0 if gq_val == '' else qual_map.get(gq_val, 3)

    df['GarageScore'] = df['GarageCars'].fillna(0) * df['GarageQual_enc']
    df['KitchenScore'] = df['KitchenAbvGr'] * df['KitchenQual_enc']

    # Label encode
    for col in ['BldgType', 'HouseStyle']:
        le = enc.get(f'le_{col}')
        if le is not None:
            val = str(df[col].iloc[0])
            df[f'{col}_enc'] = le.transform([val])[0] if val in le.classes_ else 0
        else:
            df[f'{col}_enc'] = 0

    feature_cols = [
        'BldgType_enc', 'HouseStyle_enc', 'GrLivArea_lin', 'BedroomAbvGr', 'OverallCond',
        'ExterQual_enc', 'TotalBathrooms_lin', 'HouseAge_lin', 'GarageScore', 'KitchenScore'
    ]
    X = df[feature_cols].astype(float).values
    X_scaled = (X - mean) / std
    return X_scaled.astype(np.float32)


def load_model(model_dir='saved_models'):
    """Load Keras model and preprocessor. Returns (model, preprocessor) or (None, None) if not found."""
    try:
        import joblib
        from tensorflow import keras
        model_path = os.path.join(model_dir, 'house_price_model.keras')
        preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            return None, None
        model = keras.models.load_model(model_path)
        preprocessor = joblib.load(preprocessor_path)
        return model, preprocessor
    except Exception:
        return None, None


def predict_price(features: dict, model=None, preprocessor=None, model_dir='saved_models') -> float:
    """
    Predict house price from raw feature dict.
    features: dict with keys BldgType, GrLivArea, BedroomAbvGr, FullBath, HalfBath,
              OverallCond, YearBuilt, HouseStyle, ExterQual, KitchenAbvGr, KitchenQual,
              GarageCars, GarageQual
    Returns: predicted price in dollars (float)
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_model(model_dir)
    if model is None:
        raise FileNotFoundError("Model not found. Run house_price_regression.py first to train and save.")
    X = _transform_raw_input(dict(features), preprocessor)
    pred = model.predict(X, verbose=0)[0][0]
    if preprocessor.get('use_log_target', True):
        return float(np.exp(pred))
    return float(pred)


if __name__ == '__main__':
    # Test
    model, preprocessor = load_model()
    if model is None:
        print("Run house_price_regression.py first to train and save the model.")
    else:
        test_input = {
            'BldgType': '1Fam',
            'GrLivArea': 1656,
            'BedroomAbvGr': 3,
            'FullBath': 1,
            'HalfBath': 0,
            'OverallCond': 5,
            'YearBuilt': 1960,
            'HouseStyle': '1Story',
            'ExterQual': 'TA',
            'KitchenAbvGr': 1,
            'KitchenQual': 'TA',
            'GarageCars': 2.0,
            'GarageQual': 'TA',
        }
        price = predict_price(test_input, model, preprocessor)
        print(f"Predicted price: ${price:,.0f}")
