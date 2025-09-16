from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from flask_cors import CORS
import os
import traceback

app = Flask(__name__)
CORS(app, origins=["*"], allow_headers=["Content-Type"], methods=["GET", "POST", "OPTIONS"])

# Model and feature configs for each tab
TAB_CONFIGS = {
    'materials': {
        'model_file': 'materials_model.joblib',
        'features': ['Ore Input (tons)', 'Ore Grade (%)', 'Recycled Material Input (tons)', 'Contamination Level (%)'],
        'target': 'Contamination Level (%)',
        'csv': 'Materials.csv',
    },
    'energy': {
        'model_file': 'energy_model.joblib',
        'features': ['Electricity (MWh/ton)', 'Natural Gas (m³/ton)', 'Fuel Oil (liters/ton)', 'Coal (tons/ton product)', 'Renewable Energy Share (%)', 'Smelting Temperature (°C)', 'Holding Time (hours)', 'Heat Recovery Efficiency (%)'],
        'target': 'Electricity (MWh/ton)',
        'csv': 'Energy.csv',
    },
    'transport': {
        'model_file': 'transport_model.joblib',
        'features': ['Ore Transport Distance (km)', 'Fuel Efficiency (l/100km/ton)', 'Average Distribution Distance (km)', 'Packaging Material (kg/ton)', 'Vehicle Load Factor (%)'],
        'target': 'Fuel Efficiency (l/100km/ton)',
        'csv': 'Transport.csv',
    },
    'emissions': {
        'model_file': 'emissions_model.joblib',
        'features': ['CO₂ Direct (kg/ton)', 'SO₂ (kg/ton)', 'NOₓ (kg/ton)', 'Particulates (kg/ton)'],
        'target': 'CO₂ Direct (kg/ton)',
        'csv': 'Emissions.csv',
    },
    'endoflife': {
        'model_file': 'endoflife_model.joblib',
        'features': ['Average Product Lifespan (years)', 'Collection Rate (%)', 'Recycling Rate (%)', 'Recovery Efficiency (%)', 'Direct Reuse Potential (%)', 'Remanufacturing Rate (%)', 'Downcycling Rate (%)', 'Water Consumption (m³/ton)', 'Wastewater Discharge (m³/ton)', 'Solid Waste (kg/ton)', 'Hazardous Waste (kg/ton)'],
        'target': 'Recycling Rate (%)',
        'csv': 'End_of_life.csv',
    },
}

# Global storage for models and data
MODELS = {}
IMPUTERS = {}
DATA_CACHE = {}

def load_and_prepare_data(tab):
    """Load CSV data and prepare it for training/prediction"""
    config = TAB_CONFIGS[tab]
    csv_file = config['csv']
    
    if not os.path.exists(csv_file):
        print(f"Warning: {csv_file} not found")
        return None
    
    try:
        df = pd.read_csv(csv_file)
        print(f"Loaded {csv_file}: {df.shape}")
        
        # Handle categorical columns like Transport Mode, Scrap Quality Grade
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            le = LabelEncoder()
            for col in categorical_cols:
                if col in df.columns:
                    df[col] = df[col].fillna('Unknown')
                    df[col] = le.fit_transform(df[col].astype(str))
        
        return df
    except Exception as e:
        print(f"Error loading {csv_file}: {e}")
        return None

def train_model(tab):
    """Train a model for the specific tab"""
    config = TAB_CONFIGS[tab]
    df = load_and_prepare_data(tab)
    
    if df is None:
        return None, None
    
    try:
        # Get available features (some might not exist in your CSV)
        available_features = [f for f in config['features'] if f in df.columns]
        if len(available_features) == 0:
            print(f"No matching features found for {tab}")
            return None, None
        
        # Use available features
        X = df[available_features]
        
        # Handle target
        target_col = config['target']
        if target_col not in df.columns:
            # Use first available numeric column as target
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                target_col = numeric_cols[0]
            else:
                print(f"No suitable target column for {tab}")
                return None, None
        
        y = df[target_col]
        
        # Remove rows with missing target values
        mask = ~y.isna()
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            print(f"No valid data for {tab}")
            return None, None
        
        # Create and fit imputer for missing values
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=10)
        model.fit(X_imputed, y)
        
        # Store feature names for later use
        model.feature_names_ = available_features
        
        print(f"Trained {tab} model with {len(available_features)} features")
        return model, imputer
        
    except Exception as e:
        print(f"Error training {tab} model: {e}")
        traceback.print_exc()
        return None, None

def initialize_models():
    """Initialize all models on startup"""
    print("Initializing models...")
    for tab in TAB_CONFIGS.keys():
        model, imputer = train_model(tab)
        MODELS[tab] = model
        IMPUTERS[tab] = imputer
        
        # Cache data for statistics
        df = load_and_prepare_data(tab)
        if df is not None:
            DATA_CACHE[tab] = df

def get_summary_stats(tab):
    """Get summary statistics for a tab"""
    if tab not in DATA_CACHE:
        return {}
    
    try:
        df = DATA_CACHE[tab]
        config = TAB_CONFIGS[tab]
        available_features = [f for f in config['features'] if f in df.columns]
        
        if len(available_features) == 0:
            return {}
        
        stats_df = df[available_features].describe()
        summary = {}
        
        for feat in available_features:
            if feat in stats_df.columns:
                summary[feat] = {
                    'mean': float(stats_df.loc['mean', feat]) if 'mean' in stats_df.index else 0,
                    'std': float(stats_df.loc['std', feat]) if 'std' in stats_df.index else 0,
                    'min': float(stats_df.loc['min', feat]) if 'min' in stats_df.index else 0,
                    'max': float(stats_df.loc['max', feat]) if 'max' in stats_df.index else 0,
                }
        
        return summary
    except Exception as e:
        print(f"Summary stats error for {tab}: {e}")
        return {}

def get_feature_importance(model):
    """Get feature importance from model"""
    try:
        if hasattr(model, 'feature_importances_') and hasattr(model, 'feature_names_'):
            importance_dict = {}
            for i, importance in enumerate(model.feature_importances_):
                if i < len(model.feature_names_):
                    importance_dict[model.feature_names_[i]] = float(importance)
            return importance_dict
    except Exception as e:
        print(f"Feature importance error: {e}")
    return {}

def make_prediction(tab, input_data):
    """Make prediction for a specific tab"""
    try:
        model = MODELS.get(tab)
        imputer = IMPUTERS.get(tab)
        config = TAB_CONFIGS[tab]
        
        if model is None or imputer is None:
            print(f"Model or imputer not available for {tab}")
            return create_demo_response(tab)
        
        # Get available features that the model was trained on
        available_features = getattr(model, 'feature_names_', config['features'])
        
        # Create DataFrame from input data
        input_dict = {}
        for feature in available_features:
            if feature in input_data:
                value = input_data[feature]
                # Handle string inputs that should be numeric
                if isinstance(value, str):
                    if feature == 'Transport Mode':
                        # Map transport modes to numbers
                        mode_map = {'Road': 0, 'Rail': 1, 'Sea': 2}
                        value = mode_map.get(value, 0)
                    elif feature == 'Scrap Quality Grade':
                        # Map quality grades to numbers
                        quality_map = {'High': 2, 'Medium': 1, 'Low': 0}
                        value = quality_map.get(value, 1)
                    else:
                        try:
                            value = float(value)
                        except:
                            value = 0
                input_dict[feature] = value
            else:
                # Use default values for missing features
                input_dict[feature] = 0
        
        # Create DataFrame and make prediction
        df = pd.DataFrame([input_dict])
        X_imputed = imputer.transform(df[available_features])
        prediction = model.predict(X_imputed)[0]
        
        # Generate chart data based on prediction
        base_val = float(prediction)
        chart_data = [
            base_val * 0.8,
            base_val * 0.9, 
            base_val,
            base_val * 1.1
        ]
        
        # Get additional analytics
        summary_stats = get_summary_stats(tab)
        feature_importance = get_feature_importance(model)
        
        # Generate solution based on tab type
        solutions = {
            'materials': f'Optimize material input. Predicted contamination: {prediction:.2f}%. Consider improving scrap quality.',
            'energy': f'Energy consumption predicted: {prediction:.2f} MWh/ton. Increase renewable energy share.',
            'transport': f'Fuel efficiency predicted: {prediction:.2f} l/100km/ton. Optimize routes and load factors.',
            'emissions': f'CO2 emissions predicted: {prediction:.2f} kg/ton. Implement emission reduction strategies.',
            'endoflife': f'Recycling rate predicted: {prediction:.2f}%. Improve collection and processing systems.'
        }
        
        return {
            'prediction': f"{prediction:.2f}",
            'chart_data': chart_data,
            'solution': solutions.get(tab, f'Predicted value: {prediction:.2f}'),
            'summary_stats': summary_stats,
            'feature_importance': feature_importance
        }
        
    except Exception as e:
        print(f"Prediction error for {tab}: {e}")
        traceback.print_exc()
        return create_demo_response(tab)

def create_demo_response(tab):
    """Create a demo response when real prediction fails"""
    demo_values = {
        'materials': 3.2,
        'energy': 15.8,
        'transport': 4.1,
        'emissions': 850.5,
        'endoflife': 87.3
    }
    
    base_val = demo_values.get(tab, 10.0)
    return {
        'prediction': f"{base_val:.1f}",
        'chart_data': [base_val * 0.8, base_val * 0.9, base_val, base_val * 1.1],
        'solution': f'Demo prediction: {base_val:.1f}. This is sample data for testing.',
        'summary_stats': {},
        'feature_importance': {}
    }

# Prediction endpoints
@app.route('/predict_materials', methods=['POST'])
def predict_materials():
    data = request.json
    return jsonify(make_prediction('materials', data))

@app.route('/predict_energy', methods=['POST'])
def predict_energy():
    data = request.json
    return jsonify(make_prediction('energy', data))

@app.route('/predict_transport', methods=['POST'])
def predict_transport():
    data = request.json
    return jsonify(make_prediction('transport', data))

@app.route('/predict_emissions', methods=['POST'])
def predict_emissions():
    data = request.json
    return jsonify(make_prediction('emissions', data))

@app.route('/predict_endoflife', methods=['POST'])
def predict_endoflife():
    data = request.json
    return jsonify(make_prediction('endoflife', data))

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'models_loaded': list(MODELS.keys()),
        'models_available': [tab for tab, model in MODELS.items() if model is not None]
    })

if __name__ == '__main__':
    initialize_models()
    print("Flask server starting on port 5000...")
    app.run(port=5000, debug=True)