import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Tab configurations matching your app.py
TAB_CONFIGS = {
    'materials': {
        'csv': 'Materials.csv',
        'features': ['Ore Input (tons)', 'Ore Grade (%)', 'Recycled Material Input (tons)', 'Contamination Level (%)'],
        'target': 'Contamination Level (%)',
        'model_file': 'materials_model.joblib'
    },
    'energy': {
        'csv': 'Energy.csv', 
        'features': ['Electricity (MWh/ton)', 'Natural Gas (m³/ton)', 'Fuel Oil (liters/ton)', 'Coal (tons/ton product)', 'Renewable Energy Share (%)', 'Smelting Temperature (°C)', 'Holding Time (hours)', 'Heat Recovery Efficiency (%)'],
        'target': 'Electricity (MWh/ton)',
        'model_file': 'energy_model.joblib'
    },
    'transport': {
        'csv': 'Transport.csv',
        'features': ['Ore Transport Distance (km)', 'Fuel Efficiency (l/100km/ton)', 'Average Distribution Distance (km)', 'Packaging Material (kg/ton)', 'Vehicle Load Factor (%)'],
        'target': 'Fuel Efficiency (l/100km/ton)',
        'model_file': 'transport_model.joblib'
    },
    'emissions': {
        'csv': 'Emissions.csv',
        'features': ['CO₂ Direct (kg/ton)', 'SO₂ (kg/ton)', 'NO₂ (kg/ton)', 'Particulates (kg/ton)'],
        'target': 'CO₂ Direct (kg/ton)',
        'model_file': 'emissions_model.joblib'
    },
    'endoflife': {
        'csv': 'End_of_life.csv',
        'features': ['Average Product Lifespan (years)', 'Collection Rate (%)', 'Recycling Rate (%)', 'Recovery Efficiency (%)', 'Direct Reuse Potential (%)', 'Remanufacturing Rate (%)', 'Downcycling Rate (%)', 'Water Consumption (m³/ton)', 'Wastewater Discharge (m³/ton)', 'Solid Waste (kg/ton)', 'Hazardous Waste (kg/ton)'],
        'target': 'Recycling Rate (%)',
        'model_file': 'endoflife_model.joblib'
    }
}

def load_and_clean_data(csv_file):
    """Load and clean CSV data"""
    if not os.path.exists(csv_file):
        print(f"Warning: {csv_file} not found. Creating sample data...")
        return create_sample_data(csv_file)
    
    try:
        df = pd.read_csv(csv_file)
        print(f"Loaded {csv_file}: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Handle categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"Found categorical columns: {list(categorical_cols)}")
            le = LabelEncoder()
            for col in categorical_cols:
                if col in df.columns:
                    df[col] = df[col].fillna('Unknown')
                    df[col] = le.fit_transform(df[col].astype(str))
                    print(f"Encoded {col}")
        
        # Handle missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        return df
        
    except Exception as e:
        print(f"Error loading {csv_file}: {e}")
        return create_sample_data(csv_file)

def create_sample_data(csv_file):
    """Create sample data when CSV file is missing"""
    print(f"Creating sample data for {csv_file}")
    
    # Generate sample data based on the file type
    if 'Materials' in csv_file:
        data = {
            'Ore Input (tons)': np.random.normal(1000, 200, 100),
            'Ore Grade (%)': np.random.normal(2.5, 0.5, 100),
            'Recycled Material Input (tons)': np.random.normal(200, 50, 100),
            'Contamination Level (%)': np.random.normal(5, 2, 100)
        }
    elif 'Energy' in csv_file:
        data = {
            'Electricity (MWh/ton)': np.random.normal(15, 3, 100),
            'Natural Gas (m³/ton)': np.random.normal(500, 100, 100),
            'Fuel Oil (liters/ton)': np.random.normal(50, 10, 100),
            'Coal (tons/ton product)': np.random.normal(0.3, 0.1, 100),
            'Renewable Energy Share (%)': np.random.normal(25, 10, 100),
            'Smelting Temperature (°C)': np.random.normal(1200, 100, 100),
            'Holding Time (hours)': np.random.normal(4, 1, 100),
            'Heat Recovery Efficiency (%)': np.random.normal(70, 10, 100)
        }
    elif 'Transport' in csv_file:
        data = {
            'Ore Transport Distance (km)': np.random.normal(500, 200, 100),
            'Fuel Efficiency (l/100km/ton)': np.random.normal(3.5, 1, 100),
            'Average Distribution Distance (km)': np.random.normal(300, 100, 100),
            'Packaging Material (kg/ton)': np.random.normal(25, 5, 100),
            'Vehicle Load Factor (%)': np.random.normal(85, 10, 100)
        }
    elif 'Emissions' in csv_file:
        data = {
            'CO₂ Direct (kg/ton)': np.random.normal(1200, 300, 100),
            'SO₂ (kg/ton)': np.random.normal(5.2, 1.5, 100),
            'NO₂ (kg/ton)': np.random.normal(2.1, 0.5, 100),
            'Particulates (kg/ton)': np.random.normal(0.8, 0.2, 100)
        }
    else:  # End_of_life
        data = {
            'Average Product Lifespan (years)': np.random.normal(25, 5, 100),
            'Collection Rate (%)': np.random.normal(85, 10, 100),
            'Recycling Rate (%)': np.random.normal(90, 5, 100),
            'Recovery Efficiency (%)': np.random.normal(95, 3, 100),
            'Direct Reuse Potential (%)': np.random.normal(15, 5, 100),
            'Remanufacturing Rate (%)': np.random.normal(10, 3, 100),
            'Downcycling Rate (%)': np.random.normal(20, 5, 100),
            'Water Consumption (m³/ton)': np.random.normal(15, 3, 100),
            'Wastewater Discharge (m³/ton)': np.random.normal(12, 2, 100),
            'Solid Waste (kg/ton)': np.random.normal(150, 30, 100),
            'Hazardous Waste (kg/ton)': np.random.normal(5, 1, 100)
        }
    
    df = pd.DataFrame(data)
    df.to_csv(csv_file, index=False)
    print(f"Sample data saved to {csv_file}")
    return df

def train_single_model(tab):
    """Train a model for a specific tab"""
    config = TAB_CONFIGS[tab]
    print(f"\n=== Training {tab} model ===")
    
    # Load data
    df = load_and_clean_data(config['csv'])
    if df is None or len(df) == 0:
        print(f"No data available for {tab}")
        return False
    
    # Get available features
    available_features = [f for f in config['features'] if f in df.columns]
    if len(available_features) == 0:
        print(f"No matching features found for {tab}")
        print(f"Expected: {config['features']}")
        print(f"Available: {list(df.columns)}")
        return False
    
    print(f"Using features: {available_features}")
    
    # Prepare features and target
    X = df[available_features]
    
    # Handle target column
    target_col = config['target']
    if target_col not in df.columns:
        # Use first available numeric column as target
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        available_targets = [col for col in numeric_cols if col not in available_features]
        if len(available_targets) > 0:
            target_col = available_targets[0]
            print(f"Target '{config['target']}' not found, using '{target_col}' instead")
        else:
            print(f"No suitable target column found for {tab}")
            return False
    
    y = df[target_col]
    
    # Remove rows with missing target values
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    
    if len(X) < 10:
        print(f"Insufficient data for {tab} (only {len(X)} rows)")
        return False
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    model.fit(X_train_imputed, y_train)
    
    # Store feature names in the model
    model.feature_names_ = available_features
    
    # Evaluate model
    train_pred = model.predict(X_train_imputed)
    test_pred = model.predict(X_test_imputed)
    
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Testing R²: {test_r2:.4f}")
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = dict(zip(available_features, model.feature_importances_))
        print("Feature Importance:")
        for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {feature}: {importance:.4f}")
    
    # Save model
    model_data = {
        'model': model,
        'imputer': imputer,
        'feature_names': available_features,
        'target_name': target_col,
        'train_r2': train_r2,
        'test_r2': test_r2
    }
    
    joblib.dump(model_data, config['model_file'])
    print(f"Model saved to {config['model_file']}")
    
    return True

def train_all_models():
    """Train all models"""
    print("Starting comprehensive model training...")
    
    success_count = 0
    total_count = len(TAB_CONFIGS)
    
    for tab in TAB_CONFIGS.keys():
        try:
            success = train_single_model(tab)
            if success:
                success_count += 1
        except Exception as e:
            print(f"Error training {tab} model: {e}")
    
    print(f"\n=== Training Summary ===")
    print(f"Successfully trained: {success_count}/{total_count} models")
    
    if success_count > 0:
        print("\nModels are ready! You can now start the Flask server.")
    else:
        print("\nNo models were successfully trained. Check your CSV files and data.")

if __name__ == "__main__":
    train_all_models()