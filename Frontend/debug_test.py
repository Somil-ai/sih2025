import requests
import json
import os
import pandas as pd

def test_server_connection():
    """Test if Flask server is running"""
    try:
        response = requests.get('http://localhost:5000/health', timeout=5)
        print("✅ Server is running")
        print(f"Response: {response.json()}")
        return True
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running. Start it with: python app.py")
        return False
    except Exception as e:
        print(f"❌ Server connection error: {e}")
        return False

def test_prediction_endpoint(endpoint, test_data):
    """Test a specific prediction endpoint"""
    try:
        response = requests.post(f'http://localhost:5000/{endpoint}', 
                               json=test_data, 
                               headers={'Content-Type': 'application/json'},
                               timeout=10)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ {endpoint} working")
            print(f"   Prediction: {result.get('prediction', 'N/A')}")
            print(f"   Has real data: {'Demo' not in str(result.get('solution', ''))}")
            return result
        else:
            print(f"❌ {endpoint} failed with status {response.status_code}")
            print(f"   Response: {response.text}")
            return None
    except Exception as e:
        print(f"❌ {endpoint} error: {e}")
        return None

def check_files():
    """Check if required files exist"""
    required_files = [
        'Materials.csv', 'Energy.csv', 'Transport.csv', 
        'Emissions.csv', 'End_of_life.csv'
    ]
    
    print("📁 Checking required files:")
    for file in required_files:
        if os.path.exists(file):
            try:
                df = pd.read_csv(file)
                print(f"✅ {file} - {df.shape[0]} rows, {df.shape[1]} columns")
                print(f"   Columns: {list(df.columns)[:5]}{'...' if len(df.columns) > 5 else ''}")
            except Exception as e:
                print(f"⚠️  {file} exists but can't read: {e}")
        else:
            print(f"❌ {file} missing")

def check_model_files():
    """Check if model files exist"""
    model_files = [
        'materials_model.joblib', 'energy_model.joblib', 
        'transport_model.joblib', 'emissions_model.joblib', 
        'endoflife_model.joblib'
    ]
    
    print("🤖 Checking model files:")
    for file in model_files:
        if os.path.exists(file):
            print(f"✅ {file} exists")
        else:
            print(f"❌ {file} missing - run train_models.py")

def run_full_diagnosis():
    """Run complete diagnostic"""
    print("🔍 ECO TRACK LCA Analysis - Full Diagnosis\n")
    
    # Check files
    check_files()
    print()
    
    # Check model files
    check_model_files()
    print()
    
    # Test server
    if not test_server_connection():
        return
    print()
    
    # Test each endpoint
    test_cases = {
        'predict_materials': {
            'Ore Input (tons)': 1000,
            'Ore Grade (%)': 2.5,
            'Recycled Material Input (tons)': 200,
            'Contamination Level (%)': 5
        },
        'predict_energy': {
            'Electricity (MWh/ton)': 15.2,
            'Natural Gas (m³/ton)': 500,
            'Fuel Oil (liters/ton)': 50,
            'Coal (tons/ton product)': 0.3,
            'Renewable Energy Share (%)': 25,
            'Smelting Temperature (°C)': 1200,
            'Holding Time (hours)': 4,
            'Heat Recovery Efficiency (%)': 70
        },
        'predict_transport': {
            'Ore Transport Distance (km)': 500,
            'Fuel Efficiency (l/100km/ton)': 3.5,
            'Average Distribution Distance (km)': 300,
            'Packaging Material (kg/ton)': 25,
            'Vehicle Load Factor (%)': 85
        },
        'predict_emissions': {
            'CO₂ Direct (kg/ton)': 1200,
            'SO₂ (kg/ton)': 5.2,
            'NO₂ (kg/ton)': 2.1,
            'Particulates (kg/ton)': 0.8
        },
        'predict_endoflife': {
            'Average Product Lifespan (years)': 25,
            'Collection Rate (%)': 85,
            'Recycling Rate (%)': 90,
            'Recovery Efficiency (%)': 95,
            'Water Consumption (m³/ton)': 15,
            'Solid Waste (kg/ton)': 150
        }
    }
    
    print("🧪 Testing prediction endpoints:")
    working_endpoints = 0
    for endpoint, test_data in test_cases.items():
        result = test_prediction_endpoint(endpoint, test_data)
        if result and 'Demo' not in str(result.get('solution', '')):
            working_endpoints += 1
        print()
    
    print(f"📊 Summary: {working_endpoints}/{len(test_cases)} endpoints returning real predictions")
    
    if working_endpoints == 0:
        print("\n🛠️  Troubleshooting Steps:")
        print("1. Make sure you have CSV files with actual data")
        print("2. Run: python train_models.py")
        print("3. Check server console for error messages")
        print("4. Verify column names match exactly (including special characters)")
    
    return working_endpoints > 0

if __name__ == "__main__":
    success = run_full_diagnosis()
    if success:
        print("\n🎉 System appears to be working correctly!")
    else:
        print("\n❗ Issues detected. Follow troubleshooting steps above.")