from flask import Flask, request, jsonify, render_template, send_file
import joblib
import pandas as pd
import numpy as np
import io

app = Flask(__name__)

# Helper to load models gracefully
def load_artifacts():
    try:
        model = joblib.load('model.joblib')
        amt_scaler = joblib.load('amount_scaler.joblib')
        time_scaler = joblib.load('time_scaler.joblib')
        columns = joblib.load('columns.joblib')
        importance = joblib.load('feature_importance.joblib')
        return model, amt_scaler, time_scaler, columns, importance
    except:
        return None, None, None, None, None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    model, amt_scaler, time_scaler, columns, _ = load_artifacts()
    if not model:
        return jsonify({'status': 'error', 'message': 'Model not trained yet.'})
        
    try:
        data = request.json
        input_data = {}
        for col in columns:
            if col == 'scaled_amount':
                raw_amt = float(data.get('Amount', 0))
                input_data[col] = amt_scaler.transform([[raw_amt]])[0][0]
            elif col == 'scaled_time':
                raw_time = float(data.get('Time', 0))
                input_data[col] = time_scaler.transform([[raw_time]])[0][0]
            else:
                input_data[col] = float(data.get(col, 0))
        
        input_df = pd.DataFrame([input_data])[columns]
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    model, amt_scaler, time_scaler, columns, _ = load_artifacts()
    if not model:
        return jsonify({'status': 'error', 'message': 'Model not trained.'})
        
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file uploaded'})
    
    file = request.files['file']
    df = pd.read_csv(file)
    
    # Process features
    process_df = df.copy()
    process_df['scaled_amount'] = amt_scaler.transform(df['Amount'].values.reshape(-1,1))
    process_df['scaled_time'] = time_scaler.transform(df['Time'].values.reshape(-1,1))
    
    # Prepare for prediction
    X = process_df[columns]
    df['Fraud_Prediction'] = model.predict(X)
    df['Fraud_Probability'] = model.predict_proba(X)[:, 1]
    
    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    return send_file(output, mimetype='text/csv', as_attachment=True, download_name='predictions.csv')

@app.route('/feature-importance')
def get_importance():
    _, _, _, _, importance = load_artifacts()
    if not importance:
        return jsonify({})
    return jsonify(importance)

@app.route('/sample', methods=['GET'])
def get_sample():
    try:
        # Instead of reading the entire 150MB file, we read a random chunk or just the first N rows
        # For better randomness, we could seek to a random spot, but a simple nrows is much faster
        df = pd.read_csv('c:/fraud-detection/creditcard.csv', nrows=500)
        sample = df.sample(1).to_dict(orient='records')[0]
        return jsonify(sample)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
