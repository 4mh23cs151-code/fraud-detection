# Sentinel AI | Advanced Fraud Analytics

Sentinel AI is an intelligence-driven financial fraud protection system that leverages machine learning to identify and prevent suspicious transactions in real-time.

## Features

- **Real-time Prediction**: Analyze individual transactions for potential fraud markers.
- **Batch Processing**: Upload CSV files for high-volume fraud validation.
- **AI Decision Drivers**: Visualize the key features contributing to the model's decisions.
- **Modern Dashboard**: High-performance UI built with dark mode and glassmorphism.

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, Vanilla CSS, JavaScript
- **ML Engine**: Scikit-learn (Random Forest with SMOTE)
- **Visualization**: Chart.js

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/[your-username]/sentinel-ai.git
   cd sentinel-ai
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place the dataset:
   Download the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset and place `creditcard.csv` in the root directory.

4. Run the application:
   ```bash
   python app.py
   ```

## Usage

- **Single Analysis**: Enter transaction details in the "Single" tab and click "Analyze Pulse".
- **Batch Analysis**: Upload a CSV with transaction data in the "Batch" tab.
- **Insights**: Check the "AI Decision Drivers" chart to understand the model's logic.

## License

MIT License
