"""
Prediction
Handles real-time fraud predictions
"""

import pandas as pd
import numpy as np
import joblib
import logging

logger = logging.getLogger(__name__)


class FraudPredictor:
    def __init__(self, model_path='../models/fraud_model.pkl',
                 scaler_path='../models/scaler.pkl',
                 feature_path='../models/feature_columns.pkl'):

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_columns = joblib.load(feature_path)
        logger.info("Model and scaler loaded successfully")

    def preprocess_transaction(self, transaction_data):
        """
        Preprocessing a single transaction for prediction
        transaction_data should be a dictionary with keys matching feature columns
        """
        # Converting to DataFrame
        df = pd.DataFrame([transaction_data])

        # Ensuring all required columns are present
        missing_cols = set(self.feature_columns) - set(df.columns)
        for col in missing_cols:
            df[col] = 0

        # Select and order columns
        df = df[self.feature_columns]

        # Scale features
        df_scaled = self.scaler.transform(df)

        return df_scaled

    def predict_single(self, transaction_data):
        """Predict fraud probability for a single transaction"""
        try:
            # Preprocess
            X = self.preprocess_transaction(transaction_data)

            # Predict
            probability = self.model.predict_proba(X)[0, 1]
            prediction = int(probability >= 0.5)

            # Risk score (0-100)
            risk_score = int(probability * 100)

            # Risk category
            if risk_score < 30:
                risk_category = "Low Risk"
            elif risk_score < 60:
                risk_category = "Medium Risk"
            elif risk_score < 80:
                risk_category = "High Risk"
            else:
                risk_category = "Very High Risk"

            result = {
                'fraud_prediction': prediction,
                'fraud_probability': float(probability),
                'risk_score': risk_score,
                'risk_category': risk_category,
                'is_fraud': bool(prediction)
            }

            return result

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {'error': str(e)}

    def predict_batch(self, transactions_df):
        """Predict fraud for multiple transactions"""
        try:
            # Ensuring all required columns
            missing_cols = set(self.feature_columns) - set(transactions_df.columns)
            for col in missing_cols:
                transactions_df[col] = 0

            # Select and order columns
            X = transactions_df[self.feature_columns]

            # Scale
            X_scaled = self.scaler.transform(X)

            # Predict
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            # Add results to dataframe
            results = transactions_df.copy()
            results['fraud_probability'] = probabilities
            results['fraud_prediction'] = predictions
            results['risk_score'] = (probabilities * 100).astype(int)

            return results

        except Exception as e:
            logger.error(f"Batch prediction error: {e}")
            return None


# Example usage
if __name__ == "__main__":
    # Initializing predictor
    predictor = FraudPredictor()

    # Example transaction
    sample_transaction = {
        'TotalAmount': 1500.50,
        'Quantity': 5,
        'Price': 300.10,
        'Hour': 23,
        'Weekday': 6,
        'AvgPurchaseValue': 100.50,
        'StdPurchaseValue': 50.25,
        'MaxPurchaseValue': 500.00,
        'CustomerLifetimeValue': 2500.00,
        'TotalInvoices': 15,
        'AvgPurchaseFrequency': 7.5,
        'NightPurchaseFlag': 1,
        'WeekendPurchaseFlag': 1,
        'TimeSinceLastPurchase': 0.25,
        'TransactionsLastHour': 3,
        'PriceDeviation': 4.2,
        'PriceDeviationFlag': 1,
        'BulkPurchaseFlag': 1,
        'HighValueTransactionFlag': 1,
        'CountryRiskScore': 3,
        'UnusualTimeFlag': 1,
        'TransactionFrequencyScore': 5,
        'VelocityScore': 4.5,
        'ItemsPerInvoice': 5
    }

    # Make prediction
    result = predictor.predict_single(sample_transaction)
    print("Prediction Result:")
    for key, value in result.items():
        print(f"{key}: {value}")