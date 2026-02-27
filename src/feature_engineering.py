"""
Feature Engineering
Creates behavioral features for fraud detection
"""
import os
import sys
import pandas as pd
import numpy as np
from datetime import timedelta
import logging
from config import paths

# Configuring logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BehavioralFeatureEngineer:
    def __init__(self, data=None):
        self.data = data
        self.feature_data = None

    def load_data(self, data_path):
        """Loading cleaned data"""
        self.data = pd.read_csv(data_path, parse_dates=['InvoiceDate'])
        logger.info(f"Data loaded: {self.data.shape}")
        logger.info(f"Columns in loaded data: {self.data.columns.tolist()}")
        return self.data

    def create_transaction_features(self):
        """Creating transaction-level features"""
        df = self.data.copy()

        # Debug: Check for Customer ID column
        customer_id_col = self._find_customer_id_column(df)
        if customer_id_col:
            logger.info(f"Using Customer ID column: {customer_id_col}")
            if customer_id_col != 'Customer ID':
                df = df.rename(columns={customer_id_col: 'Customer ID'})
        else:
            logger.error(f"No Customer ID column found. Available columns: {df.columns.tolist()}")
            raise ValueError("Customer ID column not found")

        # Transaction value features
        df['TotalAmount'] = df['Quantity'] * df['Price']
        df['ItemsPerInvoice'] = df.groupby('Invoice')['Quantity'].transform('sum')

        logger.info("Transaction features created")
        self.data = df
        return df

    def _find_customer_id_column(self, df):
        """Finding the customer ID column regardless of naming"""
        possible_names = ['Customer ID', 'CustomerID', 'Customer_Id', 'CustomerId', 'customer_id']
        for name in possible_names:
            if name in df.columns:
                return name
        return None

    def create_customer_features(self):
        """Creating customer behavioral features"""
        df = self.data.copy()

        # Debug: Check for Customer ID column
        if 'Customer ID' not in df.columns:
            customer_id_col = self._find_customer_id_column(df)
            if customer_id_col:
                logger.info(f"Renaming {customer_id_col} to 'Customer ID'")
                df = df.rename(columns={customer_id_col: 'Customer ID'})
            else:
                logger.error(f"Customer ID column not found. Available columns: {df.columns.tolist()}")
                raise ValueError("Customer ID column not found")

        # Sorting by customer and date
        df = df.sort_values(['Customer ID', 'InvoiceDate'])

        # Customer-level aggregations
        customer_stats = df.groupby('Customer ID').agg({
            'TotalAmount': ['mean', 'std', 'max', 'sum'],
            'Quantity': ['mean', 'std', 'sum'],
            'Invoice': 'nunique',
            'InvoiceDate': ['min', 'max']
        }).round(2)

        # Flatten column names
        customer_stats.columns = ['_'.join(col).strip() for col in customer_stats.columns.values]
        customer_stats = customer_stats.reset_index()

        # Renaming columns to more readable names
        column_mapping = {
            'Customer ID': 'Customer ID',
            'TotalAmount_mean': 'AvgPurchaseValue',
            'TotalAmount_std': 'StdPurchaseValue',
            'TotalAmount_max': 'MaxPurchaseValue',
            'TotalAmount_sum': 'CustomerLifetimeValue',
            'Quantity_mean': 'AvgQuantity',
            'Quantity_std': 'StdQuantity',
            'Quantity_sum': 'TotalQuantity',
            'Invoice_nunique': 'TotalInvoices',
            'InvoiceDate_min': 'FirstPurchaseDate',
            'InvoiceDate_max': 'LastPurchaseDate'
        }

        customer_stats = customer_stats.rename(columns=column_mapping)

        # Calculating customer lifetime in days
        customer_stats['FirstPurchaseDate'] = pd.to_datetime(customer_stats['FirstPurchaseDate'])
        customer_stats['LastPurchaseDate'] = pd.to_datetime(customer_stats['LastPurchaseDate'])
        customer_stats['CustomerLifetimeDays'] = (
                customer_stats['LastPurchaseDate'] - customer_stats['FirstPurchaseDate']
        ).dt.days.fillna(0)

        # Calculating average purchase frequency (days between purchases)
        customer_stats['AvgPurchaseFrequency'] = (
                customer_stats['CustomerLifetimeDays'] / customer_stats['TotalInvoices'].replace(0, 1)
        ).fillna(0)

        logger.info(f"Customer stats created for {len(customer_stats)} customers")

        # Merging back to main dataframe
        df = df.merge(customer_stats, on='Customer ID', how='left')

        logger.info("Customer features created")
        logger.info(f"Columns after customer features: {df.columns.tolist()}")

        self.data = df
        return df

    def create_behavioral_features(self):
        """Creating advanced behavioral features for fraud detection"""
        df = self.data.copy()

        # Debug: Check for Customer ID column
        if 'Customer ID' not in df.columns:
            customer_id_col = self._find_customer_id_column(df)
            if customer_id_col:
                logger.info(f"Found Customer ID column: {customer_id_col}")
                df = df.rename(columns={customer_id_col: 'Customer ID'})
            else:
                logger.error(f"Customer ID column not found. Available columns: {df.columns.tolist()}")
                raise ValueError("Customer ID column not found")

        logger.info(f"Creating behavioral features. DataFrame shape: {df.shape}")

        # 1. Time-based features
        df['NightPurchaseFlag'] = ((df['Hour'] >= 22) | (df['Hour'] <= 5)).astype(int)
        df['WeekendPurchaseFlag'] = (df['Weekday'] >= 5).astype(int)

        # 2. Transaction velocity - transactions in last hour
        df = df.sort_values(['Customer ID', 'InvoiceDate'])

        def count_purchases_last_hour(group):
            group = group.sort_values('InvoiceDate').copy()
            group['TransactionsLastHour'] = group.apply(
                lambda row: group[
                    (group['InvoiceDate'] > row['InvoiceDate'] - timedelta(hours=1)) &
                    (group['InvoiceDate'] <= row['InvoiceDate'])
                    ].shape[0],
                axis=1
            )
            return group

        # Applying the function to each customer group
        df = df.groupby('Customer ID', group_keys=False).apply(
            count_purchases_last_hour
        )

        # Calculating time since last purchase
        df['TimeSinceLastPurchase'] = df.groupby('Customer ID')['InvoiceDate'].diff().dt.total_seconds() / 3600
        df['TimeSinceLastPurchase'] = df['TimeSinceLastPurchase'].fillna(24)  # Default for first purchase

        # 3. Price deviation from customer mean
        # Handling cases where StdPurchaseValue is 0 or NaN
        df['StdPurchaseValue'] = df['StdPurchaseValue'].replace(0, 1).fillna(1)
        df['AvgPurchaseValue'] = df['AvgPurchaseValue'].fillna(df['TotalAmount'])

        df['PriceDeviation'] = (df['Price'] - df['AvgPurchaseValue']) / df['StdPurchaseValue']
        df['PriceDeviationFlag'] = (np.abs(df['PriceDeviation']) > 3).astype(int)

        # 4. Bulk purchase detection
        df['AvgQuantity'] = df['AvgQuantity'].fillna(df['Quantity'])
        df['StdQuantity'] = df['StdQuantity'].fillna(1).replace(0, 1)
        df['BulkPurchaseFlag'] = (df['Quantity'] > df['AvgQuantity'] + 2 * df['StdQuantity']).astype(int)

        # 5. High value transaction detection
        df['HighValueTransactionFlag'] = (
                    df['TotalAmount'] > df['AvgPurchaseValue'] + 2 * df['StdPurchaseValue']).astype(int)

        # 6. Country risk score - manual assignment based on fraud statistics
        country_risk = {
            'United Kingdom': 1,
            'Germany': 2,
            'France': 2,
            'USA': 3,
            'Brazil': 4,
            'Russia': 4,
            'Nigeria': 5,
            'Unknown': 3
        }
        df['Country'] = df['Country'].fillna('Unknown')
        df['CountryRiskScore'] = df['Country'].map(country_risk).fillna(3)

        # 7. Refund behavior
        df['PotentialRefundFlag'] = ((df['Quantity'] < 0) | (df['TotalAmount'] < 0)).astype(int)

        # 8. Unusual time for country
        df['UnusualTimeFlag'] = ((df['Hour'] < 8) | (df['Hour'] > 20)).astype(int)

        # 9. Transaction frequency score
        df['TransactionFrequencyScore'] = np.where(
            df['TimeSinceLastPurchase'] < 0.5,  # Less than 30 minutes
            5,
            np.where(df['TimeSinceLastPurchase'] < 2, 3, 1)
        )

        # 10. Velocity score - combination of factors
        df['VelocityScore'] = (
                df['TransactionsLastHour'] * 0.3 +
                df['BulkPurchaseFlag'] * 0.2 +
                df['HighValueTransactionFlag'] * 0.2 +
                df['NightPurchaseFlag'] * 0.15 +
                df['UnusualTimeFlag'] * 0.15
        )

        # Filling any remaining NaN values
        df = df.fillna(0)

        self.feature_data = df
        logger.info(f"Feature engineering complete. Total features: {df.shape[1]}")
        logger.info(f"Final columns: {df.columns.tolist()}")

        return df

    def create_fraud_labels(self):
        """
        Creating synthetic fraud labels based on behavioral rules
        """
        df = self.feature_data.copy()

        # Initializing fraud label
        df['Fraud_Label'] = 0

        # Rules with probabilistic assignment (not deterministic)
        # np.random.seed(42)

        # Rule 1: High velocity + bulk purchase
        condition1 = (df['TransactionsLastHour'] >= 5) & (df['BulkPurchaseFlag'] == 1)
        df.loc[condition1, 'Fraud_Label'] = 1
        # df.loc[condition1, 'Fraud_Probability'] = 0.8

        # Rule 2: Extreme price deviation
        condition2 = (np.abs(df['PriceDeviation']) > 4) & (df['HighValueTransactionFlag'] == 1)
        df.loc[condition2, 'Fraud_Label'] = 1

        # Rule 3: Unusual time + high value + high risk country
        condition3 = (df['UnusualTimeFlag'] == 1) & (df['HighValueTransactionFlag'] == 1) & (
                    df['CountryRiskScore'] >= 4)
        df.loc[condition3, 'Fraud_Label'] = 1

        # Rule 4: Very high velocity
        condition4 = df['TransactionsLastHour'] >= 10
        df.loc[condition4, 'Fraud_Label'] = 1

        # Rule 5: Top 1% transaction value with unusual patterns
        top_1_percent = df['TotalAmount'].quantile(0.99)
        condition5 = (df['TotalAmount'] >= top_1_percent) & (df['NightPurchaseFlag'] == 1)
        df.loc[condition5, 'Fraud_Label'] = 1

        fraud_rate = df['Fraud_Label'].mean()
        logger.info(f"Fraud labels created. Fraud rate: {fraud_rate:.2%}")
        logger.info(f"Fraud count: {df['Fraud_Label'].sum()} out of {len(df)} transactions")

        self.feature_data = df
        return df

    def prepare_modeling_data(self):
        """Preparing final dataset for modeling"""
        # Creating labels first
        df = self.create_fraud_labels()

        # Defining feature columns
        feature_columns = [
            'TotalAmount', 'Quantity', 'Price', 'Hour', 'Weekday',
            'AvgPurchaseValue', 'StdPurchaseValue', 'MaxPurchaseValue',
            'CustomerLifetimeValue', 'TotalInvoices', 'AvgPurchaseFrequency',
            'NightPurchaseFlag', 'WeekendPurchaseFlag', 'TimeSinceLastPurchase',
            'TransactionsLastHour', 'PriceDeviation', 'PriceDeviationFlag',
            'BulkPurchaseFlag', 'HighValueTransactionFlag', 'CountryRiskScore',
            'UnusualTimeFlag', 'TransactionFrequencyScore', 'VelocityScore',
            'ItemsPerInvoice'
        ]

        # Checking which features actually exist
        available_features = [col for col in feature_columns if col in df.columns]
        missing_features = [col for col in feature_columns if col not in df.columns]

        if missing_features:
            logger.warning(f"Missing features: {missing_features}")

        if not available_features:
            logger.error("No features available for modeling!")
            logger.info(f"Available columns: {df.columns.tolist()}")
            raise ValueError("No features available for modeling")

        # Handling missing values
        df[available_features] = df[available_features].fillna(0)

        # Removing infinite values
        df[available_features] = df[available_features].replace([np.inf, -np.inf], 0)

        modeling_df = df[available_features + ['Fraud_Label']]

        logger.info(f"Modeling data prepared with {len(available_features)} features")
        logger.info(f"Modeling data shape: {modeling_df.shape}")

        return modeling_df, available_features

    def save_feature_data(self, output_path):
        """Saving feature-engineered data"""
        if self.feature_data is None:
            raise ValueError("No feature data. Run create_behavioral_features() first.")

        # Creating directory if it doesn't exist
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        self.feature_data.to_csv(output_path, index=False)
        logger.info(f"Feature data saved to {output_path}")


# Example usage with proper execution order
if __name__ == "__main__":
    try:
        # Ensuring directories exist
        paths.ensure_directories()

        # Initializing the engineer
        engineer = BehavioralFeatureEngineer()

        # Loading data
        if not os.path.exists(paths.CLEANED_DATA):
            logger.error(f"Cleaned data file not found: {paths.CLEANED_DATA}")
            logger.info("Please run preprocessing.py first to create cleaned_data.csv")
            sys.exit(1)

        engineer.load_data(paths.CLEANED_DATA)

        # Creating features in the correct order
        logger.info("Step 1: Creating transaction features...")
        engineer.create_transaction_features()

        logger.info("Step 2: Creating customer features...")
        engineer.create_customer_features()

        logger.info("Step 3: Creating behavioral features...")
        engineer.create_behavioral_features()

        # Preparing modeling data
        logger.info("Step 4: Preparing modeling data...")
        modeling_df, features = engineer.prepare_modeling_data()

        # Saving the data
        logger.info("Step 5: Saving feature data...")
        engineer.save_feature_data(paths.ENGINEERED_DATA)
        modeling_df.to_csv(paths.LABELED_DATA, index=False)

        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Final dataset shape: {modeling_df.shape}")
        print(f"Number of features: {len(features)}")
        print(f"Features used: {features}")
        print(f"Fraud rate: {modeling_df['Fraud_Label'].mean():.2%}")
        print("=" * 60)

    except Exception as e:
        logger.error(f"Error in feature engineering: {e}")

        import traceback
        traceback.print_exc()
        sys.exit(1)