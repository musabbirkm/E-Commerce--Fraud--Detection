"""
Data Preprocessing
Handles data loading, cleaning, and initial transformation
"""
import sys
import pandas as pd
import os
import logging
from config import paths

# Configuring logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.raw_data = None
        self.cleaned_data = None

    def load_data(self, file_path):
        """Loading data """
        try:
            self.raw_data = pd.read_excel(file_path)
            logger.info(f"Data loaded successfully: {self.raw_data.shape}")
            logger.info(f"Columns: {self.raw_data.columns.tolist()}")
            return self.raw_data
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def clean_data(self):
        """Performing data cleaning operations"""
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")

        df = self.raw_data.copy()
        initial_rows = len(df)

        # Standardizing column names - removing spaces
        df.columns = df.columns.str.strip()

        # Checking for Customer ID column
        customer_id_col = None
        possible_names = ['Customer ID', 'CustomerID', 'Customer_Id', 'CustomerId']
        for name in possible_names:
            if name in df.columns:
                customer_id_col = name
                break

        if customer_id_col is None:
            logger.error(f"Customer ID column not found. Available columns: {df.columns.tolist()}")
            raise ValueError("Customer ID column not found")

        # Renaming to standard name
        if customer_id_col != 'Customer ID':
            df = df.rename(columns={customer_id_col: 'Customer ID'})

        # Removing missing CustomerIDs
        df = df.dropna(subset=['Customer ID'])
        logger.info(f"Removed {initial_rows - len(df)} rows with missing Customer ID")

        # Removing negative quantities - unless modeling refunds
        if 'Quantity' in df.columns:
            df = df[df['Quantity'] > 0]
            logger.info(f"Removed rows with negative quantities")

        # Removing duplicates
        df = df.drop_duplicates()

        # Converting InvoiceDate to datetime
        if 'InvoiceDate' in df.columns:
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        else:
            logger.error("InvoiceDate column not found")
            raise ValueError("InvoiceDate column not found")

        # Adding basic calculated columns
        if 'Price' in df.columns and 'Quantity' in df.columns:
            df['TotalAmount'] = df['Quantity'] * df['Price']
        else:
            logger.error("Price or Quantity column not found")
            raise ValueError("Price or Quantity column not found")

        # Extracting date features
        df['Year'] = df['InvoiceDate'].dt.year
        df['Month'] = df['InvoiceDate'].dt.month
        df['Day'] = df['InvoiceDate'].dt.day
        df['Hour'] = df['InvoiceDate'].dt.hour
        df['Weekday'] = df['InvoiceDate'].dt.weekday

        # Removing outliers
        # Removing transactions with abnormally high amounts
        amount_threshold = df['TotalAmount'].quantile(0.99)
        df = df[df['TotalAmount'] <= amount_threshold]

        self.cleaned_data = df
        logger.info(f"Data cleaned successfully. Final shape: {df.shape}")

        return df

    def save_cleaned_data(self, output_path):
        """Saving cleaned data to CSV"""
        if self.cleaned_data is None:
            raise ValueError("No cleaned data. Run clean_data() first.")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.cleaned_data.to_csv(output_path, index=False)
        logger.info(f"Cleaned data saved to {output_path}")

# Example usage
if __name__ == "__main__":
    try:
        # Ensuring directories exist
        paths.ensure_directories()

        preprocessor = DataPreprocessor()

        # Checking if file exists
        if not os.path.exists(paths.RAW_DATA):
            logger.error(f"Data file not found: {paths.RAW_DATA}")
            logger.info("Please download the dataset from UCI and place it in data/raw/")
            logger.info("Download from: https://archive.ics.uci.edu/ml/datasets/Online+Retail+II")
            sys.exit(1)
        else:
            preprocessor.load_data(paths.RAW_DATA)
            preprocessor.clean_data()
            preprocessor.save_cleaned_data(paths.CLEANED_DATA)
            print("\n" + "="*60)
            print("PREPROCESSING COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"Cleaned data saved to: {paths.CLEANED_DATA}")
            print("="*60)
    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)