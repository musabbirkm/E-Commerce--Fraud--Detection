"""
Model Training
Trains and evaluates multiple fraud detection models
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import os
import sys
import logging
from imblearn.over_sampling import SMOTE

# Adding the src directory to path and import config
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import paths

logger = logging.getLogger(__name__)


class FraudDetectionTrainer:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.feature_names = None

    def load_data(self, data_path):
        """Loading labeled data"""
        try:
            self.data = pd.read_csv(data_path)
            logger.info(f"Data loaded: {self.data.shape}")
            logger.info(f"Columns in data: {self.data.columns.tolist()}")

            # Separating features and target
            if 'Fraud_Label' not in self.data.columns:
                logger.error("Fraud_Label column not found in data!")
                logger.info(f"Available columns: {self.data.columns.tolist()}")
                raise ValueError("Fraud_Label column not found")

            self.y = self.data['Fraud_Label']
            self.X = self.data.drop('Fraud_Label', axis=1)
            self.feature_names = self.X.columns.tolist()

            logger.info(f"Features: {len(self.feature_names)}")
            logger.info(f"Target distribution: {self.y.value_counts().to_dict()}")

            return self.X, self.y
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def prepare_data(self, test_size=0.2, use_smote=True):
        """Preparing train-test split with optional SMOTE"""
        try:
            # Split data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
            )

            # Scale features
            self.X_train_scaled = self.scaler.fit_transform(self.X_train)
            self.X_test_scaled = self.scaler.transform(self.X_test)

            # Apply SMOTE for imbalanced data
            if use_smote:
                smote = SMOTE(random_state=42)
                self.X_train_scaled, self.y_train = smote.fit_resample(
                    self.X_train_scaled, self.y_train
                )
                logger.info(f"SMOTE applied. Training shape: {self.X_train_scaled.shape}")
                logger.info(f"New target distribution: {pd.Series(self.y_train).value_counts().to_dict()}")

            logger.info(f"Train size: {len(self.X_train)}, Test size: {len(self.X_test)}")
            logger.info(f"Fraud rate in train: {self.y_train.mean():.2%}")

            return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            raise

    def train_logistic_regression(self):
        """Training Logistic Regression model"""
        logger.info("Training Logistic Regression...")
        try:
            model = LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            )
            model.fit(self.X_train_scaled, self.y_train)
            self.models['Logistic Regression'] = model
            logger.info("Logistic Regression training completed")
            return model
        except Exception as e:
            logger.error(f"Error training Logistic Regression: {e}")
            raise

    def train_random_forest(self):
        """Training Random Forest model"""
        logger.info("Training Random Forest...")
        try:
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            model.fit(self.X_train_scaled, self.y_train)
            self.models['Random Forest'] = model
            logger.info("Random Forest training completed")
            return model
        except Exception as e:
            logger.error(f"Error training Random Forest: {e}")
            raise

    def train_xgboost(self):
        """Training XGBoost model"""
        logger.info("Training XGBoost...")
        try:
            # Calculating scale_pos_weight for imbalanced data
            scale_pos_weight = (len(self.y_train) - sum(self.y_train)) / sum(self.y_train)

            model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )
            model.fit(self.X_train_scaled, self.y_train)
            self.models['XGBoost'] = model
            logger.info("XGBoost training completed")
            return model
        except Exception as e:
            logger.error(f"Error training XGBoost: {e}")
            raise

    def train_isolation_forest(self):
        """Training Isolation Forest - unsupervised"""
        logger.info("Training Isolation Forest...")
        try:
            model = IsolationForest(
                contamination=0.1,
                random_state=42,
                n_jobs=-1
            )
            model.fit(self.X_train_scaled)
            self.models['Isolation Forest'] = model
            logger.info("Isolation Forest training completed")
            return model
        except Exception as e:
            logger.error(f"Error training Isolation Forest: {e}")
            raise

    def evaluate_model(self, model, model_name, X_test, y_test):
        """Evaluating a single model"""
        try:
            # Predictions
            if model_name == 'Isolation Forest':
                # Isolation Forest returns -1 for anomalies, 1 for normal
                y_pred = model.predict(X_test)
                y_pred = np.where(y_pred == -1, 1, 0)  # Converting to binary
                y_pred_proba = model.score_samples(X_test)
                y_pred_proba = -y_pred_proba  # Higher score = more anomalous
                # Normalizing to [0,1] for ROC-AUC
                y_pred_proba = (y_pred_proba - y_pred_proba.min()) / (y_pred_proba.max() - y_pred_proba.min())
            else:
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]

            # Calculating metrics
            metrics = {
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, zero_division=0),
                'Recall': recall_score(y_test, y_pred, zero_division=0),
                'F1-Score': f1_score(y_test, y_pred, zero_division=0),
                'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
            }

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            logger.info(f"\n{model_name} Results:")
            for metric, value in metrics.items():
                logger.info(f"{metric}: {value:.4f}")

            return metrics, cm, y_pred, y_pred_proba
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            raise

    def train_all_models(self):
        """Training and evaluating all models"""
        try:
            # Training all models
            self.train_logistic_regression()
            self.train_random_forest()
            self.train_xgboost()
            self.train_isolation_forest()

            # Evaluating each model
            for name, model in self.models.items():
                metrics, cm, y_pred, y_pred_proba = self.evaluate_model(
                    model, name, self.X_test_scaled, self.y_test
                )

                self.results[name] = {
                    'metrics': metrics,
                    'confusion_matrix': cm,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'model': model
                }

            # Selecting best model - based on F1 score
            best_model_name = max(
                self.results.keys(),
                key=lambda x: self.results[x]['metrics']['F1-Score']
            )
            self.best_model = self.models[best_model_name]
            logger.info(
                f"\nBest Model: {best_model_name} with F1-Score: {self.results[best_model_name]['metrics']['F1-Score']:.4f}")

            return self.results
        except Exception as e:
            logger.error(f"Error in train_all_models: {e}")
            raise

    def plot_results(self, output_dir=None):
        """Generating and saving result plots"""
        if output_dir is None:
            output_dir = paths.FIGURES_DIR

        try:
            os.makedirs(output_dir, exist_ok=True)

            # 1. Model Comparison Bar Plot
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

            for idx, metric in enumerate(metrics_list):
                ax = axes[idx // 2, idx % 2]
                values = [self.results[model]['metrics'][metric] for model in self.results.keys()]
                bars = ax.bar(self.results.keys(), values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
                ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
                ax.set_ylim([0, 1])
                ax.set_xticklabels(self.results.keys(), rotation=45, ha='right')
                # Add value labels on bars
                for bar, val in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{val:.3f}', ha='center', va='bottom', fontsize=10)

            plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Model comparison plot saved to {os.path.join(output_dir, 'model_comparison.png')}")

            # 2. Confusion Matrices
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            for idx, (name, result) in enumerate(self.results.items()):
                ax = axes[idx // 2, idx % 2]
                sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', ax=ax, cmap='Blues',
                            xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
                ax.set_title(f'{name} - Confusion Matrix', fontsize=12, fontweight='bold')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')

            plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Confusion matrices saved to {os.path.join(output_dir, 'confusion_matrices.png')}")

            # 3. ROC Curves
            plt.figure(figsize=(10, 8))
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
            for idx, (name, result) in enumerate(self.results.items()):
                fpr, tpr, _ = roc_curve(self.y_test, result['probabilities'])
                plt.plot(fpr, tpr, color=colors[idx % len(colors)],
                         label=f"{name} (AUC = {result['metrics']['ROC-AUC']:.3f})", linewidth=2)

            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', alpha=0.7)
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
            plt.legend(loc='lower right')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"ROC curves saved to {os.path.join(output_dir, 'roc_curves.png')}")

            # 4. Feature Importance (for best model)
            if hasattr(self.best_model, 'feature_importances_'):
                importances = self.best_model.feature_importances_

                # Sorting features by importance
                indices = np.argsort(importances)[::-1][:15]  # Top 15

                plt.figure(figsize=(12, 8))
                colors = plt.cm.YlOrRd(importances[indices] / importances[indices].max())
                bars = plt.bar(range(len(indices)), importances[indices], color=colors)
                plt.title('Top 15 Feature Importances (Best Model)', fontsize=14, fontweight='bold')
                plt.xlabel('Features', fontsize=12)
                plt.ylabel('Importance Score', fontsize=12)
                plt.xticks(range(len(indices)), [self.feature_names[i] for i in indices], rotation=45, ha='right')

                # Add value labels
                for bar, val in zip(bars, importances[indices]):
                    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                             f'{val:.3f}', ha='center', va='bottom', fontsize=9)

                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
                plt.close()
                logger.info(f"Feature importance plot saved to {os.path.join(output_dir, 'feature_importance.png')}")

            # 5. SHAP Analysis - for tree-based models
            try:
                if hasattr(self.best_model, 'get_booster'):  # XGBoost
                    explainer = shap.TreeExplainer(self.best_model)
                    shap_values = explainer.shap_values(self.X_test_scaled[:100])  # Sample for speed

                    plt.figure(figsize=(12, 8))
                    shap.summary_plot(shap_values, self.X_test[:100], feature_names=self.feature_names, show=False)
                    plt.title('SHAP Feature Impact Summary', fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, 'shap_summary.png'), dpi=300, bbox_inches='tight')
                    plt.close()
                    logger.info(f"SHAP summary plot saved to {os.path.join(output_dir, 'shap_summary.png')}")
            except Exception as e:
                logger.warning(f"SHAP analysis skipped: {e}")

        except Exception as e:
            logger.error(f"Error in plot_results: {e}")
            raise

    def save_models(self, model_dir=None):
        """Save trained models and scaler"""
        if model_dir is None:
            model_dir = paths.MODEL_DIR

        try:
            os.makedirs(model_dir, exist_ok=True)

            # Saving best model
            joblib.dump(self.best_model, os.path.join(model_dir, 'fraud_model.pkl'))
            joblib.dump(self.scaler, os.path.join(model_dir, 'scaler.pkl'))
            joblib.dump(self.feature_names, os.path.join(model_dir, 'feature_columns.pkl'))

            # Saving all models for comparison
            all_models = {}
            for name, model in self.models.items():
                all_models[name] = model
            joblib.dump(all_models, os.path.join(model_dir, 'all_models.pkl'))

            logger.info(f"Models saved to {model_dir}")
            logger.info(f"Files saved:")
            logger.info(f"  - fraud_model.pkl (best model)")
            logger.info(f"  - scaler.pkl (feature scaler)")
            logger.info(f"  - feature_columns.pkl (feature names)")
            logger.info(f"  - all_models.pkl (all trained models)")

        except Exception as e:
            logger.error(f"Error saving models: {e}")
            raise

    def generate_report(self, output_path=None):
        """Generating text report"""
        if output_path is None:
            output_path = os.path.join(paths.REPORT_DIR, 'final_report.txt')

        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            with open(output_path, 'w') as f:
                f.write("=" * 80 + "\n")
                f.write("E-COMMERCE FRAUD DETECTION MODEL REPORT\n")
                f.write("=" * 80 + "\n\n")

                f.write("DATASET INFORMATION\n")
                f.write("-" * 40 + "\n")
                f.write(f"Total samples: {len(self.data):,}\n")
                f.write(f"Features: {self.X.shape[1]}\n")
                f.write(f"Fraud rate: {self.y.mean():.2%}\n")
                f.write(f"Fraud count: {int(self.y.sum()):,}\n")
                f.write(f"Normal count: {int(len(self.y) - self.y.sum()):,}\n\n")

                f.write("TRAINING CONFIGURATION\n")
                f.write("-" * 40 + "\n")
                f.write(f"Train size: {len(self.X_train):,}\n")
                f.write(f"Test size: {len(self.X_test):,}\n")
                f.write(f"SMOTE applied: Yes\n")
                f.write(f"Train fraud rate (after SMOTE): {self.y_train.mean():.2%}\n\n")

                f.write("MODEL PERFORMANCE\n")
                f.write("-" * 40 + "\n")

                for name, result in self.results.items():
                    f.write(f"\n{name}:\n")
                    for metric, value in result['metrics'].items():
                        f.write(f"  {metric}: {value:.4f}\n")

                best_name = max(self.results.keys(), key=lambda x: self.results[x]['metrics']['F1-Score'])
                f.write(f"\n" + "=" * 40 + "\n")
                f.write(f"BEST MODEL: {best_name}\n")
                f.write(f"F1-Score: {self.results[best_name]['metrics']['F1-Score']:.4f}\n")
                f.write(f"Precision: {self.results[best_name]['metrics']['Precision']:.4f}\n")
                f.write(f"Recall: {self.results[best_name]['metrics']['Recall']:.4f}\n")
                f.write(f"ROC-AUC: {self.results[best_name]['metrics']['ROC-AUC']:.4f}\n\n")

                f.write("FEATURE INFORMATION\n")
                f.write("-" * 40 + "\n")
                f.write(f"Number of features: {len(self.feature_names)}\n")
                f.write("Features used:\n")
                for i, feature in enumerate(self.feature_names, 1):
                    f.write(f"  {i:2d}. {feature}\n")

                if hasattr(self.best_model, 'feature_importances_'):
                    f.write(f"\nTop 10 Most Important Features:\n")
                    importances = self.best_model.feature_importances_
                    indices = np.argsort(importances)[::-1][:10]
                    for i, idx in enumerate(indices, 1):
                        f.write(f"  {i:2d}. {self.feature_names[idx]}: {importances[idx]:.4f}\n")

                f.write("\n" + "=" * 80 + "\n")
                f.write("END OF REPORT\n")
                f.write("=" * 80 + "\n")

            logger.info(f"Report saved to {output_path}")
            print(f"\nReport generated: {output_path}")

        except Exception as e:
            logger.error(f"Error generating report: {e}")
            raise


# Example usage
if __name__ == "__main__":
    # logging to show in console
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

    try:
        # Ensuring directories exist
        paths.ensure_directories()

        logger.info("=" * 60)
        logger.info("STARTING MODEL TRAINING PIPELINE")
        logger.info("=" * 60)

        # Initializeingtrainer
        trainer = FraudDetectionTrainer()

        # Checking if labeled data exists
        if not os.path.exists(paths.LABELED_DATA):
            logger.error(f"Labeled data not found: {paths.LABELED_DATA}")
            logger.info("Please run feature_engineering.py first to create labeled_data.csv")
            sys.exit(1)

        # Loading and preparing data
        logger.info("Step 1: Loading data...")
        trainer.load_data(paths.LABELED_DATA)

        logger.info("Step 2: Preparing data...")
        trainer.prepare_data(use_smote=True)

        # Traiing and evaluating models
        logger.info("Step 3: Training models...")
        trainer.train_all_models()

        # Generating plots and reports
        logger.info("Step 4: Generating visualizations...")
        trainer.plot_results()

        logger.info("Step 5: Generating report...")
        trainer.generate_report()

        # Saving models
        logger.info("Step 6: Saving models...")
        trainer.save_models()

        print("\n" + "=" * 60)
        print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best Model: {max(trainer.results.keys(), key=lambda x: trainer.results[x]['metrics']['F1-Score'])}")
        print(f"Models saved to: {paths.MODEL_DIR}")
        print(f"Reports saved to: {paths.REPORT_DIR}")
        print(f"Figures saved to: {paths.FIGURES_DIR}")
        print("=" * 60)

        # summary
        print("\n" + "-" * 40)
        print("MODEL PERFORMANCE SUMMARY")
        print("-" * 40)
        for name, result in trainer.results.items():
            print(f"\n{name}:")
            print(f"  F1-Score:  {result['metrics']['F1-Score']:.4f}")
            print(f"  Precision: {result['metrics']['Precision']:.4f}")
            print(f"  Recall:    {result['metrics']['Recall']:.4f}")
            print(f"  ROC-AUC:   {result['metrics']['ROC-AUC']:.4f}")

    except Exception as e:
        logger.error(f"Error in model training: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)