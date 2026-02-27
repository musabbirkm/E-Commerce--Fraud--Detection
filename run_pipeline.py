"""
Complete Pipeline Runner
Run this script to execute the entire fraud detection pipeline with config-based paths
"""
import os
import sys
import subprocess
import logging
import time
from datetime import datetime


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('pipeline_execution.log')
    ]
)
logger = logging.getLogger(__name__)


try:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from src.config import paths

    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False
    logger.warning("Config module not found. Using relative paths.")


def get_project_root():
    """Getting the absolute path to the project root"""
    return os.path.dirname(os.path.abspath(__file__))


def ensure_directories():
    """Creating all necessary directories if they don't exist"""
    project_root = get_project_root()

    directories = [
        os.path.join(project_root, "data/raw"),
        os.path.join(project_root, "data/processed"),
        os.path.join(project_root, "models"),
        os.path.join(project_root, "reports"),
        os.path.join(project_root, "reports/figures"),
        os.path.join(project_root, "logs")
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")


def check_dataset_exists():
    """Checking if the raw dataset exists"""
    project_root = get_project_root()

    dataset_paths = [
        os.path.join(project_root, "data/raw/online_retail_ii.xlsx"),
        os.path.join(project_root, "data/raw/online_retail_ii.csv"),
        os.path.join(project_root, "data/raw/Online Retail II.xlsx"),
        os.path.join(project_root, "data/raw/Online_Retail_II.xlsx")
    ]

    for path in dataset_paths:
        if os.path.exists(path):
            logger.info(f"Dataset found at: {path}")
            return True

    logger.error("Dataset not found! Please download the Online Retail II dataset from UCI")
    logger.info("Download from: https://archive.ics.uci.edu/ml/datasets/Online+Retail+II")
    logger.info("Place the file in: data/raw/online_retail_ii.xlsx")
    return False


def run_script(script_path, description, timeout=3600):
    """saving logs  result with timeout"""
    project_root = get_project_root()
    full_script_path = os.path.join(project_root, script_path)

    if not os.path.exists(full_script_path):
        logger.error(f"Script not found: {full_script_path}")
        return False

    logger.info(f"=" * 60)
    logger.info(f"Starting: {description}")
    logger.info(f"Script: {script_path}")
    logger.info(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"=" * 60)

    try:
        # Running the script with timeout
        start_time = time.time()

        result = subprocess.run(
            [sys.executable, full_script_path],
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout
        )

        end_time = time.time()
        duration = end_time - start_time

        logger.info(f"✅ Completed: {description}")
        logger.info(f"Duration: {duration:.2f} seconds")

        # Log output summary
        if result.stdout:
            # Saving full output to log file
            log_file = f"logs/{description.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            os.makedirs("logs", exist_ok=True)
            with open(log_file, 'w') as f:
                f.write(result.stdout)

            # Showing last 10 lines in console
            last_lines = result.stdout.strip().split('\n')[-10:]
            logger.info("Last 10 lines of output:")
            for line in last_lines:
                if line.strip():
                    logger.info(f"  {line}")

        if result.stderr:
            logger.warning("Script produced stderr output:")
            for line in result.stderr.strip().split('\n')[-5:]:
                if line.strip():
                    logger.warning(f"  {line}")

        return True

    except subprocess.TimeoutExpired:
        logger.error(f"❌ Timeout: {description} exceeded {timeout} seconds")
        return False
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed: {description}")
        logger.error(f"Exit code: {e.returncode}")
        if e.stderr:
            logger.error("Error output:")
            for line in e.stderr.strip().split('\n'):
                if line.strip():
                    logger.error(f"  {line}")
        return False
    except Exception as e:
        logger.error(f"❌ Unexpected error in {description}: {e}")
        return False


def verify_outputs():
    """Verifying that all expected outputs were created"""
    project_root = get_project_root()
    all_good = True

    logger.info("\n" + "=" * 60)
    logger.info("VERIFYING OUTPUTS")
    logger.info("=" * 60)

    # Check cleaned data
    cleaned_path = os.path.join(project_root, "data/processed/cleaned_data.csv")
    if os.path.exists(cleaned_path):
        file_size = os.path.getsize(cleaned_path) / (1024 * 1024)  # MB
        logger.info(f"✅ Cleaned data: {cleaned_path} ({file_size:.2f} MB)")
    else:
        logger.error(f"❌ Cleaned data not found: {cleaned_path}")
        all_good = False

    # Check engineered features
    engineered_path = os.path.join(project_root, "data/processed/engineered_features.csv")
    if os.path.exists(engineered_path):
        file_size = os.path.getsize(engineered_path) / (1024 * 1024)  # MB
        logger.info(f"✅ Engineered features: {engineered_path} ({file_size:.2f} MB)")
    else:
        logger.error(f"❌ Engineered features not found: {engineered_path}")
        all_good = False

    # Check labeled data
    labeled_path = os.path.join(project_root, "data/processed/labeled_data.csv")
    if os.path.exists(labeled_path):
        file_size = os.path.getsize(labeled_path) / (1024 * 1024)  # MB
        logger.info(f"✅ Labeled data: {labeled_path} ({file_size:.2f} MB)")
    else:
        logger.error(f"❌ Labeled data not found: {labeled_path}")
        all_good = False

    # Checking model files
    model_dir = os.path.join(project_root, "models")
    model_files = ["fraud_model.pkl", "scaler.pkl", "feature_columns.pkl"]
    for model_file in model_files:
        model_path = os.path.join(model_dir, model_file)
        if os.path.exists(model_path):
            file_size = os.path.getsize(model_path) / 1024  # KB
            logger.info(f"✅ Model file: {model_file} ({file_size:.2f} KB)")
        else:
            logger.error(f"❌ Model file not found: {model_file}")
            all_good = False

    # Checking reports
    report_dir = os.path.join(project_root, "reports")
    report_files = ["final_report.txt"]
    for report_file in report_files:
        report_path = os.path.join(report_dir, report_file)
        if os.path.exists(report_path):
            file_size = os.path.getsize(report_path) / 1024  # KB
            logger.info(f"✅ Report: {report_file} ({file_size:.2f} KB)")

    # Checking figures
    figures_dir = os.path.join(project_root, "reports/figures")
    if os.path.exists(figures_dir):
        figure_files = os.listdir(figures_dir)
        if figure_files:
            logger.info(f"✅ Figures generated: {len(figure_files)} files")
            for fig in figure_files[:5]:  # Showing first 5
                logger.info(f"   - {fig}")
            if len(figure_files) > 5:
                logger.info(f"   ... and {len(figure_files) - 5} more")

    return all_good


def print_summary(success_steps, failed_steps):
    """summary of the pipeline execution"""
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("=" * 60)

    logger.info(f"\n✅ Successful steps: {len(success_steps)}")
    for step in success_steps:
        logger.info(f"   - {step}")

    if failed_steps:
        logger.info(f"\n❌ Failed steps: {len(failed_steps)}")
        for step in failed_steps:
            logger.info(f"   - {step}")
    else:
        logger.info(f"\n✅ All steps completed successfully!")

    logger.info("\n" + "=" * 60)
    logger.info(f"Pipeline finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)


def main():
    """complete pipeline execution"""
    start_time = time.time()
    success_steps = []
    failed_steps = []

    logger.info("=" * 60)
    logger.info("---- 🛒 E-COMMERCE FRAUD DETECTION PIPELINE 🚀 -------")
    logger.info("=" * 60)
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Project root: {get_project_root()}")
    logger.info("=" * 60)

    # Creating directories
    ensure_directories()

    # Checking if dataset exists
    if not check_dataset_exists():
        logger.error("Cannot proceed without dataset. Please download it first.")
        return

    # Step 1: Data Preprocessing
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1/3: DATA PREPROCESSING")
    logger.info("=" * 60)

    if run_script("src/preprocessing.py", "Data Preprocessing", timeout=1800):
        success_steps.append("Data Preprocessing")
    else:
        failed_steps.append("Data Preprocessing")
        print_summary(success_steps, failed_steps)
        return

    # Step 2: Feature Engineering
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2/3: FEATURE ENGINEERING")
    logger.info("=" * 60)

    if run_script("src/feature_engineering.py", "Feature Engineering", timeout=3600):
        success_steps.append("Feature Engineering")
    else:
        failed_steps.append("Feature Engineering")
        print_summary(success_steps, failed_steps)
        return

    # Step 3: Model Training
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3/3: MODEL TRAINING")
    logger.info("=" * 60)

    if run_script("src/train_model.py", "Model Training", timeout=3600):
        success_steps.append("Model Training")
    else:
        failed_steps.append("Model Training")
        print_summary(success_steps, failed_steps)
        return

    # Verifying all outputs
    outputs_ok = verify_outputs()

    # Calculating total execution time
    end_time = time.time()
    total_duration = end_time - start_time
    hours = int(total_duration // 3600)
    minutes = int((total_duration % 3600) // 60)
    seconds = int(total_duration % 60)

    # final summary
    logger.info("\n" + "=" * 60)
    logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 60)
    logger.info(f"\nTotal execution time: {hours}h {minutes}m {seconds}s")

    if outputs_ok:
        logger.info("\n✅ All output files verified!")
    else:
        logger.warning("\n⚠️ Some output files are missing. Check the logs above.")

    logger.info("\n" + "=" * 60)
    logger.info("NEXT STEPS")
    logger.info("=" * 60)
    logger.info("\n1. 📊 Run the interactive dashboard:")
    logger.info("   streamlit run dashboard/app.py")
    logger.info("\n2. 📁 Check generated artifacts:")
    logger.info("   - Models:      ./models/")
    logger.info("   - Reports:     ./reports/")
    logger.info("   - Figures:     ./reports/figures/")
    logger.info("   - Processed data: ./data/processed/")
    logger.info("\n3. 📖 View the final report:")
    logger.info("   cat reports/final_report.txt")
    logger.info("\n4. 🧪 Test live predictions:")
    logger.info("   - Open dashboard")
    logger.info("   - Go to 'Live Prediction' tab")
    logger.info("   - Enter transaction details")

    logger.info("\n" + "=" * 60)
    logger.info("Thank you for using the E-Commerce Fraud Detection Pipeline!")
    logger.info("=" * 60)


def quick_run():
    """function that skips verification for faster execution"""
    logger.info("=" * 60)
    logger.info("🚀 QUICK PIPELINE RUN (without full verification)")
    logger.info("=" * 60)

    scripts = [
        ("src/preprocessing.py", "Data Preprocessing"),
        ("src/feature_engineering.py", "Feature Engineering"),
        ("src/train_model.py", "Model Training")
    ]

    for script, description in scripts:
        if not run_script(script, description, timeout=1800):
            logger.error(f"Pipeline stopped at {description}")
            return

    logger.info("\n✅ Quick pipeline completed!")
    logger.info("\nRun dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Run the E-Commerce Fraud Detection Pipeline')
    parser.add_argument('--quick', action='store_true', help='Run in quick mode (skip verification)')
    parser.add_argument('--step', type=str, choices=['preprocessing', 'feature', 'train', 'all'],
                        default='all', help='Run specific step only')

    args = parser.parse_args()

    if args.quick:
        quick_run()
    elif args.step != 'all':
        # Run a specific step
        step_scripts = {
            'preprocessing': ('src/preprocessing.py', 'Data Preprocessing'),
            'feature': ('src/feature_engineering.py', 'Feature Engineering'),
            'train': ('src/train_model.py', 'Model Training')
        }
        script, description = step_scripts[args.step]
        ensure_directories()
        if args.step == 'preprocessing':
            check_dataset_exists()
        run_script(script, description)
    else:
        main()