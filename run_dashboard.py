"""
Direct Streamlit Dashboard Runner
Run this file to launch the fraud detection dashboard directly
No terminal commands needed!
"""

import os
import sys
import webbrowser
import time
import subprocess
import threading
import socket
from pathlib import Path

# ANSI colors for terminal output (optional)
GREEN = '\033[92m'
BLUE = '\033[94m'
YELLOW = '\033[93m'
RED = '\033[91m'
BOLD = '\033[1m'
END = '\033[0m'


def print_color(text, color=GREEN, bold=False):
    """Printing colored text"""
    if bold:
        print(f"{BOLD}{color}{text}{END}")
    else:
        print(f"{color}{text}{END}")


def is_port_available(port):
    """Checking if a port is available"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('localhost', port))
            return True
        except socket.error:
            return False


def find_available_port(start_port=8501, max_attempts=10):
    """Finding an available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        if is_port_available(port):
            return port
    return None


def open_browser(url, delay=2):
    """Opening browser after a delay"""
    time.sleep(delay)
    print_color(f"\n🌐 Opening browser automatically...", BLUE)
    webbrowser.open(url)


def check_dependencies():
    """Checking if all required dependencies are installed"""
    required_packages = ['streamlit', 'pandas', 'numpy', 'plotly', 'joblib']
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    return missing_packages


def install_missing_packages(packages):
    """Installing missing packages automatically"""
    if not packages:
        return True

    print_color(f"\n📦 Installing missing packages: {', '.join(packages)}", YELLOW)

    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print_color(f"   ✅ Installed: {package}", GREEN)
        except subprocess.CalledProcessError:
            print_color(f"   ❌ Failed to install: {package}", RED)
            return False

    return True


def check_model_files():
    """Checking if model files exist"""
    model_dir = Path("models")
    required_files = [
        model_dir / "fraud_model.pkl",
        model_dir / "scaler.pkl",
        model_dir / "feature_columns.pkl"
    ]

    missing_files = []
    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(file_path.name)

    return missing_files


def check_data_files():
    """Checking if data files exist"""
    data_dir = Path("data/processed")
    required_files = [
        data_dir / "labeled_data.csv"
    ]

    missing_files = []
    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(file_path.name)

    return missing_files


def print_header():
    """Printing beautiful header"""
    print_color("=" * 60, BLUE, bold=True)
    print_color("🛒 E-COMMERCE FRAUD DETECTION DASHBOARD", BLUE, bold=True)
    print_color("=" * 60, BLUE, bold=True)
    print()


def print_status(message, status="info"):
    """Printing status message"""
    if status == "success":
        print_color(f"✅ {message}", GREEN)
    elif status == "error":
        print_color(f"❌ {message}", RED)
    elif status == "warning":
        print_color(f"⚠️  {message}", YELLOW)
    elif status == "info":
        print_color(f"ℹ️  {message}", BLUE)


def run_dashboard():
    """Main function to run the dashboard"""
    print_header()

    # Get the directory where this script is located
    script_dir = Path(__file__).parent.absolute()
    dashboard_path = script_dir / "dashboard" / "app.py"

    # Changing to script directory
    os.chdir(script_dir)
    print_status(f"Working directory: {script_dir}", "info")

    # Checking if dashboard file exists
    if not dashboard_path.exists():
        print_status(f"Dashboard file not found: {dashboard_path}", "error")
        print_status("Creating dashboard directory and file...", "warning")

        # Creating dashboard directory
        dashboard_dir = script_dir / "dashboard"
        dashboard_dir.mkdir(exist_ok=True)

        # Creating a basic dashboard file if it doesn't exist
        if not dashboard_path.exists():
            print_status("Please ensure dashboard/app.py exists", "error")
            return False

    print_status(f"Dashboard script: {dashboard_path}", "success")

    # Checking dependencies
    print()
    print_status("Checking dependencies...", "info")
    missing_packages = check_dependencies()

    if missing_packages:
        print_status(f"Missing packages: {', '.join(missing_packages)}", "warning")
        if not install_missing_packages(missing_packages):
            print_status("Failed to install dependencies", "error")
            return False
    else:
        print_status("All dependencies installed", "success")

    # Checking model files
    print()
    print_status("Checking model files...", "info")
    missing_models = check_model_files()

    if missing_models:
        print_status(f"Missing model files: {', '.join(missing_models)}", "warning")
        print_status("Please run the pipeline first to train models", "info")
        print_status("You can run: python run_pipeline.py", "info")

        # Asking user if they want to continue anyway
        response = input("\nContinue anyway? (y/n): ").lower()
        if response != 'y':
            return False
    else:
        print_status("Model files found", "success")

    # Checking data files
    print()
    print_status("Checking data files...", "info")
    missing_data = check_data_files()

    if missing_data:
        print_status(f"Missing data files: {', '.join(missing_data)}", "warning")
        print_status("Dashboard may have limited functionality", "warning")
    else:
        print_status("Data files found", "success")

    # Finding available port
    print()
    print_status("Finding available port...", "info")
    port = find_available_port()

    if not port:
        print_status("No available ports found", "error")
        return False

    print_status(f"Using port: {port}", "success")

    # Constructing the URL
    url = f"http://localhost:{port}"

    # Printing beautiful box
    print()
    print_color("┌" + "─" * 58 + "┐", GREEN)
    print_color(f"│ {'🚀 DASHBOARD READY TO LAUNCH':^56} │", GREEN, bold=True)
    print_color("├" + "─" * 58 + "┤", GREEN)
    print_color(f"│ {'📊 URL:':<15} {url:<39} │", GREEN)
    print_color(f"│ {'📁 Dashboard:':<15} {str(dashboard_path.name):<39} │", GREEN)
    print_color(f"│ {'⚙️  Port:':<15} {port:<39} │", GREEN)
    print_color("└" + "─" * 58 + "┘", GREEN)
    print()

    # Open browser in a separate thread
    threading.Thread(target=open_browser, args=(url,), daemon=True).start()

    print_color("Press Ctrl+C to stop the dashboard", YELLOW)
    print_color("-" * 60, BLUE)
    print()

    try:
        # Run streamlit
        cmd = [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_path),
            "--server.port", str(port),
            "--server.address", "localhost",
            "--server.headless", "false",
            "--browser.serverAddress", "localhost",
            "--theme.primaryColor", "#FF4B4B",
            "--theme.backgroundColor", "#FFFFFF",
            "--theme.secondaryBackgroundColor", "#F0F2F6",
            "--theme.textColor", "#31333F",
            "--theme.font", "sans serif"
        ]

        # Run the process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )

        # Stream the output
        for line in process.stdout:
            if "You can now view your Streamlit app in your browser" in line:
                print_color(f"  {line.strip()}", GREEN)
            elif "Network URL:" in line or "External URL:" in line:
                print_color(f"  {line.strip()}", BLUE)
            elif "Error:" in line or "error:" in line.lower():
                print_color(f"  {line.strip()}", RED)
            else:
                print(f"  {line.strip()}")

        process.wait()

    except KeyboardInterrupt:
        print()
        print_color("\n👋 Dashboard stopped by user", YELLOW)
    except Exception as e:
        print_color(f"\n❌ Error running dashboard: {e}", RED)
        return False

    return True


def create_desktop_shortcut():
    """Creating a desktop shortcut (Windows) or launcher (Linux/Mac)"""
    script_dir = Path(__file__).parent.absolute()

    if sys.platform == "win32":
        # Windows shortcut
        try:
            import winshell
            from win32com.client import Dispatch

            desktop = winshell.desktop()
            shortcut_path = os.path.join(desktop, "Fraud Detection Dashboard.lnk")

            shell = Dispatch('WScript.Shell')
            shortcut = shell.CreateShortCut(shortcut_path)
            shortcut.TargetPath = sys.executable
            shortcut.Arguments = f'"{__file__}"'
            shortcut.WorkingDirectory = str(script_dir)
            shortcut.IconLocation = sys.executable
            shortcut.Description = "Launch E-Commerce Fraud Detection Dashboard"
            shortcut.Save()

            print_status(f"Desktop shortcut created: {shortcut_path}", "success")
            return True
        except:
            print_status("Could not create desktop shortcut", "warning")
            return False

    elif sys.platform == "darwin":  # macOS
        #  .command file
        launcher_path = os.path.expanduser("~/Desktop/Fraud_Detection_Dashboard.command")
        with open(launcher_path, 'w') as f:
            f.write(f"""#!/bin/bash
cd "{script_dir}"
{sys.executable} run_dashboard.py
""")
        os.chmod(launcher_path, 0o755)
        print_status(f"Launcher created: {launcher_path}", "success")
        return True

    else:  # Linux
        # .desktop file
        desktop_path = os.path.expanduser("~/Desktop/fraud_detection.desktop")
        with open(desktop_path, 'w') as f:
            f.write(f"""[Desktop Entry]
Version=1.0
Type=Application
Name=Fraud Detection Dashboard
Comment=Launch E-Commerce Fraud Detection Dashboard
Exec={sys.executable} {__file__}
Path={script_dir}
Terminal=true
Categories=Development;
""")
        os.chmod(desktop_path, 0o755)
        print_status(f"Desktop launcher created: {desktop_path}", "success")
        return True


if __name__ == "__main__":
    # command line arguments
    import argparse

    parser = argparse.ArgumentParser(description='Run Fraud Detection Dashboard')
    parser.add_argument('--create-shortcut', action='store_true',
                        help='Create desktop shortcut and exit')
    parser.add_argument('--no-browser', action='store_true',
                        help='Do not open browser automatically')

    args = parser.parse_args()

    if args.create_shortcut:
        create_desktop_shortcut()
        sys.exit(0)

    # Run the dashboard
    success = run_dashboard()

    if not success:
        print_color("\nPress Enter to exit...", YELLOW)
        input()

    sys.exit(0 if success else 1)