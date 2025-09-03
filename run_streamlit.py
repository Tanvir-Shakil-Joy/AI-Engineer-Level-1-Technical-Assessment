import subprocess
import sys
from config import Config

def main():
    Config.validate_config()
    
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
        "--server.port", "8501"
    ])

if __name__ == "__main__":
    main()