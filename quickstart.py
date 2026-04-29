#!/usr/bin/env python3
"""
QUICK START SCRIPT FOR LSTM BOLLYWOOD PREDICTOR
================================================

This script sets up and runs the complete system.
Usage: python quickstart.py

Tool Used: Claude AI
Purpose: Automation and orchestration
"""

import os
import sys
import time
import subprocess
import json

class Colors:
    """ANSI color codes for terminal output."""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_header():
    """Print project header."""
    print(f"\n{Colors.HEADER}{Colors.BOLD}")
    print("=" * 70)
    print("  LSTM BOLLYWOOD DIALOGUE PREDICTOR - QUICK START")
    print("=" * 70)
    print(f"{Colors.ENDC}\n")

def print_step(step_num, title):
    """Print step header."""
    print(f"{Colors.OKBLUE}[Step {step_num}] {title}{Colors.ENDC}")

def print_success(message):
    """Print success message."""
    print(f"{Colors.OKGREEN}✓ {message}{Colors.ENDC}")

def print_warning(message):
    """Print warning message."""
    print(f"{Colors.WARNING}⚠ {message}{Colors.ENDC}")

def print_error(message):
    """Print error message."""
    print(f"{Colors.FAIL}✗ {message}{Colors.ENDC}")

def check_python_version():
    """Check Python version."""
    print_step(1, "Checking Python Version")
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print_error(f"Python 3.8+ required, found {version_str}")
        return False
    
    print_success(f"Python {version_str} detected")
    return True

def check_dependencies():
    """Check if required packages are installed."""
    print_step(2, "Checking Dependencies")
    
    required_packages = [
        ('tensorflow', 'TensorFlow'),
        ('fastapi', 'FastAPI'),
        ('uvicorn', 'Uvicorn'),
        ('pydantic', 'Pydantic'),
        ('requests', 'Requests'),
        ('numpy', 'NumPy'),
    ]
    
    missing = []
    for package_name, display_name in required_packages:
        try:
            __import__(package_name)
            print_success(f"{display_name} installed")
        except ImportError:
            print_warning(f"{display_name} not found")
            missing.append(package_name)
    
    if missing:
        print(f"\n{Colors.WARNING}Install missing packages with:{Colors.ENDC}")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    return True

def create_dataset():
    """Create Bollywood dialogue dataset."""
    print_step(3, "Creating Dataset")
    
    try:
        # Check if dataset already exists
        if os.path.exists('bollywood_dialogues.json'):
            print_success("Dataset already exists")
            return True
        
        print("Generating 400 Bollywood dialogues...")
        
        # Import and run dataset creation
        from bollywood_dataset import create_dataset as create_ds
        
        output_path = create_ds()
        print_success(f"Dataset created: {output_path}")
        return True
    
    except Exception as e:
        print_error(f"Failed to create dataset: {str(e)}")
        return False

def train_model():
    """Train LSTM model."""
    print_step(4, "Training LSTM Model")
    
    try:
        # Check if model already exists
        if os.path.exists('lstm_model.h5'):
            print_success("Model already trained")
            return True
        
        print("Training LSTM model (this may take 2-5 minutes)...")
        print(f"{Colors.OKCYAN}Monitor the training progress below:{Colors.ENDC}\n")
        
        # Import and run model training
        from lstm_model import main
        
        main()
        print_success("Model trained successfully")
        return True
    
    except Exception as e:
        print_error(f"Failed to train model: {str(e)}")
        return False

def start_api_server():
    """Start FastAPI server."""
    print_step(5, "Starting API Server")
    
    print(f"\n{Colors.BOLD}FastAPI Server Configuration:{Colors.ENDC}")
    print(f"  Host: 127.0.0.1")
    print(f"  Port: 8000")
    print(f"  URL: http://127.0.0.1:8000")
    print(f"  Docs: http://127.0.0.1:8000/docs")
    
    print(f"\n{Colors.OKCYAN}Starting server...{Colors.ENDC}\n")
    
    try:
        # Run FastAPI server
        subprocess.run([
            sys.executable, '-m', 'uvicorn',
            'fastapi_server:app',
            '--host', '127.0.0.1',
            '--port', '8000',
            '--reload'
        ])
    except KeyboardInterrupt:
        print_warning("Server stopped by user")
    except Exception as e:
        print_error(f"Failed to start server: {str(e)}")

def run_tests():
    """Run test suite."""
    print_step(6, "Running Tests")
    
    try:
        print("Running comprehensive test suite...\n")
        
        sys.path.insert(0, '.')
        from test_api import run_all_tests
        
        results = run_all_tests()
        
        if results.failed == 0:
            print_success(f"All {results.passed} tests passed!")
        else:
            print_warning(f"{results.failed} tests failed, {results.passed} passed")
        
        return results.failed == 0
    
    except Exception as e:
        print_error(f"Failed to run tests: {str(e)}")
        return False

def print_next_steps():
    """Print next steps and usage instructions."""
    print(f"\n{Colors.BOLD}{Colors.OKBLUE}")
    print("=" * 70)
    print("  SETUP COMPLETE! 🎉")
    print("=" * 70)
    print(f"{Colors.ENDC}")
    
    print(f"\n{Colors.BOLD}Available Commands:{Colors.ENDC}")
    print(f"""
1. {Colors.OKGREEN}Start API Server:{Colors.ENDC}
   python fastapi_server.py
   
2. {Colors.OKGREEN}Run Tests:{Colors.ENDC}
   python test_api.py
   
3. {Colors.OKGREEN}Interactive API Docs:{Colors.ENDC}
   Open: http://127.0.0.1:8000/docs
   
4. {Colors.OKGREEN}Get Example Inputs:{Colors.ENDC}
   curl http://127.0.0.1:8000/example-dialogues

5. {Colors.OKGREEN}Make a Prediction:{Colors.ENDC}
   curl -X POST http://127.0.0.1:8000/predict \\
     -H "Content-Type: application/json" \\
     -d '{{"text": "mere paas bangla", "num_words": 3, "temperature": 1.0}}'
    """)
    
    print(f"\n{Colors.BOLD}Project Files:{Colors.ENDC}")
    print(f"""
- bollywood_dataset.py  : Dataset creation
- lstm_model.py         : Model implementation & training
- fastapi_server.py     : API server
- test_api.py           : Test suite
- README.md             : Complete documentation
- requirements.txt      : Python dependencies
    """)
    
    print(f"\n{Colors.BOLD}Model Information:{Colors.ENDC}")
    print(f"""
- Architecture: Stacked LSTM (128+128 units)
- Embedding: 100 dimensions
- Vocabulary: 5000 words
- Dataset: 400 Bollywood dialogues
- Parameters: ~850K
    """)

def main():
    """Main setup workflow."""
    print_header()
    
    # Step 1: Check Python version
    if not check_python_version():
        return False
    
    # Step 2: Check dependencies
    if not check_dependencies():
        print(f"\n{Colors.WARNING}Install dependencies and run again:{Colors.ENDC}")
        print(f"  pip install -r requirements.txt")
        return False
    
    # Step 3: Create dataset
    if not create_dataset():
        return False
    
    # Step 4: Train model
    if not train_model():
        return False
    
    print_next_steps()
    
    # Step 5: Offer to start server
    print(f"\n{Colors.BOLD}Ready to start API server?{Colors.ENDC}")
    response = input("Enter 'y' to start server, or 'n' to skip: ").lower()
    
    if response == 'y':
        start_api_server()
    else:
        print_success("Setup complete! Run 'python fastapi_server.py' to start the server.")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print_warning("\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print_error(f"Unexpected error: {str(e)}")
        sys.exit(1)
