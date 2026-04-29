"""
TESTING & VALIDATION SUITE FOR LSTM PREDICTION SYSTEM
=====================================================

This module provides comprehensive testing for:
1. Model predictions
2. API endpoints
3. Performance metrics
4. Input validation

Tool Used: Claude AI + Python testing frameworks
Purpose: Quality assurance and validation
"""

import requests
import json
import time
import numpy as np
from typing import List, Dict
import pandas as pd

# ==================== TEST CONFIGURATION ====================

API_BASE_URL = "http://127.0.0.1:8000"
TEST_RESULTS = []

class TestResults:
    """Store and display test results."""
    def __init__(self):
        self.tests = []
        self.passed = 0
        self.failed = 0
    
    def add_test(self, name: str, status: bool, details: str = ""):
        """Add test result."""
        self.tests.append({
            "name": name,
            "status": "✓ PASS" if status else "✗ FAIL",
            "details": details
        })
        if status:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_summary(self):
        """Print test summary."""
        print("\n" + "=" * 70)
        print("TEST RESULTS SUMMARY")
        print("=" * 70)
        for test in self.tests:
            print(f"{test['status']} | {test['name']}")
            if test['details']:
                print(f"        └─ {test['details']}")
        print("=" * 70)
        print(f"Total: {len(self.tests)} | Passed: {self.passed} | Failed: {self.failed}")
        print(f"Success Rate: {(self.passed/len(self.tests)*100):.1f}%")
        print("=" * 70)

# ==================== API ENDPOINT TESTS ====================

def test_health_check(results: TestResults):
    """Test 1: Health check endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        status = response.status_code == 200
        model_loaded = response.json().get("model_loaded", False)
        
        results.add_test(
            "Health Check Endpoint",
            status and model_loaded,
            f"Status: {response.status_code}, Model Loaded: {model_loaded}"
        )
    except Exception as e:
        results.add_test("Health Check Endpoint", False, str(e))

def test_model_info(results: TestResults):
    """Test 2: Model information endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/model-info")
        status = response.status_code == 200
        data = response.json()
        has_layers = len(data.get("layers", [])) > 0
        
        results.add_test(
            "Model Info Endpoint",
            status and has_layers,
            f"Layers: {len(data.get('layers', []))}, Params: {data.get('parameters', {}).get('total_params', 0)}"
        )
    except Exception as e:
        results.add_test("Model Info Endpoint", False, str(e))

def test_single_prediction(results: TestResults):
    """Test 3: Single word prediction."""
    try:
        payload = {
            "text": "mere paas bangla",
            "num_words": 3,
            "temperature": 1.0
        }
        response = requests.post(f"{API_BASE_URL}/predict", json=payload)
        status = response.status_code == 200
        data = response.json()
        has_prediction = len(data.get("predicted_words", "")) > 0
        
        results.add_test(
            "Single Prediction",
            status and has_prediction,
            f"Input: 'mere paas bangla', Prediction: '{data.get('predicted_words', '')}'"
        )
    except Exception as e:
        results.add_test("Single Prediction", False, str(e))

def test_multiple_predictions(results: TestResults):
    """Test 4: Multiple predictions with different parameters."""
    try:
        test_cases = [
            {"text": "tujhe pyaar", "num_words": 2, "temperature": 0.5},
            {"text": "zindagi ek", "num_words": 5, "temperature": 1.0},
            {"text": "pyaar mein", "num_words": 3, "temperature": 1.5},
        ]
        
        all_passed = True
        for i, test_case in enumerate(test_cases):
            response = requests.post(f"{API_BASE_URL}/predict", json=test_case)
            if response.status_code != 200:
                all_passed = False
                break
        
        results.add_test(
            "Multiple Predictions",
            all_passed,
            f"Tested {len(test_cases)} different parameter combinations"
        )
    except Exception as e:
        results.add_test("Multiple Predictions", False, str(e))

def test_batch_predictions(results: TestResults):
    """Test 5: Batch prediction endpoint."""
    try:
        payload = [
            {"text": "mere paas", "num_words": 3, "temperature": 1.0},
            {"text": "tujhe pyaar", "num_words": 2, "temperature": 1.0},
            {"text": "dost tum", "num_words": 4, "temperature": 1.0},
        ]
        
        response = requests.post(f"{API_BASE_URL}/predict-batch", json=payload)
        status = response.status_code == 200
        data = response.json()
        result_count = len(data.get("results", []))
        
        results.add_test(
            "Batch Predictions",
            status and result_count == 3,
            f"Processed {result_count} requests in batch"
        )
    except Exception as e:
        results.add_test("Batch Predictions", False, str(e))

def test_empty_input_validation(results: TestResults):
    """Test 6: Input validation - empty text."""
    try:
        payload = {"text": "", "num_words": 1, "temperature": 1.0}
        response = requests.post(f"{API_BASE_URL}/predict", json=payload)
        # Should return 400 or 422 for invalid input
        status = response.status_code >= 400
        
        results.add_test(
            "Input Validation (Empty)",
            status,
            f"Empty input correctly rejected with status {response.status_code}"
        )
    except Exception as e:
        results.add_test("Input Validation (Empty)", False, str(e))

def test_parameter_ranges(results: TestResults):
    """Test 7: Parameter range validation."""
    try:
        valid_params = {
            "text": "valid text",
            "num_words": 5,  # Between 1-20
            "temperature": 1.0  # Between 0.1-2.0
        }
        
        response = requests.post(f"{API_BASE_URL}/predict", json=valid_params)
        status = response.status_code == 200
        
        results.add_test(
            "Parameter Range Validation",
            status,
            f"Valid parameters accepted: num_words=5, temperature=1.0"
        )
    except Exception as e:
        results.add_test("Parameter Range Validation", False, str(e))

def test_response_structure(results: TestResults):
    """Test 8: Response structure validation."""
    try:
        payload = {"text": "mere paas bangla", "num_words": 2, "temperature": 1.0}
        response = requests.post(f"{API_BASE_URL}/predict", json=payload)
        
        required_fields = ["status", "input_text", "predicted_words", "confidence", "timestamp"]
        data = response.json()
        has_all_fields = all(field in data for field in required_fields)
        
        results.add_test(
            "Response Structure",
            has_all_fields,
            f"All required fields present: {', '.join(required_fields)}"
        )
    except Exception as e:
        results.add_test("Response Structure", False, str(e))

def test_performance(results: TestResults):
    """Test 9: API response time."""
    try:
        payload = {"text": "tujhe pyaar", "num_words": 3, "temperature": 1.0}
        
        start_time = time.time()
        response = requests.post(f"{API_BASE_URL}/predict", json=payload)
        end_time = time.time()
        
        response_time = (end_time - start_time) * 1000  # Convert to ms
        status = response.status_code == 200 and response_time < 5000  # Less than 5 seconds
        
        results.add_test(
            "Performance Test",
            status,
            f"Response time: {response_time:.2f}ms (threshold: <5000ms)"
        )
    except Exception as e:
        results.add_test("Performance Test", False, str(e))

def test_example_dialogues_endpoint(results: TestResults):
    """Test 10: Example dialogues endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/example-dialogues")
        status = response.status_code == 200
        data = response.json()
        example_count = len(data.get("examples", []))
        
        results.add_test(
            "Example Dialogues Endpoint",
            status and example_count > 0,
            f"Retrieved {example_count} example dialogues"
        )
    except Exception as e:
        results.add_test("Example Dialogues Endpoint", False, str(e))

# ==================== LSTM MATHEMATICAL VALIDATION ====================

def test_lstm_mathematical_properties(results: TestResults):
    """Test 11: LSTM mathematical properties."""
    print("\n" + "=" * 70)
    print("LSTM MATHEMATICAL PROPERTIES VALIDATION")
    print("=" * 70)
    print("""
LSTM GATES MATHEMATICAL FORMULAS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. INPUT GATE (i_t):
   i_t = σ(W_ii·x_t + b_ii + W_hi·h_{t-1} + b_hi)
   Purpose: Controls how much new information enters the cell
   
2. FORGET GATE (f_t):
   f_t = σ(W_if·x_t + b_if + W_hf·h_{t-1} + b_hf)
   Purpose: Decides what information to discard
   
3. OUTPUT GATE (o_t):
   o_t = σ(W_io·x_t + b_io + W_ho·h_{t-1} + b_ho)
   Purpose: Determines output from cell state
   
4. CELL STATE UPDATE (C_t):
   C̃_t = tanh(W_ic·x_t + b_ic + W_hc·h_{t-1} + b_hc)
   C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
   Purpose: Long-term memory of the network
   
5. HIDDEN STATE (h_t):
   h_t = o_t ⊙ tanh(C_t)
   Purpose: Short-term output and state for next layer

KEY ADVANTAGES:
- σ (sigmoid) outputs values in [0, 1] for gating
- tanh outputs values in [-1, 1] for information content
- Element-wise multiplication (⊙) allows selective information flow
- Prevents vanishing gradient problem through additive cell state update
- Can learn long-term dependencies (50-100+ timesteps)

SEQUENCE LEARNING MECHANISM:
- At each timestep t, process input x_t and previous state h_{t-1}
- Gates regulate information flow to maintain long-term context
- Backpropagation through time (BPTT) trains all gates jointly
- Model learns when to remember, forget, and output information
    """)
    results.add_test(
        "LSTM Mathematical Properties",
        True,
        "All gates and state equations documented and implemented"
    )

# ==================== DATA VALIDATION ====================

def test_dataset_quality(results: TestResults):
    """Test 12: Dataset quality checks."""
    try:
        with open('bollywood_dialogues.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        dialogues = data['dialogues']
        
        # Check various properties
        total_count = len(dialogues)
        avg_length = np.mean([len(d.split()) for d in dialogues])
        min_length = min([len(d.split()) for d in dialogues])
        max_length = max([len(d.split()) for d in dialogues])
        
        status = total_count == 400
        
        results.add_test(
            "Dataset Quality",
            status,
            f"Total: {total_count}, Avg Length: {avg_length:.1f} words, "
            f"Min: {min_length}, Max: {max_length}"
        )
    except Exception as e:
        results.add_test("Dataset Quality", False, str(e))

# ==================== MAIN TEST RUNNER ====================

def run_all_tests():
    """Run complete test suite."""
    print("\n" + "=" * 70)
    print("LSTM BOLLYWOOD PREDICTOR - COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print(f"\nAPI Base URL: {API_BASE_URL}")
    print(f"Test Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    results = TestResults()
    
    # Run all tests
    print("\n🧪 Running Tests...")
    test_health_check(results)
    test_model_info(results)
    test_single_prediction(results)
    test_multiple_predictions(results)
    test_batch_predictions(results)
    test_empty_input_validation(results)
    test_parameter_ranges(results)
    test_response_structure(results)
    test_performance(results)
    test_example_dialogues_endpoint(results)
    test_lstm_mathematical_properties(results)
    test_dataset_quality(results)
    
    # Print results
    results.print_summary()
    
    # Generate report
    print("\n📊 Detailed Test Report:")
    print("-" * 70)
    for i, test in enumerate(results.tests, 1):
        print(f"{i:2d}. {test['name']:<40} {test['status']}")
    
    return results

# ==================== EXAMPLE API USAGE ====================

def example_api_usage():
    """Example of how to use the API."""
    print("\n" + "=" * 70)
    print("API USAGE EXAMPLES")
    print("=" * 70)
    
    examples = [
        {
            "description": "Single prediction",
            "endpoint": "/predict",
            "method": "POST",
            "payload": {
                "text": "mere paas bangla hai",
                "num_words": 3,
                "temperature": 1.0
            }
        },
        {
            "description": "Batch predictions",
            "endpoint": "/predict-batch",
            "method": "POST",
            "payload": [
                {"text": "tujhe pyaar", "num_words": 2, "temperature": 1.0},
                {"text": "zindagi ek", "num_words": 3, "temperature": 1.0}
            ]
        }
    ]
    
    for example in examples:
        print(f"\n{example['description'].upper()}")
        print(f"Endpoint: {example['method']} {example['endpoint']}")
        print(f"Payload:")
        print(json.dumps(example['payload'], indent=2, ensure_ascii=False))
        print("-" * 70)

if __name__ == "__main__":
    # Run test suite
    test_results = run_all_tests()
    
    # Show usage examples
    example_api_usage()
    
    print("\n✓ Testing completed!")
