"""
API CLIENT EXAMPLES - LSTM BOLLYWOOD PREDICTOR
===============================================

This module demonstrates how to interact with the LSTM API
from Python, JavaScript, cURL, and other clients.

Tool Used: Claude AI
Purpose: API integration examples and documentation
"""

import requests
import json
from typing import Dict, List
import time

# ==================== PYTHON CLIENT EXAMPLES ====================

class BollywoodPredictorClient:
    """Python client for LSTM Bollywood Predictor API."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        """
        Initialize the client.
        
        Args:
            base_url: API base URL
        """
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self) -> Dict:
        """Check API health status."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        response = self.session.get(f"{self.base_url}/model-info")
        response.raise_for_status()
        return response.json()
    
    def predict(self, text: str, num_words: int = 5, 
                temperature: float = 1.0) -> Dict:
        """
        Predict next words.
        
        Args:
            text: Starting text
            num_words: Number of words to predict
            temperature: Sampling temperature (0.1-2.0)
            
        Returns:
            Prediction response
        """
        payload = {
            "text": text,
            "num_words": num_words,
            "temperature": temperature
        }
        response = self.session.post(
            f"{self.base_url}/predict",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def predict_batch(self, requests_list: List[Dict]) -> Dict:
        """
        Process batch predictions.
        
        Args:
            requests_list: List of prediction requests
            
        Returns:
            Batch response with results
        """
        response = self.session.post(
            f"{self.base_url}/predict-batch",
            json=requests_list
        )
        response.raise_for_status()
        return response.json()
    
    def get_examples(self) -> List[str]:
        """Get example starting texts."""
        response = self.session.get(f"{self.base_url}/example-dialogues")
        response.raise_for_status()
        return response.json()["examples"]

# ==================== EXAMPLE USAGE SCENARIOS ====================

def example_1_simple_prediction():
    """Example 1: Simple single prediction."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Simple Single Prediction")
    print("=" * 70)
    
    client = BollywoodPredictorClient()
    
    try:
        result = client.predict(
            text="mere paas bangla",
            num_words=3,
            temperature=1.0
        )
        
        print(f"\nInput Text: '{result['input_text']}'")
        print(f"Predicted: '{result['predicted_words']}'")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Status: {result['status']}")
    except Exception as e:
        print(f"Error: {str(e)}")

def example_2_temperature_effects():
    """Example 2: Effect of temperature on predictions."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Temperature Effects")
    print("=" * 70)
    print("\nDifferent temperature values affect prediction randomness:")
    
    client = BollywoodPredictorClient()
    temperatures = [0.3, 1.0, 2.0]
    
    for temp in temperatures:
        try:
            result = client.predict(
                text="tujhe pyaar",
                num_words=2,
                temperature=temp
            )
            
            label = {
                0.3: "Low (Deterministic)",
                1.0: "Normal (Balanced)",
                2.0: "High (Random)"
            }[temp]
            
            print(f"\nTemperature {temp} ({label}):")
            print(f"  Prediction: '{result['predicted_words']}'")
            print(f"  Confidence: {result['confidence']:.2%}")
        except Exception as e:
            print(f"Error: {str(e)}")

def example_3_batch_processing():
    """Example 3: Batch processing multiple requests."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Batch Processing")
    print("=" * 70)
    
    client = BollywoodPredictorClient()
    
    batch_requests = [
        {"text": "mere paas bangla", "num_words": 2, "temperature": 1.0},
        {"text": "tujhe pyaar", "num_words": 3, "temperature": 1.0},
        {"text": "zindagi ek", "num_words": 3, "temperature": 1.0},
        {"text": "dost tum", "num_words": 2, "temperature": 1.0},
    ]
    
    try:
        result = client.predict_batch(batch_requests)
        
        print(f"\nProcessed {len(result['results'])} requests:\n")
        for i, res in enumerate(result['results'], 1):
            print(f"  {i}. Input: '{res['input_text']}'")
            print(f"     Prediction: '{res['predicted_words']}'")
            print(f"     Confidence: {res['confidence']:.2%}\n")
    except Exception as e:
        print(f"Error: {str(e)}")

def example_4_api_health_and_info():
    """Example 4: Check API health and model info."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: API Health Check & Model Information")
    print("=" * 70)
    
    client = BollywoodPredictorClient()
    
    try:
        # Health check
        health = client.health_check()
        print(f"\n✓ API Health Status:")
        print(f"  Status: {health['status']}")
        print(f"  Model Loaded: {health['model_loaded']}")
        print(f"  Vocab Size: {health['vocab_size']}")
        print(f"  Max Sequence Length: {health['max_sequence_length']}")
        
        # Model info
        info = client.get_model_info()
        print(f"\n✓ Model Information:")
        print(f"  Architecture: {info['architecture']}")
        print(f"  Layers: {len(info['layers'])}")
        print(f"  Total Parameters: {info['parameters']['total_params']:,}")
        print(f"  Optimizer: {info['parameters']['optimizer']}")
        print(f"  Embedding Dimension: {info['embedding_dim']}")
    except Exception as e:
        print(f"Error: {str(e)}")

def example_5_using_examples():
    """Example 5: Get and use example starting texts."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Using Example Dialogues")
    print("=" * 70)
    
    client = BollywoodPredictorClient()
    
    try:
        examples = client.get_examples()
        print(f"\nAvailable example starting texts ({len(examples)}):")
        for i, example in enumerate(examples[:5], 1):
            print(f"  {i}. {example}")
        
        # Use first example
        if examples:
            print(f"\n✓ Using example: '{examples[0]}'")
            result = client.predict(examples[0], num_words=3)
            print(f"  Predicted: '{result['predicted_words']}'")
    except Exception as e:
        print(f"Error: {str(e)}")

# ==================== CURL EXAMPLES ====================

CURL_EXAMPLES = """
# ==================== CURL COMMAND EXAMPLES ====================

# 1. Health Check
curl -X GET http://127.0.0.1:8000/health

# 2. Get Model Information
curl -X GET http://127.0.0.1:8000/model-info

# 3. Simple Prediction
curl -X POST http://127.0.0.1:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "mere paas bangla",
    "num_words": 3,
    "temperature": 1.0
  }'

# 4. Batch Prediction
curl -X POST http://127.0.0.1:8000/predict-batch \\
  -H "Content-Type: application/json" \\
  -d '[
    {"text": "tujhe pyaar", "num_words": 2, "temperature": 1.0},
    {"text": "zindagi ek", "num_words": 3, "temperature": 1.0}
  ]'

# 5. Get Examples
curl -X GET http://127.0.0.1:8000/example-dialogues

# 6. With Different Temperature (More Random)
curl -X POST http://127.0.0.1:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "dost tum",
    "num_words": 4,
    "temperature": 2.0
  }'

# 7. Pretty Print JSON Response
curl -X POST http://127.0.0.1:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"text": "mere paas", "num_words": 2}' | jq
"""

# ==================== JAVASCRIPT EXAMPLES ====================

JAVASCRIPT_EXAMPLES = """
// ==================== JAVASCRIPT/FETCH EXAMPLES ====================

// Example 1: Simple Prediction
async function predict(text, numWords = 5, temperature = 1.0) {
  const response = await fetch('http://127.0.0.1:8000/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      text: text,
      num_words: numWords,
      temperature: temperature
    })
  });
  
  const data = await response.json();
  return data;
}

// Usage
predict('mere paas bangla', 3, 1.0)
  .then(result => {
    console.log('Predicted:', result.predicted_words);
    console.log('Confidence:', result.confidence);
  });

// Example 2: Batch Prediction
async function predictBatch(requests) {
  const response = await fetch('http://127.0.0.1:8000/predict-batch', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(requests)
  });
  
  const data = await response.json();
  return data;
}

// Usage
const batch = [
  {text: 'tujhe pyaar', num_words: 2, temperature: 1.0},
  {text: 'zindagi ek', num_words: 3, temperature: 1.0}
];

predictBatch(batch)
  .then(result => {
    result.results.forEach((r, i) => {
      console.log(`${i+1}. ${r.input_text} -> ${r.predicted_words}`);
    });
  });

// Example 3: Health Check
async function checkHealth() {
  const response = await fetch('http://127.0.0.1:8000/health');
  const data = await response.json();
  console.log('API Status:', data.status);
  console.log('Model Loaded:', data.model_loaded);
}
"""

# ==================== MAIN EXECUTION ====================

def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print("LSTM BOLLYWOOD PREDICTOR - API CLIENT EXAMPLES")
    print("=" * 70)
    
    print(f"\n{Colors.WARNING}Note: Make sure the API server is running!{Colors.ENDC}")
    print("Run: python fastapi_server.py (in another terminal)\n")
    
    try:
        # Run Python examples
        example_1_simple_prediction()
        example_2_temperature_effects()
        example_3_batch_processing()
        example_4_api_health_and_info()
        example_5_using_examples()
        
        # Print curl examples
        print("\n" + "=" * 70)
        print("CURL COMMAND EXAMPLES")
        print("=" * 70)
        print(CURL_EXAMPLES)
        
        # Print JavaScript examples
        print("\n" + "=" * 70)
        print("JAVASCRIPT/FETCH EXAMPLES")
        print("=" * 70)
        print(JAVASCRIPT_EXAMPLES)
        
    except requests.exceptions.ConnectionError:
        print("\n✗ Error: Could not connect to API server!")
        print("Make sure to start the server with: python fastapi_server.py")
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")

# Color codes for output
class Colors:
    WARNING = '\033[93m'
    ENDC = '\033[0m'

if __name__ == "__main__":
    main()
