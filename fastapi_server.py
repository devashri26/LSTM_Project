"""
FASTAPI DEPLOYMENT FOR LSTM SEQUENCE PREDICTOR
=================================================
REST API for serving the LSTM model for real-time predictions.

Features:
- RESTful endpoints for prediction
- Input validation with Pydantic
- Request/Response documentation
- Error handling
- CORS support for cross-origin requests

Tool Used: Claude AI + FastAPI
Purpose: API development and integration
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import json
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import logging
from datetime import datetime
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="LSTM Bollywood Dialogue Predictor API",
    description="REST API for predicting next words in Bollywood movie dialogues",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
model = None
tokenizer = None
max_length = 20
vocab_size = 5000

# ==================== DATA MODELS ====================

class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    text: str = Field(
        ..., 
        min_length=1, 
        max_length=200,
        description="Starting text for prediction"
    )
    num_words: int = Field(
        default=5, 
        ge=1, 
        le=20,
        description="Number of words to predict (1-20)"
    )
    temperature: float = Field(
        default=1.0, 
        ge=0.1, 
        le=2.0,
        description="Sampling temperature (0.1=deterministic, 2.0=random)"
    )

class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    status: str = Field(description="Request status")
    input_text: str = Field(description="Input text provided")
    predicted_words: str = Field(description="Predicted next words")
    confidence: float = Field(description="Prediction confidence (0-1)")
    timestamp: str = Field(description="Response timestamp")

class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    vocab_size: int
    max_sequence_length: int
    timestamp: str

class ModelInfo(BaseModel):
    """Response model for model information."""
    architecture: str
    layers: List[str]
    parameters: dict
    vocab_size: int
    embedding_dim: int

# ==================== MODEL LOADING ====================

def load_lstm_model():
    """Load the trained LSTM model and tokenizer."""
    global model, tokenizer
    
    try:
        logger.info("Loading LSTM model...")
        model = load_model('lstm_model.h5')
        
        logger.info("Loading tokenizer...")
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        logger.info("✓ Model and tokenizer loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

# ==================== PREDICTION LOGIC ====================

def predict_next_words(input_text: str, num_words: int, temperature: float) -> tuple:
    """
    Predict next words using the LSTM model.
    
    PROCESS:
    1. Tokenize input text to integer sequence
    2. Pad sequence to max_length
    3. Generate predictions for each new word
    4. Apply temperature sampling for diversity
    5. Convert indices back to words
    6. Return predictions and confidence
    
    Args:
        input_text: Starting text
        num_words: Number of words to predict
        temperature: Sampling temperature
        
    Returns:
        tuple: (predicted_words, confidence_score)
    """
    try:
        predicted_words = []
        current_text = input_text
        confidences = []
        
        word_index = tokenizer.word_index
        index_word = {v: k for k, v in word_index.items()}
        
        for i in range(num_words):
            # Tokenize current text
            seq = tokenizer.texts_to_sequences([current_text])[0]
            seq = pad_sequences([seq], maxlen=max_length, padding='pre')
            
            # Get model predictions
            pred = model.predict(seq, verbose=0)[0]
            
            # Store raw prediction
            max_confidence = np.max(pred)
            confidences.append(float(max_confidence))
            
            # Apply temperature
            if temperature != 1.0:
                pred = np.log(pred + 1e-10) / temperature
                pred = np.exp(pred) / np.sum(np.exp(pred))
            
            # Get next word (argmax for deterministic)
            next_word_idx = np.argmax(pred)
            
            # Stop if OOV token
            if next_word_idx == 0 or next_word_idx >= len(index_word):
                break
            
            next_word = index_word.get(next_word_idx, "<UNK>")
            predicted_words.append(next_word)
            current_text += " " + next_word
        
        # Average confidence
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return " ".join(predicted_words), float(avg_confidence)
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise

# ==================== API ENDPOINTS ====================

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    logger.info("Starting up API server...")
    if load_lstm_model():
        logger.info("✓ API ready for predictions")
    else:
        logger.error("✗ Failed to load model")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Status of the API and model
    """
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        vocab_size=vocab_size,
        max_sequence_length=max_length,
        timestamp=datetime.now().isoformat()
    )

@app.get("/model-info", response_model=ModelInfo)
async def get_model_info():
    """
    Get detailed information about the LSTM model.
    
    Returns:
        Model architecture and parameters
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    layers_info = []
    for layer in model.layers:
        layers_info.append(f"{layer.name} ({layer.__class__.__name__})")
    
    return ModelInfo(
        architecture="Sequential LSTM Neural Network",
        layers=layers_info,
        parameters={
            "total_params": int(model.count_params()),
            "trainable_params": int(sum([int(np.prod(w.shape)) for w in model.trainable_weights])),
            "optimizer": "Adam",
            "loss_function": "sparse_categorical_crossentropy"
        },
        vocab_size=int(vocab_size),
        embedding_dim=100
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict next words in a sequence.
    
    **LSTM Mathematical Process:**
    1. Embedding: Convert tokens to dense vectors
    2. LSTM Forward Pass:
       - Input Gate: i_t = σ(W_ii*x_t + W_hi*h_{t-1} + b_i)
       - Forget Gate: f_t = σ(W_if*x_t + W_hf*h_{t-1} + b_f)
       - Output Gate: o_t = σ(W_io*x_t + W_ho*h_{t-1} + b_o)
       - Cell State: C_t = f_t⊙C_{t-1} + i_t⊙tanh(W_ic*x_t + W_hc*h_{t-1})
       - Hidden State: h_t = o_t⊙tanh(C_t)
    3. Dense Layer: Feature transformation
    4. Softmax: Probability distribution over vocabulary
    
    Args:
        request: Prediction request with text and parameters
        
    Returns:
        Prediction with confidence score
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if tokenizer is None:
        raise HTTPException(status_code=503, detail="Tokenizer not loaded")
    
    try:
        logger.info(f"Prediction request: '{request.text[:50]}...'")
        
        # Validate input
        if len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Input text cannot be empty")
        
        # Generate predictions
        predicted_text, confidence = predict_next_words(
            request.text.lower(),
            request.num_words,
            request.temperature
        )
        
        logger.info(f"Prediction complete: confidence={confidence:.4f}")
        
        return PredictionResponse(
            status="success",
            input_text=request.text,
            predicted_words=predicted_text,
            confidence=confidence,
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(requests: List[PredictionRequest]):
    """
    Process multiple prediction requests in batch.
    
    Args:
        requests: List of prediction requests
        
    Returns:
        List of predictions
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        for req in requests:
            predicted_text, confidence = predict_next_words(
                req.text.lower(),
                req.num_words,
                req.temperature
            )
            results.append({
                "input_text": req.text,
                "predicted_words": predicted_text,
                "confidence": confidence,
                "timestamp": datetime.now().isoformat()
            })
        
        return {"status": "success", "results": results}
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/example-dialogues")
async def get_example_dialogues():
    """Get example Bollywood dialogues for testing."""
    examples = [
        "mere paas bangla hai",
        "ab jo bhi hoga",
        "tujhe pyaar",
        "zindagi ek safar",
        "pyaar mein",
        "dost tum mere",
        "dil mein sukoon",
        "sapne dekho"
    ]
    
    return {
        "status": "success",
        "examples": examples,
        "description": "Use these as starting text for predictions"
    }

@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "name": "LSTM Bollywood Dialogue Predictor API",
        "version": "1.0.0",
        "description": "REST API for sequence prediction using LSTM",
        "endpoints": {
            "GET /health": "Health check",
            "GET /model-info": "Get model information",
            "POST /predict": "Predict next words",
            "POST /predict-batch": "Batch predictions",
            "GET /example-dialogues": "Get example inputs",
            "GET /docs": "API documentation (Swagger UI)",
            "GET /redoc": "API documentation (ReDoc)"
        },
        "technology_stack": {
            "deep_learning": "TensorFlow/Keras",
            "model": "LSTM (Long Short-Term Memory)",
            "api_framework": "FastAPI",
            "documentation": "OpenAPI 3.0"
        }
    }

# ==================== ERROR HANDLERS ====================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return {
        "status": "error",
        "detail": exc.detail,
        "timestamp": datetime.now().isoformat()
    }

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return {
        "status": "error",
        "detail": "Internal server error",
        "timestamp": datetime.now().isoformat()
    }

# ==================== MAIN ====================

if __name__ == "__main__":
    print("=" * 60)
    print("LSTM BOLLYWOOD DIALOGUE PREDICTOR - FASTAPI SERVER")
    print("=" * 60)
    print("\n📍 Starting FastAPI server...")
    print("   📊 Model: LSTM Neural Network")
    print("   📚 Dataset: Bollywood Dialogues (400 samples)")
    print("   🔗 API Framework: FastAPI")
    print("   📖 Docs: http://127.0.0.1:8000/docs")
    print("\n✓ Server running on http://127.0.0.1:8000")
    print("=" * 60)
    
    # Run server
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
