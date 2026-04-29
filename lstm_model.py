"""
LSTM-BASED SEQUENCE PREDICTION MODEL
=====================================
Implements an LSTM model for predicting next word in Bollywood dialogues.

MATHEMATICAL MODEL EXPLANATION:
===============================

1. LSTM GATES OVERVIEW:
   LSTM uses four main gates to control information flow:
   
   a) INPUT GATE (i_t):
      - Decides which new information to add to cell state
      - Formula: i_t = σ(W_ii * x_t + b_ii + W_hi * h_{t-1} + b_hi)
      - σ is sigmoid activation (0 to 1)
      
   b) FORGET GATE (f_t):
      - Decides which information to discard from cell state
      - Formula: f_t = σ(W_if * x_t + b_if + W_hf * h_{t-1} + b_hf)
      - Output between 0 (forget) and 1 (remember)
      
   c) OUTPUT GATE (o_t):
      - Decides what information to output as hidden state
      - Formula: o_t = σ(W_io * x_t + b_io + W_ho * h_{t-1} + b_ho)
      
   d) CELL STATE (C_t) UPDATE:
      - New candidate values: C̃_t = tanh(W_ic * x_t + b_ic + W_hc * h_{t-1} + b_hc)
      - Updated cell state: C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
      - ⊙ represents element-wise multiplication (Hadamard product)

2. HIDDEN STATE (h_t):
   - Output of LSTM cell
   - Formula: h_t = o_t ⊙ tanh(C_t)
   - Passed to next layer or prediction layer

3. SEQUENCE LEARNING:
   - Process sequences of tokens (words)
   - At each timestep t, use previous hidden state h_{t-1} and current input x_t
   - Maintain cell state C_t to preserve long-term dependencies
   - Addresses vanishing/exploding gradient problem of vanilla RNNs
   - Can learn patterns across 50-100+ timesteps

4. ARCHITECTURE LAYERS:
   - Embedding: Convert token IDs to dense vectors
   - LSTM 1: 128 units with 20% dropout
   - LSTM 2: 128 units with 20% dropout (stacked)
   - Dense: 64 units with ReLU activation
   - Output: Softmax over vocabulary

ADVANTAGES OF LSTM:
- Remembers long-term dependencies
- Prevents gradient vanishing
- Works well for sequence prediction
- Better than vanilla RNN for deep learning

Tool Used: Claude AI + TensorFlow/Keras
Purpose: Model implementation and mathematical documentation
"""

import numpy as np
import json
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

class LSTMSequencePredictor:
    """
    LSTM-based sequence prediction model for text generation.
    
    Architecture:
    - Embedding Layer: Converts integers to dense vectors
    - LSTM Layer 1: 128 units with dropout
    - LSTM Layer 2: 128 units (stacked LSTM for better learning)
    - Dense Layer: 64 units with ReLU
    - Output Layer: Softmax over vocabulary
    """
    
    def __init__(self, vocab_size=5000, embedding_dim=100, max_length=20):
        """
        Initialize the LSTM predictor.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            max_length: Maximum sequence length for input
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.training_history = None
        
    def build_model(self):
        """
        Build the LSTM neural network model.
        
        Architecture Flow:
        1. Embedding(vocab_size, 100) -> Word embeddings
        2. LSTM(128) -> Learn long-term patterns
        3. Dropout(0.2) -> Prevent overfitting
        4. LSTM(128) -> Deeper learning
        5. Dropout(0.2)
        6. Dense(64, ReLU) -> Feature processing
        7. Dense(vocab_size, Softmax) -> Output probabilities
        """
        self.model = Sequential([
            # Embedding layer: Convert word IDs to vectors
            Embedding(input_dim=self.vocab_size, 
                     output_dim=self.embedding_dim, 
                     input_length=self.max_length),
            
            # First LSTM layer with 128 units
            # Return sequences to feed next LSTM layer
            LSTM(units=128, 
                 return_sequences=True, 
                 activation='relu',
                 recurrent_activation='sigmoid'),
            Dropout(0.2),
            
            # Second LSTM layer (stacked) for deeper learning
            LSTM(units=128, 
                 return_sequences=False,
                 activation='relu',
                 recurrent_activation='sigmoid'),
            Dropout(0.2),
            
            # Dense layers for final processing
            Dense(units=64, activation='relu'),
            Dropout(0.2),
            
            # Output layer with softmax for classification
            Dense(units=self.vocab_size, activation='softmax')
        ])
        
        # Compile model
        self.model.compile(
            loss='sparse_categorical_crossentropy',
            optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        print("✓ Model built successfully!")
        self.model.summary()
        return self.model
    
    def prepare_data(self, dialogues, split_ratio=0.8):
        """
        Prepare data for training.
        
        Process:
        1. Tokenize: Convert words to integers
        2. Create sequences: Build input-output pairs
        3. Pad sequences: Make uniform length
        4. Split: Training and validation sets
        
        Args:
            dialogues: List of dialogue strings
            split_ratio: Train-test split ratio
            
        Returns:
            X_train, y_train, X_val, y_val: Processed sequences
        """
        print("\n📊 Data Preparation Steps:")
        print("1. Tokenizing dialogues...")
        
        # Tokenize the dialogues
        self.tokenizer = Tokenizer(num_words=self.vocab_size, 
                                  oov_token="<OOV>",
                                  lower=True)
        self.tokenizer.fit_on_texts(dialogues)
        
        sequences = self.tokenizer.texts_to_sequences(dialogues)
        print(f"   ✓ {len(sequences)} sequences created")
        
        # Create input-output pairs (sequences)
        print("2. Creating input-output sequence pairs...")
        X, y = [], []
        
        for sequence in sequences:
            for i in range(1, len(sequence)):
                # Input: words from 0 to i-1
                # Output: word at position i
                X.append(sequence[:i])
                y.append(sequence[i])
        
        print(f"   ✓ {len(X)} training pairs created")
        
        # Pad sequences to same length
        print("3. Padding sequences...")
        X = pad_sequences(X, maxlen=self.max_length, padding='pre')
        y = np.array(y)
        print(f"   ✓ Padded to length {self.max_length}")
        
        # Split into train and validation
        print("4. Splitting into train-validation...")
        split_idx = int(len(X) * split_ratio)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        print(f"   ✓ Training samples: {len(X_train)}")
        print(f"   ✓ Validation samples: {len(X_val)}")
        
        return X_train, y_train, X_val, y_val
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the LSTM model.
        
        Process:
        1. Use Early Stopping to prevent overfitting
        2. Use ReduceLROnPlateau to adjust learning rate
        3. Train with validation monitoring
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        print("\n🚀 Training LSTM Model...")
        
        callbacks = [
            EarlyStopping(monitor='val_loss', 
                         patience=10, 
                         restore_best_weights=True,
                         verbose=1),
            ReduceLROnPlateau(monitor='val_loss', 
                             factor=0.5, 
                             patience=5, 
                             min_lr=0.00001,
                             verbose=1)
        ]
        
        self.training_history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✓ Training completed!")
        return self.training_history
    
    def predict_next_word(self, input_text, num_words=5, temperature=1.0):
        """
        Predict next words in a sequence.
        
        Process:
        1. Tokenize input text
        2. Pad to max_length
        3. Get model predictions (probabilities)
        4. Sample from predictions (with temperature for diversity)
        5. Decode to word
        6. Repeat for multiple words
        
        Args:
            input_text: Starting text
            num_words: Number of words to predict
            temperature: Controls randomness (higher = more random)
            
        Returns:
            Predicted sequence as string
        """
        predicted_words = []
        current_text = input_text
        
        word_index = self.tokenizer.word_index
        index_word = {v: k for k, v in word_index.items()}
        
        for _ in range(num_words):
            # Tokenize and pad
            seq = self.tokenizer.texts_to_sequences([current_text])[0]
            seq = pad_sequences([seq], maxlen=self.max_length, padding='pre')
            
            # Get predictions
            pred = self.model.predict(seq, verbose=0)[0]
            
            # Apply temperature for sampling
            pred = np.log(pred + 1e-10) / temperature
            pred = np.exp(pred) / np.sum(np.exp(pred))
            
            # Sample next word (or take argmax)
            next_word_idx = np.argmax(pred)  # Deterministic
            
            if next_word_idx == 0:  # OOV token
                break
            
            next_word = index_word.get(next_word_idx, "<UNK>")
            predicted_words.append(next_word)
            current_text += " " + next_word
        
        return " ".join(predicted_words)
    
    def save_model(self, model_path, tokenizer_path):
        """Save model and tokenizer."""
        self.model.save(model_path)
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"✓ Model saved to {model_path}")
        print(f"✓ Tokenizer saved to {tokenizer_path}")
    
    def load_model(self, model_path, tokenizer_path):
        """Load saved model and tokenizer."""
        from tensorflow.keras.models import load_model
        self.model = load_model(model_path)
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)
        print(f"✓ Model loaded from {model_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("LSTM BOLLYWOOD DIALOGUE PREDICTOR")
    print("=" * 60)
    
    # Load dataset
    with open('bollywood_dialogues.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    dialogues = data['dialogues']
    
    print(f"\n📚 Loaded {len(dialogues)} dialogues")
    
    # Initialize model
    predictor = LSTMSequencePredictor(
        vocab_size=5000,
        embedding_dim=100,
        max_length=20
    )
    
    # Build model
    print("\n🏗️ Building Model Architecture...")
    predictor.build_model()
    
    # Prepare data
    X_train, y_train, X_val, y_val = predictor.prepare_data(dialogues)
    
    # Train model
    predictor.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    
    # Save model
    predictor.save_model('lstm_model.h5', 'tokenizer.pkl')
    
    # Test predictions
    print("\n🎬 Testing Predictions:")
    test_inputs = [
        "mere paas",
        "tujhe pyaar",
        "zindagi ek",
        "dost tum",
        "pyaar mein"
    ]
    
    for test_input in test_inputs:
        prediction = predictor.predict_next_word(test_input, num_words=3)
        print(f"  Input: '{test_input}' -> Predicted: '{prediction}'")
    
    print("\n✓ Training pipeline completed!")


if __name__ == "__main__":
    main()
