"""
Banking Life Events Predictor

This script generates synthetic banking transaction data and builds an LSTM model 
to predict major life events from customer spending patterns.

Life Events Predicted:
1. Buying a house (0)
2. Wedding (1)
3. Having a child (2)
4. Relocation abroad (3)
"""

import numpy as np
import pandas as pd
import random
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

class SyntheticBankingDataGenerator:
    """Generate synthetic banking transaction data with life event patterns."""
    
    def __init__(self, num_customers=1000):
        self.num_customers = num_customers
        self.life_events = {
            0: 'Buying a house',
            1: 'Wedding', 
            2: 'Having a child',
            3: 'Relocation abroad'
        }
        
        # Merchant categories with base spending probabilities
        self.merchant_categories = [
            'Groceries', 'Gas_Station', 'Restaurant', 'Retail_Shopping',
            'Pharmacy', 'Entertainment', 'Utilities', 'Insurance',
            'Healthcare', 'Education', 'Travel', 'Home_Improvement',
            'Jewelry', 'Baby_Products', 'Real_Estate', 'Moving_Services',
            'Wedding_Services', 'Furniture', 'Electronics', 'Subscription'
        ]
        
        # Base spending patterns for each category (mean, std)
        self.base_spending = {
            'Groceries': (150, 50),
            'Gas_Station': (80, 25),
            'Restaurant': (120, 40),
            'Retail_Shopping': (200, 80),
            'Pharmacy': (30, 15),
            'Entertainment': (100, 40),
            'Utilities': (200, 50),
            'Insurance': (150, 30),
            'Healthcare': (100, 50),
            'Education': (50, 30),
            'Travel': (300, 150),
            'Home_Improvement': (250, 100),
            'Jewelry': (500, 300),
            'Baby_Products': (80, 40),
            'Real_Estate': (2000, 1000),
            'Moving_Services': (800, 400),
            'Wedding_Services': (1500, 800),
            'Furniture': (400, 200),
            'Electronics': (300, 150),
            'Subscription': (25, 10)
        }
    
    def generate_customer_profiles(self):
        """Generate synthetic customer profiles."""
        first_names = ['John', 'Jane', 'Michael', 'Sarah', 'David', 'Emily', 'Chris', 'Anna',
                      'Robert', 'Lisa', 'James', 'Maria', 'William', 'Jennifer', 'Daniel']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller',
                     'Davis', 'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez']
        
        customers = []
        for i in range(self.num_customers):
            customer = {
                'customer_id': f'CUST_{i:05d}',
                'name': f"{random.choice(first_names)} {random.choice(last_names)}",
                'age': np.random.normal(35, 12),
                'gender': random.choice(['M', 'F']),
                'income': np.random.lognormal(10.5, 0.5),  # Log-normal for realistic income distribution
                'life_event': random.choice([0, 1, 2, 3])  # Upcoming life event
            }
            # Ensure reasonable age bounds
            customer['age'] = max(18, min(70, customer['age']))
            customers.append(customer)
        
        return pd.DataFrame(customers)
    
    def get_life_event_spending_multipliers(self, life_event, months_before_event):
        """Get spending multipliers for different categories based on upcoming life event."""
        # Spending patterns change 6 months before the event
        if months_before_event > 6:
            return {category: 1.0 for category in self.merchant_categories}
        
        multipliers = {category: 1.0 for category in self.merchant_categories}
        
        if life_event == 0:  # Buying a house
            multipliers.update({
                'Real_Estate': 5.0,
                'Home_Improvement': 3.0,
                'Furniture': 2.5,
                'Moving_Services': 4.0,
                'Insurance': 1.5,
                'Utilities': 0.8,  # Saving for house
                'Entertainment': 0.7,
                'Travel': 0.6
            })
        elif life_event == 1:  # Wedding
            multipliers.update({
                'Wedding_Services': 10.0,
                'Jewelry': 8.0,
                'Retail_Shopping': 2.0,
                'Entertainment': 1.5,
                'Restaurant': 1.8,
                'Travel': 2.0,  # Honeymoon planning
                'Groceries': 0.8,
                'Utilities': 0.9
            })
        elif life_event == 2:  # Having a child
            multipliers.update({
                'Baby_Products': 15.0,
                'Healthcare': 2.5,
                'Pharmacy': 2.0,
                'Furniture': 1.8,  # Nursery furniture
                'Insurance': 1.5,
                'Education': 1.3,
                'Entertainment': 0.6,
                'Travel': 0.4,
                'Restaurant': 0.7
            })
        elif life_event == 3:  # Relocation abroad
            multipliers.update({
                'Moving_Services': 6.0,
                'Travel': 4.0,
                'Education': 2.0,  # Language courses
                'Healthcare': 1.5,  # Medical checkups
                'Insurance': 2.0,
                'Electronics': 0.5,  # Selling items
                'Furniture': 0.3,
                'Home_Improvement': 0.2,
                'Utilities': 0.5
            })
        
        return multipliers
    
    def generate_transactions(self, customers_df):
        """Generate 24 months of transactions for each customer."""
        transactions = []
        
        for _, customer in customers_df.iterrows():
            customer_id = customer['customer_id']
            income = customer['income']
            life_event = customer['life_event']
            
            # Generate transactions for 24 months
            start_date = datetime.now() - timedelta(days=730)  # 2 years ago
            
            for month in range(24):
                current_date = start_date + timedelta(days=30 * month)
                months_before_event = 24 - month  # Event happens "now"
                
                # Get spending multipliers based on life event
                multipliers = self.get_life_event_spending_multipliers(life_event, months_before_event)
                
                # Monthly transaction frequency based on income
                num_transactions = int(np.random.poisson(max(10, income / 5000)))
                
                for _ in range(num_transactions):
                    # Select merchant category based on modified probabilities
                    category_weights = [multipliers.get(cat, 1.0) for cat in self.merchant_categories]
                    category = np.random.choice(self.merchant_categories, p=np.array(category_weights)/sum(category_weights))
                    
                    # Generate transaction amount
                    base_mean, base_std = self.base_spending[category]
                    multiplier = multipliers[category]
                    
                    # Income adjustment
                    income_factor = income / 50000  # Normalize around 50k income
                    
                    amount = np.random.normal(
                        base_mean * multiplier * income_factor,
                        base_std * multiplier * income_factor
                    )
                    amount = max(5, amount)  # Minimum transaction amount
                    
                    # Random transaction date within the month
                    transaction_date = current_date + timedelta(days=random.randint(0, 29))
                    
                    transactions.append({
                        'customer_id': customer_id,
                        'transaction_date': transaction_date,
                        'merchant_category': category,
                        'amount': round(amount, 2),
                        'month': month,
                        'life_event': life_event
                    })
        
        return pd.DataFrame(transactions)

class LifeEventPreprocessor:
    """Preprocess banking data for LSTM model training."""
    
    def __init__(self):
        self.category_encoder = LabelEncoder()
        self.amount_scaler = StandardScaler()
        self.sequence_length = 12  # Use 12 months of data for prediction
        
    def create_monthly_features(self, transactions_df):
        """Create monthly aggregated features from transaction data."""
        # Group by customer and month
        monthly_data = []
        
        for customer_id in transactions_df['customer_id'].unique():
            customer_transactions = transactions_df[transactions_df['customer_id'] == customer_id]
            life_event = customer_transactions['life_event'].iloc[0]
            
            for month in range(24):
                month_transactions = customer_transactions[customer_transactions['month'] == month]
                
                if len(month_transactions) == 0:
                    # No transactions this month - create zero features
                    features = {f'{cat}_amount': 0 for cat in transactions_df['merchant_category'].unique()}
                    features.update({f'{cat}_count': 0 for cat in transactions_df['merchant_category'].unique()})
                else:
                    # Aggregate by category
                    category_agg = month_transactions.groupby('merchant_category').agg({
                        'amount': ['sum', 'count']
                    }).round(2)
                    
                    features = {}
                    for cat in transactions_df['merchant_category'].unique():
                        if cat in category_agg.index:
                            features[f'{cat}_amount'] = category_agg.loc[cat, ('amount', 'sum')]
                            features[f'{cat}_count'] = category_agg.loc[cat, ('amount', 'count')]
                        else:
                            features[f'{cat}_amount'] = 0
                            features[f'{cat}_count'] = 0
                
                features.update({
                    'customer_id': customer_id,
                    'month': month,
                    'life_event': life_event,
                    'total_amount': month_transactions['amount'].sum() if len(month_transactions) > 0 else 0,
                    'total_transactions': len(month_transactions)
                })
                
                monthly_data.append(features)
        
        return pd.DataFrame(monthly_data)
    
    def create_sequences(self, monthly_df):
        """Create sequences for LSTM training."""
        feature_columns = [col for col in monthly_df.columns 
                          if col not in ['customer_id', 'month', 'life_event']]
        
        sequences = []
        labels = []
        
        for customer_id in monthly_df['customer_id'].unique():
            customer_data = monthly_df[monthly_df['customer_id'] == customer_id].sort_values('month')
            
            if len(customer_data) >= self.sequence_length:
                # Use first 12 months to predict the life event
                sequence_data = customer_data.head(self.sequence_length)[feature_columns].values
                life_event = customer_data['life_event'].iloc[0]
                
                sequences.append(sequence_data)
                labels.append(life_event)
        
        return np.array(sequences), np.array(labels)
    
    def fit_transform(self, transactions_df):
        """Fit preprocessors and transform data."""
        print("Creating monthly features...")
        monthly_df = self.create_monthly_features(transactions_df)
        
        print("Normalizing features...")
        feature_columns = [col for col in monthly_df.columns 
                          if col not in ['customer_id', 'month', 'life_event']]
        
        # Fit and transform scalers
        monthly_df[feature_columns] = self.amount_scaler.fit_transform(monthly_df[feature_columns])
        
        print("Creating sequences...")
        X, y = self.create_sequences(monthly_df)
        
        print(f"Created {len(X)} sequences with shape {X.shape}")
        return X, y

class LifeEventLSTM:
    """LSTM model for predicting life events from banking transactions."""
    
    def __init__(self, input_shape, num_classes=4):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = self._build_model()
    
    def _build_model(self):
        """Build the LSTM model architecture."""
        model = keras.Sequential([
            # First LSTM layer with dropout
            layers.LSTM(128, return_sequences=True, input_shape=self.input_shape),
            layers.Dropout(0.3),
            
            # Second LSTM layer
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the LSTM model."""
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7
        )
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return history
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """Save the trained model."""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

def generate_synthetic_customer_for_inference():
    """Generate a single synthetic customer for inference testing."""
    generator = SyntheticBankingDataGenerator(num_customers=1)
    
    # Create customer profile
    customer_df = generator.generate_customer_profiles()
    
    # Generate transactions
    transactions_df = generator.generate_transactions(customer_df)
    
    return customer_df, transactions_df

def run_inference(model_path, customer_df, transactions_df, preprocessor):
    """Run inference on a single customer."""
    # Load the trained model
    model = keras.models.load_model(model_path)
    
    print("\n" + "="*60)
    print("CUSTOMER PROFILE")
    print("="*60)
    customer = customer_df.iloc[0]
    print(f"Customer ID: {customer['customer_id']}")
    print(f"Name: {customer['name']}")
    print(f"Age: {customer['age']:.0f}")
    print(f"Gender: {customer['gender']}")
    print(f"Income: ${customer['income']:,.0f}")
    print(f"Actual Life Event: {preprocessor.life_events[customer['life_event']]}")
    
    # Preprocess the data
    monthly_df = preprocessor.create_monthly_features(transactions_df)
    feature_columns = [col for col in monthly_df.columns 
                      if col not in ['customer_id', 'month', 'life_event']]
    monthly_df[feature_columns] = preprocessor.amount_scaler.transform(monthly_df[feature_columns])
    
    # Create sequence
    customer_data = monthly_df[monthly_df['customer_id'] == customer['customer_id']].sort_values('month')
    sequence_data = customer_data.head(12)[feature_columns].values
    X_inference = np.array([sequence_data])
    
    # Make prediction
    predictions = model.predict(X_inference, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence_scores = predictions[0]
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Predicted Life Event: {preprocessor.life_events[predicted_class]}")
    print(f"Confidence: {confidence_scores[predicted_class]:.2%}")
    
    print("\nProbability Scores for All Events:")
    print("-" * 40)
    for i, event in preprocessor.life_events.items():
        print(f"{event}: {confidence_scores[i]:.2%}")
    
    return predicted_class, confidence_scores

def main():
    """Main execution function."""
    print("Banking Life Events Predictor")
    print("="*60)
    
    # Initialize data generator
    print("\n1. Generating synthetic banking data...")
    generator = SyntheticBankingDataGenerator(num_customers=1000)
    
    # Generate customer profiles
    print("   - Creating customer profiles...")
    customers_df = generator.generate_customer_profiles()
    print(f"   - Generated {len(customers_df)} customer profiles")
    
    # Generate transactions
    print("   - Generating transaction history...")
    transactions_df = generator.generate_transactions(customers_df)
    print(f"   - Generated {len(transactions_df):,} transactions")
    
    # Initialize preprocessor
    print("\n2. Preprocessing data for machine learning...")
    preprocessor = LifeEventPreprocessor()
    preprocessor.life_events = generator.life_events
    
    # Preprocess data
    X, y = preprocessor.fit_transform(transactions_df)
    
    # Split data
    print("\n3. Splitting data for training...")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    print(f"   - Training set: {len(X_train)} samples")
    print(f"   - Validation set: {len(X_val)} samples")
    print(f"   - Test set: {len(X_test)} samples")
    
    # Build and train model
    print("\n4. Building and training LSTM model...")
    input_shape = (X.shape[1], X.shape[2])
    lstm_model = LifeEventLSTM(input_shape)
    
    print(f"   - Model input shape: {input_shape}")
    print("   - Model architecture:")
    lstm_model.model.summary()
    
    # Train the model
    print("\n   - Training model...")
    history = lstm_model.train(X_train, y_train, X_val, y_val, epochs=30, batch_size=32)
    
    # Evaluate model
    print("\n5. Evaluating model performance...")
    test_loss, test_accuracy = lstm_model.model.evaluate(X_test, y_test, verbose=0)
    print(f"   - Test Accuracy: {test_accuracy:.2%}")
    print(f"   - Test Loss: {test_loss:.4f}")
    
    # Save model
    print("\n6. Saving trained model...")
    model_path = "life_event_model.h5"
    lstm_model.save_model(model_path)
    
    # Demonstrate inference
    print("\n7. Demonstrating inference on synthetic customer...")
    customer_df, customer_transactions = generate_synthetic_customer_for_inference()
    predicted_class, confidence_scores = run_inference(
        model_path, customer_df, customer_transactions, preprocessor
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"✓ Model saved as: {model_path}")
    print(f"✓ Final test accuracy: {test_accuracy:.2%}")
    print("✓ Inference function demonstrated")

if __name__ == "__main__":
    main() 