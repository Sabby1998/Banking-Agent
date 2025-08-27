# **Banking Life Events Predictor**

A machine learning project that generates synthetic banking transaction data and uses an LSTM neural network to predict major life events from customer spending patterns.

## **Project Overview**

This project creates a complete pipeline for predicting life events from banking transactions:

- **Synthetic Data Generation**: Creates realistic customer profiles and transaction histories
- **Pattern Recognition**: Identifies spending patterns associated with major life events  
- **Machine Learning**: Uses LSTM neural networks for sequence-based prediction
- **Life Event Prediction**: Predicts 4 major life events with confidence scores

## **Life Events Predicted**

1. **Buying a house** - Increased spending on real estate, home improvement, furniture
2. **Wedding** - Higher expenses on wedding services, jewelry, entertainment
3. **Having a child** - More purchases of baby products, healthcare, insurance
4. **Relocation abroad** - Spending on moving services, travel, education

## **Features**

### **Synthetic Data Generation**
- 1,000 synthetic customer profiles with realistic demographics
- 24 months of transaction history per customer
- 20 different merchant categories
- Spending patterns that change 6 months before life events

### **Machine Learning Model**
- LSTM (Long Short-Term Memory) neural network
- Processes 12-month spending sequences
- 4-class classification with probability scores
- Early stopping and learning rate scheduling

### **Data Preprocessing**
- Monthly feature aggregation by merchant category
- Standardization and normalization
- Sequence creation for time-series analysis

## **Installation**

1. **Clone or download the project**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## **Usage**

### **Option 1: Interactive Web Demo (Recommended)**

Launch the Streamlit web application for an interactive demo:

```bash
streamlit run app.py
```

This will open a web browser with an interactive dashboard where you can:
- Select different synthetic customers
- View their transaction patterns and demographics
- See AI predictions with confidence scores
- Explore personalized banking offers

### **Option 2: Run the Complete Pipeline**

Execute the main script to generate data, train the model, and demonstrate inference:

```bash
python banking_life_events_predictor.py
```

### **What the Script Does**

1. **Generates synthetic data** for 1,000 customers
2. **Creates transaction patterns** linked to life events
3. **Preprocesses data** for machine learning
4. **Builds and trains** the LSTM model
5. **Evaluates performance** on test data
6. **Saves the model** as `life_event_model.h5`
7. **Demonstrates inference** on a new synthetic customer

### **Expected Output**

The script will display:
- Data generation progress
- Model training metrics
- Final test accuracy
- Inference example with predictions and confidence scores

## **Model Architecture**

```
LSTM Layer (128 units) → Dropout (0.3)
    ↓
LSTM Layer (64 units) → Dropout (0.3)
    ↓
Dense Layer (32 units, ReLU) → Dropout (0.2)
    ↓
Dense Layer (16 units, ReLU)
    ↓
Output Layer (4 units, Softmax)
```

## **Data Structure**

### **Customer Profiles**
- Customer ID, Name, Age, Gender
- Annual Income (log-normal distribution)
- Assigned life event label

### **Transaction Data**
- Customer ID, Transaction Date
- Merchant Category, Amount
- Month index, Life event label

### **Merchant Categories**
- Groceries, Gas Station, Restaurant
- Retail Shopping, Pharmacy, Entertainment
- Utilities, Insurance, Healthcare
- Education, Travel, Home Improvement
- Jewelry, Baby Products, Real Estate
- Moving Services, Wedding Services
- Furniture, Electronics, Subscriptions

## **Spending Pattern Examples**

### **Buying a House**
- 5x increase in real estate spending
- 3x increase in home improvement
- 2.5x increase in furniture purchases
- Reduced entertainment and travel spending

### **Wedding**
- 10x increase in wedding services
- 8x increase in jewelry purchases
- Increased restaurant and travel spending
- Reduced utility and grocery spending

### **Having a Child**
- 15x increase in baby products
- 2.5x increase in healthcare spending
- Increased insurance and furniture spending
- Reduced entertainment and travel spending

### **Relocation Abroad**
- 6x increase in moving services
- 4x increase in travel spending
- 2x increase in education (language courses)
- Reduced furniture and electronics spending

## **Files Structure**

```
banking_life_events_predictor/
├── banking_life_events_predictor.py    # Main training script
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md                          # Project documentation
└── life_event_model.h5               # Trained model (created after running)
```

## **Model Performance**

The LSTM model typically achieves:
- **Training Accuracy**: 85-95%
- **Validation Accuracy**: 80-90%
- **Test Accuracy**: 75-85%

Performance varies based on:
- Quality of synthetic patterns
- Model hyperparameters
- Training duration

## **Inference Example**

After training, the model can predict life events for new customers:

```
CUSTOMER PROFILE
================================================================
Customer ID: CUST_00000
Name: Sarah Johnson
Age: 32
Gender: F
Income: $65,000
Actual Life Event: Wedding

PREDICTION RESULTS
================================================================
Predicted Life Event: Wedding
Confidence: 87.45%

Probability Scores for All Events:
----------------------------------------
Buying a house: 8.23%
Wedding: 87.45%
Having a child: 2.14%
Relocation abroad: 2.18%
```

## **Technical Notes**

### **Privacy and Ethics**
- **No real customer data** is used - everything is synthetically generated
- Transaction patterns are based on general spending behavior research
- Model is for demonstration and educational purposes

### **Limitations**
- Synthetic data may not capture all real-world complexities
- Spending patterns are simplified representations
- Model performance on real data would require validation

### **Future Enhancements**
- More sophisticated spending pattern modeling
- Additional life events and categories
- Real-time transaction processing
- Model explainability features

## **Streamlit Web Application**

The project includes a comprehensive web demo built with Streamlit that provides:

### **Features**
- **Interactive Customer Selection** - Choose from 50 synthetic customer profiles
- **Visual Transaction Analysis** - Monthly spending trends and category breakdowns
- **AI Prediction Dashboard** - Real-time life event predictions with confidence scores
- **Personalized Offers** - Banking products tailored to predicted life events
- **Performance Metrics** - Model accuracy and prediction reliability

### **Demo Highlights**
- **Beautiful UI** - Modern, responsive design with custom styling
- **Real-time Predictions** - Instant AI predictions when selecting customers
- **Interactive Charts** - Plotly visualizations for transaction patterns
- **Personalized Banking** - Smart offer generation based on predictions
- **Educational Content** - Learn about AI in banking and model performance

## **Dependencies**

- **NumPy 1.24.3** - Numerical computations
- **Pandas 2.0.3** - Data manipulation and analysis
- **TensorFlow 2.13.0** - Deep learning framework
- **Scikit-learn 1.3.0** - Machine learning utilities
- **Matplotlib 3.7.1** - Data visualization
- **Seaborn 0.12.2** - Statistical visualization
- **Streamlit 1.28.1** - Web application framework
- **Plotly 5.17.0** - Interactive data visualization

## **License**

This project is for educational and demonstration purposes. The synthetic data and models should not be used for actual financial decision-making. 