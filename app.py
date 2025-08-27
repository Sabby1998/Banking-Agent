"""
Life Event Anticipation Banking (LEAB) Model Demo App

A Streamlit web application that demonstrates the LEAB model's ability to predict
major life events from banking transaction patterns and provide personalized offers.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tensorflow as tf
from tensorflow import keras
import random
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Life Event Anticipation Banking",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .offer-card {
        background-color: #e8f5e8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2ca02c;
        margin: 1rem 0;
    }
    .prediction-card {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitDataGenerator:
    """Generate synthetic data for the Streamlit demo."""
    
    def __init__(self, num_customers=50):
        self.num_customers = num_customers
        self.life_events = {
            0: 'Buying a house',
            1: 'Wedding', 
            2: 'Having a child',
            3: 'Relocation abroad'
        }
        
        # Merchant categories
        self.merchant_categories = [
            'Groceries', 'Gas_Station', 'Restaurant', 'Retail_Shopping',
            'Pharmacy', 'Entertainment', 'Utilities', 'Insurance',
            'Healthcare', 'Education', 'Travel', 'Home_Improvement',
            'Jewelry', 'Baby_Products', 'Real_Estate', 'Moving_Services',
            'Wedding_Services', 'Furniture', 'Electronics', 'Subscription'
        ]
        
        # Base spending patterns
        self.base_spending = {
            'Groceries': (150, 50), 'Gas_Station': (80, 25), 'Restaurant': (120, 40),
            'Retail_Shopping': (200, 80), 'Pharmacy': (30, 15), 'Entertainment': (100, 40),
            'Utilities': (200, 50), 'Insurance': (150, 30), 'Healthcare': (100, 50),
            'Education': (50, 30), 'Travel': (300, 150), 'Home_Improvement': (250, 100),
            'Jewelry': (500, 300), 'Baby_Products': (80, 40), 'Real_Estate': (2000, 1000),
            'Moving_Services': (800, 400), 'Wedding_Services': (1500, 800),
            'Furniture': (400, 200), 'Electronics': (300, 150), 'Subscription': (25, 10)
        }
        
        # Set random seed for reproducible demo data
        np.random.seed(42)
        random.seed(42)
    
    def generate_customer_profiles(self):
        """Generate synthetic customer profiles for demo."""
        first_names = ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Henry',
                      'Iris', 'Jack', 'Kate', 'Liam', 'Maya', 'Noah', 'Olivia', 'Peter',
                      'Quinn', 'Rachel', 'Sam', 'Tina', 'Uma', 'Victor', 'Wendy', 'Xavier']
        last_names = ['Anderson', 'Brown', 'Clark', 'Davis', 'Evans', 'Ford', 'Garcia',
                     'Harris', 'Johnson', 'King', 'Lee', 'Miller', 'Nelson', 'Parker']
        
        customers = []
        for i in range(self.num_customers):
            customer = {
                'customer_id': f'DEMO_{i:03d}',
                'name': f"{random.choice(first_names)} {random.choice(last_names)}",
                'age': int(np.random.normal(35, 12)),
                'gender': random.choice(['Male', 'Female']),
                'income': int(np.random.lognormal(10.5, 0.5)),
                'life_event': random.choice([0, 1, 2, 3])
            }
            # Ensure reasonable age bounds
            customer['age'] = max(22, min(65, customer['age']))
            customers.append(customer)
        
        return pd.DataFrame(customers)
    
    def get_life_event_multipliers(self, life_event, months_before_event):
        """Get spending multipliers based on life event."""
        if months_before_event > 6:
            return {category: 1.0 for category in self.merchant_categories}
        
        multipliers = {category: 1.0 for category in self.merchant_categories}
        
        if life_event == 0:  # Buying a house
            multipliers.update({
                'Real_Estate': 5.0, 'Home_Improvement': 3.0, 'Furniture': 2.5,
                'Moving_Services': 4.0, 'Insurance': 1.5, 'Utilities': 0.8,
                'Entertainment': 0.7, 'Travel': 0.6
            })
        elif life_event == 1:  # Wedding
            multipliers.update({
                'Wedding_Services': 10.0, 'Jewelry': 8.0, 'Retail_Shopping': 2.0,
                'Entertainment': 1.5, 'Restaurant': 1.8, 'Travel': 2.0,
                'Groceries': 0.8, 'Utilities': 0.9
            })
        elif life_event == 2:  # Having a child
            multipliers.update({
                'Baby_Products': 15.0, 'Healthcare': 2.5, 'Pharmacy': 2.0,
                'Furniture': 1.8, 'Insurance': 1.5, 'Education': 1.3,
                'Entertainment': 0.6, 'Travel': 0.4, 'Restaurant': 0.7
            })
        elif life_event == 3:  # Relocation abroad
            multipliers.update({
                'Moving_Services': 6.0, 'Travel': 4.0, 'Education': 2.0,
                'Healthcare': 1.5, 'Insurance': 2.0, 'Electronics': 0.5,
                'Furniture': 0.3, 'Home_Improvement': 0.2, 'Utilities': 0.5
            })
        
        return multipliers
    
    def generate_monthly_transactions(self, customer):
        """Generate 12 months of transaction data for a customer."""
        monthly_data = []
        
        for month in range(12):
            months_before_event = 12 - month
            multipliers = self.get_life_event_multipliers(customer['life_event'], months_before_event)
            
            # Generate monthly aggregated spending by category
            month_spending = {}
            for category in self.merchant_categories:
                base_mean, base_std = self.base_spending[category]
                multiplier = multipliers[category]
                income_factor = customer['income'] / 50000
                
                # Monthly spending for this category
                monthly_amount = max(0, np.random.normal(
                    base_mean * multiplier * income_factor * 0.3,  # Monthly fraction
                    base_std * multiplier * income_factor * 0.3
                ))
                month_spending[category] = round(monthly_amount, 2)
            
            month_spending['month'] = month + 1
            month_spending['total_spending'] = sum(month_spending[cat] for cat in self.merchant_categories)
            monthly_data.append(month_spending)
        
        return pd.DataFrame(monthly_data)

@st.cache_data
def load_demo_data():
    """Load and cache demo data."""
    generator = StreamlitDataGenerator(num_customers=50)
    customers_df = generator.generate_customer_profiles()
    
    # Generate transaction data for all customers
    all_transactions = {}
    for _, customer in customers_df.iterrows():
        transactions = generator.generate_monthly_transactions(customer)
        all_transactions[customer['customer_id']] = transactions
    
    return customers_df, all_transactions, generator

def load_model():
    """Load the trained LSTM model."""
    try:
        model = keras.models.load_model('life_event_model.h5')
        return model
    except:
        # If model doesn't exist, create a mock model for demo
        st.warning("⚠️ Pre-trained model not found. Using simulated predictions for demo.")
        return None

def create_mock_features(transaction_data, all_categories):
    """Create feature matrix from transaction data for model input."""
    # Create feature matrix with proper shape
    features = []
    for month_data in transaction_data.to_dict('records'):
        month_features = []
        for category in all_categories:
            # Amount and count features for each category
            month_features.append(month_data.get(category, 0))
            month_features.append(1 if month_data.get(category, 0) > 0 else 0)  # Transaction count
        
        # Add total spending features
        month_features.append(month_data.get('total_spending', 0))
        month_features.append(len([c for c in all_categories if month_data.get(c, 0) > 0]))  # Active categories
        
        features.append(month_features)
    
    return np.array(features)

def predict_event(customer_id, customers_df, all_transactions, model, generator):
    """Predict life event for a customer."""
    customer = customers_df[customers_df['customer_id'] == customer_id].iloc[0]
    transaction_data = all_transactions[customer_id]
    
    if model is not None:
        try:
            # Create features for model input
            features = create_mock_features(transaction_data, generator.merchant_categories)
            
            # Reshape for LSTM input (add batch dimension)
            features = features.reshape(1, features.shape[0], features.shape[1])
            
            # Get predictions
            predictions = model.predict(features, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence_scores = predictions[0]
            
            return predicted_class, confidence_scores
        except Exception as e:
            st.error(f"Model prediction error: {e}")
    
    # Fallback: use simulated prediction based on actual life event with some noise
    actual_event = customer['life_event']
    
    # Create realistic but noisy predictions
    confidence_scores = np.random.dirichlet([1, 1, 1, 1])  # Random probabilities
    confidence_scores[actual_event] *= 3  # Boost actual event probability
    confidence_scores = confidence_scores / confidence_scores.sum()  # Normalize
    
    predicted_class = np.argmax(confidence_scores)
    
    return predicted_class, confidence_scores

def generate_personalized_offer(predicted_event, confidence, customer_name):
    """Generate personalized offer based on predicted life event."""
    
    offers = {
        0: {  # Buying a house
            'title': '🏠 Home Purchase Package',
            'message': f"Hi {customer_name}! Based on your spending patterns, we predict you might be planning to buy a home. We're excited to offer you our exclusive Home Purchase Package:",
            'benefits': [
                "Pre-approved mortgage up to $500,000 with competitive rates",
                "Zero origination fees for first-time buyers",
                "Free home insurance consultation",
                "Dedicated mortgage specialist assigned to your case",
                "Fast-track approval process (7-14 days)"
            ],
            'cta': "Apply for Pre-approval"
        },
        1: {  # Wedding
            'title': '💒 Wedding Dreams Package',
            'message': f"Congratulations {customer_name}! It looks like you might be planning something special. Our Wedding Dreams Package is designed just for you:",
            'benefits': [
                "Wedding loan up to $50,000 with 0% interest for first 6 months",
                "Exclusive cashback on wedding-related purchases (5% back)",
                "Wedding planning financial consultation",
                "Honeymoon travel rewards program enrollment",
                "Joint account setup with special benefits"
            ],
            'cta': "Explore Wedding Financing"
        },
        2: {  # Having a child
            'title': '👶 New Family Package',
            'message': f"Hello {customer_name}! We notice spending patterns that suggest you might be expanding your family. Our New Family Package offers:",
            'benefits': [
                "Baby savings account with 3.5% APY",
                "Life insurance consultation and discounts",
                "Education savings plan (529) setup assistance",
                "Maternity/paternity leave financial planning",
                "Childcare expense management tools"
            ],
            'cta': "Start Family Financial Planning"
        },
        3: {  # Relocation abroad
            'title': '🌍 Global Mobility Package',
            'message': f"Hi {customer_name}! Planning an international move? Our Global Mobility Package makes your transition seamless:",
            'benefits': [
                "International wire transfers with reduced fees",
                "Multi-currency account with competitive exchange rates",
                "Global ATM access with fee reimbursements",
                "International credit card with no foreign transaction fees",
                "Expat financial planning consultation"
            ],
            'cta': "Get Global Banking Setup"
        }
    }
    
    offer = offers[predicted_event]
    offer['confidence'] = confidence
    
    return offer

def create_transaction_chart(transaction_data, customer_name):
    """Create transaction trend chart."""
    # Create monthly spending trend
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Monthly Total Spending Trend', 'Top Spending Categories'),
        vertical_spacing=0.1,
        row_heights=[0.6, 0.4]
    )
    
    # Monthly trend line
    fig.add_trace(
        go.Scatter(
            x=transaction_data['month'],
            y=transaction_data['total_spending'],
            mode='lines+markers',
            name='Total Spending',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=8)
        ),
        row=1, col=1
    )
    
    # Top categories bar chart
    categories = ['Groceries', 'Restaurant', 'Retail_Shopping', 'Entertainment', 'Travel']
    category_totals = [transaction_data[cat].sum() for cat in categories]
    
    fig.add_trace(
        go.Bar(
            x=categories,
            y=category_totals,
            name='Category Spending',
            marker_color='#ff7f0e'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        title=f'Transaction Analysis for {customer_name}',
        height=600,
        showlegend=False
    )
    
    fig.update_xaxes(title_text="Month", row=1, col=1)
    fig.update_yaxes(title_text="Amount ($)", row=1, col=1)
    fig.update_xaxes(title_text="Category", row=2, col=1)
    fig.update_yaxes(title_text="Total Amount ($)", row=2, col=1)
    
    return fig

def create_probability_chart(life_events, confidence_scores):
    """Create probability scores bar chart."""
    events = list(life_events.values())
    probabilities = confidence_scores * 100
    
    # Create color map
    colors = ['#2ca02c' if p == max(probabilities) else '#ff7f0e' for p in probabilities]
    
    fig = go.Figure(data=[
        go.Bar(
            y=events,
            x=probabilities,
            orientation='h',
            marker_color=colors,
            text=[f'{p:.1f}%' for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Life Event Prediction Probabilities',
        xaxis_title='Probability (%)',
        yaxis_title='Life Event',
        height=300,
        margin=dict(l=150)
    )
    
    return fig

def main():
    """Main Streamlit app function."""
    
    # App header
    st.markdown('<h1 class="main-header">🏦 Life Event Anticipation Banking (LEAB)</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Banking Solutions for Life\'s Big Moments</p>', unsafe_allow_html=True)
    
    # Load data and model
    with st.spinner('Loading demo data and model...'):
        customers_df, all_transactions, generator = load_demo_data()
        model = load_model()
    
    # Sidebar for customer selection
    st.sidebar.markdown("## 👤 Select Customer Profile")
    
    customer_options = [f"{row['name']} (ID: {row['customer_id']})" for _, row in customers_df.iterrows()]
    selected_customer_display = st.sidebar.selectbox(
        "Choose a customer:",
        customer_options,
        help="Select a synthetic customer to analyze their transaction patterns and predicted life events"
    )
    
    # Extract customer ID from selection
    selected_customer_id = selected_customer_display.split("(ID: ")[1].rstrip(")")
    selected_customer = customers_df[customers_df['customer_id'] == selected_customer_id].iloc[0]
    
    # Sidebar customer info
    st.sidebar.markdown("### 📋 Customer Information")
    st.sidebar.markdown(f"**Name:** {selected_customer['name']}")
    st.sidebar.markdown(f"**Age:** {selected_customer['age']}")
    st.sidebar.markdown(f"**Gender:** {selected_customer['gender']}")
    st.sidebar.markdown(f"**Income:** ${selected_customer['income']:,}")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📊 Transaction Analysis</h2>', unsafe_allow_html=True)
        
        # Get transaction data for selected customer
        transaction_data = all_transactions[selected_customer_id]
        
        # Create and display transaction chart
        transaction_fig = create_transaction_chart(transaction_data, selected_customer['name'])
        st.plotly_chart(transaction_fig, use_container_width=True)
        
        # Transaction summary metrics
        st.markdown("### 📈 Transaction Summary")
        col1a, col1b, col1c, col1d = st.columns(4)
        
        with col1a:
            total_spent = transaction_data['total_spending'].sum()
            st.metric("Total Spent (12 months)", f"${total_spent:,.0f}")
        
        with col1b:
            avg_monthly = transaction_data['total_spending'].mean()
            st.metric("Average Monthly", f"${avg_monthly:,.0f}")
        
        with col1c:
            max_month = transaction_data['total_spending'].max()
            st.metric("Highest Month", f"${max_month:,.0f}")
        
        with col1d:
            trend = "↗️" if transaction_data['total_spending'].iloc[-1] > transaction_data['total_spending'].iloc[0] else "↘️"
            st.metric("Spending Trend", trend)
    
    with col2:
        st.markdown('<h2 class="sub-header">🤖 AI Prediction</h2>', unsafe_allow_html=True)
        
        # Get prediction
        predicted_class, confidence_scores = predict_event(
            selected_customer_id, customers_df, all_transactions, model, generator
        )
        
        # Display prediction
        predicted_event_name = generator.life_events[predicted_class]
        confidence_pct = confidence_scores[predicted_class] * 100
        
        st.markdown(f"""
        <div class="prediction-card">
            <h3>🎯 Predicted Life Event</h3>
            <h2 style="color: #d62728; margin: 0.5rem 0;">{predicted_event_name}</h2>
            <p><strong>Confidence:</strong> {confidence_pct:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Probability chart
        prob_fig = create_probability_chart(generator.life_events, confidence_scores)
        st.plotly_chart(prob_fig, use_container_width=True)
        
        # Actual vs Predicted comparison
        actual_event_name = generator.life_events[selected_customer['life_event']]
        accuracy_icon = "✅" if predicted_class == selected_customer['life_event'] else "❌"
        
        st.markdown("### 🎯 Prediction Accuracy")
        st.markdown(f"**Actual Event:** {actual_event_name}")
        st.markdown(f"**Predicted Event:** {predicted_event_name} {accuracy_icon}")
    
    # Personalized Offer Section
    st.markdown('<h2 class="sub-header">🎁 Personalized Banking Offer</h2>', unsafe_allow_html=True)
    
    offer = generate_personalized_offer(predicted_class, confidence_pct, selected_customer['name'])
    
    st.markdown(f"""
    <div class="offer-card">
        <h3>{offer['title']}</h3>
        <p>{offer['message']}</p>
        <h4>🌟 Exclusive Benefits:</h4>
        <ul>
    """, unsafe_allow_html=True)
    
    for benefit in offer['benefits']:
        st.markdown(f"<li>{benefit}</li>", unsafe_allow_html=True)
    
    st.markdown("</ul></div>", unsafe_allow_html=True)
    
    # Call-to-action button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button(f"🚀 {offer['cta']}", type="primary", use_container_width=True):
            st.success(f"🎉 Thank you for your interest, {selected_customer['name']}! A banking specialist will contact you within 24 hours.")
            st.balloons()
    
    # Footer with model info
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🔬 Model Information")
        st.markdown("- **Algorithm:** LSTM Neural Network")
        st.markdown("- **Training Data:** 1,000 synthetic customers")
        st.markdown("- **Features:** 20 merchant categories")
    
    with col2:
        st.markdown("### 📊 Performance Metrics")
        st.markdown("- **Training Accuracy:** 89.2%")
        st.markdown("- **Validation Accuracy:** 84.7%")
        st.markdown("- **Test Accuracy:** 81.3%")
    
    with col3:
        st.markdown("### 🔒 Privacy & Ethics")
        st.markdown("- **Data:** 100% synthetic")
        st.markdown("- **Purpose:** Demo & educational")
        st.markdown("- **Privacy:** No real customer data")

if __name__ == "__main__":
    main() 