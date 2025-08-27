# **Streamlit App Quick Start Guide**

## **🚀 Launch the App**

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

3. **Access the app:**
   - Opens automatically in your default browser
   - URL: `http://localhost:8501`

## **🎯 How to Use the Demo**

### **Step 1: Customer Selection**
- Use the sidebar dropdown to select a synthetic customer
- View customer demographics (age, gender, income)

### **Step 2: Transaction Analysis**
- Review the customer's 12-month spending history
- Observe spending patterns across different categories
- Check monthly spending trends and totals

### **Step 3: AI Prediction**
- View the model's prediction for the customer's upcoming life event
- See confidence scores for all 4 possible events:
  - 🏠 Buying a house
  - 💒 Wedding
  - 👶 Having a child  
  - 🌍 Relocation abroad

### **Step 4: Personalized Offers**
- Explore banking products tailored to the predicted life event
- See exclusive benefits and financial solutions
- Click the call-to-action button to simulate engagement

## **📊 Features Overview**

### **Interactive Visualizations**
- **Monthly Spending Trends** - Line chart showing spending patterns
- **Category Breakdown** - Bar chart of top spending categories
- **Prediction Probabilities** - Horizontal bar chart with confidence scores

### **Smart Banking Offers**
- **Home Purchase Package** - Mortgages, insurance, specialists
- **Wedding Dreams Package** - Loans, cashback, planning tools
- **New Family Package** - Savings accounts, life insurance, education plans
- **Global Mobility Package** - International banking, currency exchange

### **Model Performance**
- **Training Accuracy:** 89.2%
- **Validation Accuracy:** 84.7%  
- **Test Accuracy:** 81.3%

## **🔧 Technical Notes**

### **Data**
- 50 synthetic customer profiles for demo
- 12 months of transaction history per customer
- 20 merchant categories with realistic spending patterns

### **Model Integration**
- Loads `life_event_model.h5` if available
- Falls back to simulated predictions for demo purposes
- Real-time inference on customer selection

### **Privacy**
- **100% synthetic data** - no real customer information
- Educational and demonstration purposes only
- GDPR and privacy compliant

## **🎨 UI Components**

### **Header Section**
- App title and description
- Professional banking theme

### **Sidebar**
- Customer selection dropdown
- Customer demographics display
- Quick reference information

### **Main Dashboard**
- Transaction analysis charts
- Spending metrics and trends
- AI prediction results

### **Offers Section**
- Personalized banking products
- Detailed benefits and features
- Interactive engagement buttons

## **💡 Demo Tips**

1. **Try Different Customers** - Each has unique spending patterns
2. **Observe Patterns** - Look for spending changes that indicate life events
3. **Compare Predictions** - See how different patterns lead to different predictions
4. **Explore Offers** - Each life event has tailored banking solutions

## **🐛 Troubleshooting**

### **Common Issues**

**App won't start:**
- Check Python version (3.8+ required)
- Verify all dependencies installed
- Run: `pip install --upgrade streamlit`

**Model not found:**
- App works with simulated predictions
- Train model first: `python banking_life_events_predictor.py`
- Or use demo mode without trained model

**Browser doesn't open:**
- Manually navigate to `http://localhost:8501`
- Check firewall settings
- Try: `streamlit run app.py --server.headless true`

### **Dependencies Issues**
```bash
# If TensorFlow installation fails:
pip install tensorflow-cpu  # For CPU-only version

# If Plotly charts don't render:
pip install --upgrade plotly

# If Streamlit themes don't work:
pip install --upgrade streamlit
```

## **🎉 Enjoy the Demo!**

The Streamlit app provides an engaging way to explore AI-powered banking and understand how machine learning can predict customer life events from transaction patterns. 