import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Linear Regression Learning System", layout="wide")

st.title("🎓 Interactive Linear Regression Learning System")
st.markdown("Designed for Engineering Students to demystify Machine Learning.")

# --- 1. DATASET INPUT ---
st.header("1. 📂 Dataset Input")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Preview:**", df.head())
    with col2:
        st.write(f"**Shape:** {df.shape}")
        st.write("**Types:**", df.dtypes)

    # --- 2. PREPROCESSING (Requirement 2) ---
    st.header("2. ⚙️ Preprocessing Interface")
    with st.expander("Why Preprocessing?"):
        st.write("ML models need clean data. We handle missing values and scale features to ensure the math works correctly.")
    
    if df.isnull().values.any():
        if st.checkbox("Handle Missing Values (Mean Imputation)"):
            df = df.fillna(df.mean(numeric_only=True))
            st.success("Missing values filled with column means!")

    # --- 3. EDA (Requirement 3) ---
    st.header("3. 📊 Exploratory Data Analysis")
    target = st.selectbox("Select Target (Y)", df.columns)
    feature = st.selectbox("Select Feature (X)", [c for c in df.columns if c != target])
    
    fig_eda = px.scatter(df, x=feature, y=target, title="Feature vs Target Relationship")
    st.plotly_chart(fig_eda)

    # --- 4. LEARNING MODULE (Requirement 4 & 9) ---
    st.header("4. 🧠 Learning Module & Math Intuition")
    st.latex(r"Hypothesis: \hat{y} = \beta_0 + \beta_1x")
    st.info("The Goal: Find Beta 0 (Intercept) and Beta 1 (Slope) that minimize the error.")

    # --- 5. TRAINING CONFIG (Requirement 5) ---
    st.header("5. ⚙️ Training Configuration")
    test_size = st.slider("Test Set Size (%)", 10, 50, 20)
    
    X = df[[feature]]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

    # --- 6. MODEL TRAINING & VISUALIZATION ---
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    st.header("6. 📈 Model Visualization")
    
    # Calculate the line for the graph
    x_range = np.linspace(X.min(), X.max(), 100)
    y_range = lr_model.predict(pd.DataFrame(x_range, columns=[feature]))
    
    # FIX: Removed 'name' argument which caused the TypeError
    fig_res = px.scatter(df, x=feature, y=target, title="Data Points & Regression Line")
    
    # Adding the red line
    fig_res.add_scatter(x=x_range.reshape(-1), y=y_range, mode='lines', name='Regression Line', line=dict(color='red'))
    st.plotly_chart(fig_res)
    
    st.write(f"**Learned Intercept (β₀):** {lr_model.intercept_:.4f}")
    st.write(f"**Learned Slope (β₁):** {lr_model.coef_[0]:.4f}")

    # --- 7. PREDICTION & INFERENCE ---
    st.header("7. 🔮 Prediction & Step-by-Step Logic")
    user_input = st.number_input(f"Enter a value for {feature}", value=float(df[feature].mean()))
    
    # FIX: Using a DataFrame for prediction to keep column names consistent
    input_df = pd.DataFrame([[user_input]], columns=[feature])
    prediction = lr_model.predict(input_df)[0]
    
    st.subheader("How the computer calculated this:")
    st.latex(fr"Prediction = {lr_model.intercept_:.4f} + ({lr_model.coef_[0]:.4f} \times {user_input})")
    st.success(f"Final Predicted Value: **{prediction:.4f}**")
   # --- 8. EVALUATION METRICS (Requirement 8) ---
    st.header("8. 📏 Evaluation Metrics")
    
    # FIX: Using 'lr_model' to match the training section above
    y_pred = lr_model.predict(X_test)
    
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("MAE", f"{metrics.mean_absolute_error(y_test, y_pred):.4f}")
    with col_m2:
        st.metric("MSE", f"{metrics.mean_squared_error(y_test, y_pred):.4f}")
    with col_m3:
        st.metric("R² Score", f"{metrics.r2_score(y_test, y_pred):.4f}")

    st.info("💡 **Tip for Report:** A higher R² score (closer to 1.0) means your model is a great fit for the data!")