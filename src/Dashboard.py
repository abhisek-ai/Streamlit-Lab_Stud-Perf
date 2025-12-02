import json
import streamlit as st
import pickle
import numpy as np
from pathlib import Path
from streamlit.logger import get_logger

# Path to the model file
MODEL_PATH = Path(__file__).resolve().parent.parent / 'model' / 'student_model.pkl'
SCALER_PATH = Path(__file__).resolve().parent.parent / 'model' / 'student_scaler.pkl'

# Logger for debugging
LOGGER = get_logger(__name__)

# Cache model loading for better performance
@st.cache_resource
def load_model():
    """Load the trained model and scaler"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler, True
    except FileNotFoundError:
        LOGGER.error("Model files not found")
        return None, None, False

def predict_student_performance(model, scaler, student_data):
    """Make prediction using the loaded model"""
    # Prepare features
    features = np.array([[
        student_data['study_hours'],
        student_data['attendance'],
        student_data['assignments'],
        student_data['previous_score']
    ]])
    
    # Scale and predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    confidence = max(probability) * 100
    
    return prediction, confidence

def run():
    # Configure page
    st.set_page_config(
        page_title="Student Performance Predictor",
        page_icon="📚",
    )
    
    # Load model once
    model, scaler, model_loaded = load_model()
    
    # Sidebar
    with st.sidebar:
        st.info("📊 Model Status")
        if model_loaded:
            st.success("Model loaded ✅")
        else:
            st.error("Model not found ❌")
            st.write("Please run train.py first")
        
        st.markdown("---")
        st.info("📁 Upload Student Data")
        
        # File upload
        student_file = st.file_uploader('Choose JSON file', type=['json'])
        
        if student_file:
            st.write('**Data Preview:**')
            student_data = json.load(student_file)
            st.json(student_data)
            st.session_state["student_data"] = student_data.get('student_data')
            st.session_state["data_uploaded"] = True
        else:
            st.session_state["data_uploaded"] = False
            
        # Predict button
        predict_button = st.button('🎯 Predict Result', type='primary', use_container_width=True)
        
        # Manual input option
        st.markdown("---")
        with st.expander("⌨️ Manual Input (Optional)"):
            study_hours = st.number_input("Study Hours/Week", 0.0, 20.0, 8.0, 0.5)
            attendance = st.number_input("Attendance %", 0.0, 100.0, 75.0, 1.0)
            assignments = st.number_input("Assignments Done", 0.0, 10.0, 5.0, 0.5)
            previous_score = st.number_input("Previous Score", 0.0, 100.0, 60.0, 1.0)
            
            if st.button("Use Manual Values"):
                st.session_state["student_data"] = {
                    "study_hours": study_hours,
                    "attendance": attendance,
                    "assignments": assignments,
                    "previous_score": previous_score
                }
                st.session_state["data_uploaded"] = True
                st.success("Manual data loaded!")

    # Main content
    st.title("📚 Student Performance Predictor")
    st.markdown("### Predict Pass/Fail based on 4 simple features")
    
    # Create columns for metrics
    col1, col2, col3 = st.columns(3)
    
    # Display current data if available
    if st.session_state.get("data_uploaded") and st.session_state.get("student_data"):
        st.markdown("#### 📋 Current Student Data:")
        data = st.session_state["student_data"]
        
        col1.metric("Study Hours", f"{data['study_hours']:.1f} hrs/week")
        col2.metric("Attendance", f"{data['attendance']:.0f}%")
        col3.metric("Assignments", f"{data['assignments']:.1f}/10")
        
        st.metric("Previous Test Score", f"{data['previous_score']:.0f}%")
    
    # Prediction section
    if predict_button:
        if not model_loaded:
            st.error("⚠️ Cannot predict - Model not loaded!")
            st.info("Please run `python train.py` to train the model first")
        elif not st.session_state.get("data_uploaded"):
            st.warning("📁 Please upload student data or use manual input")
        else:
            # Make prediction
            with st.spinner('Analyzing performance...'):
                student_data = st.session_state["student_data"]
                prediction, confidence = predict_student_performance(model, scaler, student_data)
            
            # Display results
            st.markdown("---")
            st.markdown("### 🎓 Prediction Results")
            
            if prediction == 1:
                st.success(f"## Result: **PASS** ✅")
                st.balloons()
                st.metric("Confidence", f"{confidence:.1f}%", delta=f"+{confidence-50:.1f}%")
                
                # Positive feedback
                st.markdown("#### 💪 Great Performance!")
                st.info("""
                **Strengths:**
                - Good study habits maintained
                - Strong attendance record
                - Consistent assignment completion
                
                **Advice:** Keep up the excellent work!
                """)
            else:
                st.error(f"## Result: **FAIL** ❌")
                st.metric("Risk Level", f"{confidence:.1f}%", delta=f"-{50-confidence:.1f}%")
                
                # Improvement suggestions
                st.markdown("#### 📈 Improvement Plan")
                
                # Analyze weak areas
                weak_areas = []
                if student_data['study_hours'] < 5:
                    weak_areas.append("- **Increase study hours** to at least 8 hours/week")
                if student_data['attendance'] < 70:
                    weak_areas.append("- **Improve attendance** to above 80%")
                if student_data['assignments'] < 5:
                    weak_areas.append("- **Complete more assignments** (aim for 7+)")
                if student_data['previous_score'] < 50:
                    weak_areas.append("- **Focus on fundamentals** to improve test scores")
                
                if weak_areas:
                    st.warning("**Action Items:**\n" + "\n".join(weak_areas))
    
    # Information section
    with st.expander("ℹ️ How it Works"):
        st.markdown("""
        This predictor uses a **Logistic Regression** model trained on student performance data.
        
        **Input Features:**
        1. **Study Hours** (0-20): Weekly hours dedicated to studying
        2. **Attendance** (0-100%): Percentage of classes attended
        3. **Assignments** (0-10): Number of assignments completed
        4. **Previous Score** (0-100%): Score from the last test
        
        **Model Performance:**
        - Accuracy: ~85-90% on test data
        - Uses StandardScaler for feature normalization
        - Binary classification: Pass (1) or Fail (0)
        
        **Pass Criteria:**
        The model considers all features together. Generally:
        - Study Hours > 6 + Attendance > 75% + Assignments > 6 = Likely Pass
        - Any feature significantly low = Higher fail risk
        """)
    
    # Sample data section
    with st.expander("📝 Sample JSON Format"):
        st.code("""
{
    "student_data": {
        "study_hours": 8.5,
        "attendance": 85.0,
        "assignments": 7.5,
        "previous_score": 72.0
    }
}
        """, language='json')

if __name__ == "__main__":
    run()