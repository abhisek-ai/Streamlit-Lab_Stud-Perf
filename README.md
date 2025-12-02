# Streamlit Student Performance Prediction Lab 

A simple, self-contained Streamlit application that predicts student pass/fail using just 4 features.

## Lab Objectives

Learn to:
- Build a complete ML application with Streamlit
- Handle file uploads and JSON processing
- Create interactive dashboards with real-time predictions
- Load and use trained models directly in Streamlit
- Design user-friendly interfaces with feedback

## Quick Start (Only 3 Steps!)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
Or install individually:
```bash
pip install streamlit scikit-learn pandas numpy
```

### 2. Train the Model
```bash
python train.py
```
This creates the model files in `Streamlit_Labs/model/` folder.

### 3. Run Streamlit Dashboard
```bash
cd Streamlit_Labs/src
streamlit run Dashboard.py
```

That's it! Visit http://localhost:8501

## Simple Project Structure
```
Streamlit_Lab/
├── Streamlit_Labs/
│   ├── src/
│   │   └── Dashboard.py     # Main dashboard
│   ├── model/
│   │   ├── student_model.pkl    # Trained model
│   │   └── student_scaler.pkl   # Data scaler
│   └── data/
│       ├── test.json        # Good student example
│       ├── test_poor.json   # Poor student example
│       └── test_avg.json    # Average student example
├── train.py                 # Model training script
├── requirements.txt         # Just 4 packages!
└── README.md               # This file
```

## Simple Features (Only 4!)

| Feature | Range | Description |
|---------|-------|-------------|
| `study_hours` | 0-20 | Weekly study hours |
| `attendance` | 0-100 | Class attendance % |
| `assignments` | 0-10 | Completed assignments |
| `previous_score` | 0-100 | Last test score % |

## JSON Format
```json
{
    "student_data": {
        "study_hours": 8.5,
        "attendance": 85.0,
        "assignments": 7.5,
        "previous_score": 72.0
    }
}
```

## How to Use

1. **Upload JSON**: Click "Choose JSON file" in sidebar
2. **Or Manual Input**: Expand "Manual Input" section
3. **Predict**: Click "🎯 Predict Result" button
4. **See Results**: Pass/Fail with confidence percentage

## Dashboard Features

- **Model Status Indicator**: Shows if model is loaded ✅
- **File Upload**: Drag & drop JSON files
- **Manual Input Option**: Type values directly
- **Real-time Preview**: See uploaded data instantly
- **Visual Results**: 
  - Pass → Green success message + balloons 🎈
  - Fail → Red warning + improvement tips
- **Confidence Metrics**: Shows prediction certainty
- **Smart Recommendations**: Personalized improvement suggestions

## Test with Sample Data

Three sample files are created automatically:
- `test.json` - Good student (likely pass)
- `test_poor.json` - Struggling student (likely fail)  
- `test_avg.json` - Average student (borderline)

## Customization Ideas

Change this to predict anything with 4 features:

**Example 1: Flower Growth**
- sunlight_hours
- water_amount  
- soil_quality
- temperature

**Example 2: Customer Satisfaction**
- wait_time
- product_quality
- price_rating
- service_score

**Example 3: Exercise Success**
- workout_hours
- diet_score
- sleep_quality
- stress_level

Just update the feature names and retrain!

## Troubleshooting

**Model not found?**
- Run `python train.py` first
- Check if `model/` folder exists

**Wrong predictions?**
- Model accuracy is ~85-90%
- Check if input values are realistic

**Port already in use?**
```bash
streamlit run Dashboard.py --server.port 8502
```

## Model Details

- **Algorithm**: Logistic Regression
- **Accuracy**: ~85-90%
- **Training samples**: 640
- **Test samples**: 160
- **Preprocessing**: StandardScaler normalization

## Pro Tips

1. The model is cached using `@st.cache_resource` for speed
2. Manual input allows quick testing without files
3. Confidence shows how sure the model is
4. The model considers all 4 features together

## Learning Extensions

1. **Change the model**: Try RandomForest or SVM
2. **Add visualizations**: Plot feature importance
3. **Database storage**: Save predictions to SQLite
4. **Add more features**: Extend to 6-8 features
5. **Multi-class**: Predict grades (A/B/C/D/F) instead

## Screenshots 
<img width="1920" height="1080" alt="Screenshot 2025-12-01 at 9 19 57 PM (2)" src="https://github.com/user-attachments/assets/27f674e1-60c6-4ef8-b739-4089417b6180" />
<img width="1920" height="1080" alt="Screenshot 2025-12-01 at 9 20 02 PM (2)" src="https://github.com/user-attachments/assets/62d10dba-bb29-4f4f-bdbe-aa9c40517dba" />

