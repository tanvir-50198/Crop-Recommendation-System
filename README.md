# 🌾 Crop Recommendation System

An AI-powered crop recommendation web application that helps users identify suitable crops based on soil properties, climate conditions, water availability, nutrient levels, and crop-growing schedules.

The application uses a trained machine learning classification model to rank suitable crops and display prediction confidence. It is built with Python and Streamlit.

## 🚀 Live Demo

[Open the Crop Recommendation System](https://crop-recommendation-system198.streamlit.app/)

## ✨ Features

- **AI-based crop recommendation:** Predicts suitable crops from field and environmental conditions.
- **Ranked recommendations:** Displays the best-matching crop and alternative recommendations with confidence scores.
- **Interactive field inputs:** Collects soil, climate, nutrient, water, and crop-calendar information.
- **Quick-start presets:** Includes example field configurations that users can load and modify.
- **Batch prediction:** Upload a CSV containing multiple field records and generate recommendations in one run.
- **CSV template and export:** Download a template for batch input and export prediction results.
- **Prediction history:** Review recommendations made during the current app session and export the history.
- **Input validation:** Reports missing columns, invalid numeric values, and previously unseen categorical values.
- **Feedback form:** Allows users to submit feedback, which is saved locally by the application.

## 🧠 Machine Learning

The project includes a model-training and evaluation notebook: `crop_recommendation_new_dataset.ipynb`.

### Dataset

- Dataset file: `Crop_Dataset.csv`
- Records: **57,000**
- Original columns: **23**
- Target column: `CROPS`
- Model input features: **13**

The notebook removes nine columns identified in the notebook as leakage/reference-limit columns:

`TYPE_OF_CROP`, `SOIL_PH_HIGH`, `CROPDURATION_MAX`, `MAX_TEMP`, `WATERREQUIRED_MAX`, `RELATIVE_HUMIDITY_MAX`, `N_MAX`, `P_MAX`, `K_MAX`.

### Input features

The model uses the following 13 features:

| Feature | Type | Description |
|---|---|---|
| `SOIL` | Categorical | Soil type |
| `SEASON` | Categorical | Growing season |
| `SOWN` | Categorical | Sowing month |
| `HARVESTED` | Categorical | Harvest month |
| `WATER_SOURCE` | Categorical | Irrigation or rain-fed water source |
| `SOIL_PH` | Numerical | Soil pH |
| `CROPDURATION` | Numerical | Crop duration in days |
| `TEMP` | Numerical | Temperature |
| `WATERREQUIRED` | Numerical | Water requirement/availability value used by the dataset |
| `RELATIVE_HUMIDITY` | Numerical | Relative humidity |
| `N` | Numerical | Nitrogen |
| `P` | Numerical | Phosphorus |
| `K` | Numerical | Potassium |

### Preprocessing and training

The notebook uses a `ColumnTransformer` inside scikit-learn pipelines:

- `StandardScaler` for numerical features.
- `OneHotEncoder` for categorical features.
- `LabelEncoder` for the target labels.
- An 80/20 stratified train-test split with `random_state=42`.
- Five-fold cross-validation for model evaluation.

### Model comparison

The notebook compares nine classification algorithms. According to the included `model_comparison_results.csv`, **Random Forest** achieved the highest final score and was selected as the best model.

| Model | Accuracy | Macro F1 | Final rank |
|---|---:|---:|---:|
| Random Forest | 99.99% | 99.99% | 1 |
| XGBoost | 99.99% | 99.99% | 2 |
| Hist Gradient Boosting | 99.96% | 99.96% | 3 |
| Extra Trees | 99.89% | 99.89% | 4 |
| Decision Tree | 99.89% | 99.89% | 5 |
| SVM | 99.48% | 99.48% | 6 |
| Logistic Regression | 99.46% | 99.46% | 7 |
| KNN | 98.98% | 98.98% | 8 |
| Gaussian Naive Bayes | 96.43% | 96.61% | 9 |

*These are the evaluation values recorded in the project's model comparison CSV. Results depend on the dataset and evaluation setup; they do not guarantee the same performance on real-world farms or unseen conditions.*

## 🛠️ Technologies Used

- **Language:** Python
- **Web application:** Streamlit
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn, XGBoost
- **Model persistence:** Joblib / Pickle
- **Visualization:** Streamlit charts and data tables
- **Development:** Jupyter Notebook

## 📁 Project Structure

```text
Crop-Recommendation-System/
│
├── app.py
├── Crop_Dataset.csv
├── crop_recommendation_new_dataset.ipynb
├── best_crop_model.pkl
├── crop_label_encoder.pkl
├── model_comparison_results.csv
├── requirements.txt
│
├── model/
│   ├── model.pkl
│   ├── minmaxscaler.pkl
│   └── standscaler.pkl
│
├── static/
│   └── img.jpg
│
└── templates/
    └── index.html
```

The Streamlit application loads `best_crop_model.pkl` and `crop_label_encoder.pkl` from the same directory as `app.py`.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Crop-Recommendation-System
```

### 2. Create a virtual environment (recommended)

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

> Make sure `best_crop_model.pkl` and `crop_label_encoder.pkl` are present beside `app.py` before starting the application.

## 📄 Batch Prediction CSV Format

For batch predictions, upload a CSV file containing all 13 model input columns listed in the **Input features** section.

The application provides a downloadable CSV template from the Batch page. Use that template to avoid column-name or formatting issues.

- Maximum upload size: **10 MB**
- Rows with missing or non-numeric numerical values are skipped and reported.
- Unseen categorical values are reported because predictions for those rows may be less reliable.
- Results can be downloaded as a CSV file.

## 📊 Model Artifacts

| File | Purpose |
|---|---|
| `best_crop_model.pkl` | Selected trained machine learning pipeline |
| `crop_label_encoder.pkl` | Encodes and decodes crop target labels |
| `model_comparison_results.csv` | Evaluation and ranking results for compared models |
| `model/` | Additional model and scaler artifacts included in the repository |

## ⚠️ Limitations

- Recommendations are based on patterns learned from the available dataset.
- Prediction confidence is a model score, not a guarantee of crop success or a calibrated probability of agricultural yield.
- Actual crop suitability can also depend on local weather, pests, disease, farming practices, seed varieties, and other factors not represented in the model inputs.
- Use the recommendations as decision-support information, not as a replacement for local agricultural or soil-testing advice.
- Prediction history is maintained for the current Streamlit session and is cleared when the page is reloaded.
- Feedback is saved to a local `feedback.json` file where the application is running. On hosted platforms, local file persistence may not be permanent.

## 🔮 Future Improvements

- Add location-aware recommendations using regional weather and soil data.
- Integrate live weather information.
- Add explainability to show which field factors influence a recommendation.
- Improve validation using independent, real-world agricultural datasets.
- Add persistent user accounts and prediction history.

## 👨‍💻 Author

**Abdur Rahman Tanvir**

- GitHub: [tanvir-50198](https://github.com/tanvir-50198)
- LinkedIn: [Tanvir Rahman](https://www.linkedin.com/in/tanvir-rahman-698328335/)

---

⭐ If you find this project useful, consider giving the repository a star.
