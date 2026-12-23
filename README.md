# 🌐 AI Language Detector

> **An interactive Machine Learning application that automatically detects the language of user-entered text using Natural Language Processing (NLP).**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)](https://streamlit.io/)
[![Scikit--learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![NLP](https://img.shields.io/badge/NLP-Language%20Detection-purple)](https://en.wikipedia.org/wiki/Natural_language_processing)
[![Accuracy](https://img.shields.io/badge/Model%20Accuracy-95.3%25-success)](#-model-performance)

---

## 🚀 Overview

**AI Language Detector** is a Machine Learning-based NLP application that predicts the language of a given text.

The project uses:

- 🧠 **Multinomial Naive Bayes** for classification
- 🔤 **CountVectorizer** for converting text into numerical features
- 🖥️ **Streamlit** for the interactive web interface
- 📊 A dataset containing **22,000 text samples**
- 🌍 **22 different languages**
- 🎯 Approximately **95.3% test accuracy**

The trained model and vectorizer are saved using `joblib` and loaded by the Streamlit application for real-time predictions.

The Streamlit frontend uses the already-trained model files rather than retraining the model every time the application starts.

---

## ✨ Features

### 🔍 Language Detection
Enter or paste any text into the application and click **Detect Language** to get the predicted language.

### 📈 Prediction Confidence
The application can display the model's confidence percentage for the predicted language when probability estimates are available.

### 🌓 Light & Dark Mode
Switch between a clean **Light Mode** and modern **Dark Mode** from the sidebar.

### 🕘 Recent Prediction History
The application keeps the latest predictions in the current Streamlit session so you can quickly review previous inputs and results.

### ⚡ Fast Predictions
Because the trained model and vectorizer are loaded from saved files and cached using Streamlit's resource caching, the application avoids unnecessary model loading on every interaction.

### 🛡️ Error Handling
The application checks whether the required model files exist and provides meaningful error messages if something goes wrong.

### 🎨 Modern UI
The interface includes:

- Responsive Streamlit layout
- Styled result cards
- Gradient background
- Animated decorative elements
- Theme-aware colors
- Clear and Detect buttons
- Sidebar settings

---

## 🧠 Machine Learning Workflow

The project follows a simple NLP classification pipeline:

```text
                ┌──────────────────────┐
                │   Input Text         │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │   CountVectorizer    │
                │ Text → Numerical     │
                │ Features             │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │ Multinomial Naive    │
                │ Bayes Classifier     │
                └──────────┬───────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │ Predicted Language   │
                │ + Confidence Score   │
                └──────────────────────┘
```

---

## 📚 Dataset

The project uses a language classification dataset containing:

| Property | Value |
|---|---:|
| Total Samples | **22,000** |
| Features | **Text, Language** |
| Number of Languages | **22** |
| Task | Multiclass Text Classification |

### 🌍 Supported Languages

The dataset contains the following language classes:

- 🇪🇪 Estonian
- 🇸🇪 Swedish
- 🇹🇭 Thai
- 🇮🇳 Tamil
- 🇳🇱 Dutch
- 🇯🇵 Japanese
- 🇹🇷 Turkish
- 🇻🇦 Latin
- 🇵🇰 Urdu
- 🇮🇩 Indonesian
- 🇵🇹 Portuguese
- 🇫🇷 French
- 🇨🇳 Chinese
- 🇰🇷 Korean
- 🇮🇳 Hindi
- 🇪🇸 Spanish
- 🇦🇫 Pushto
- 🇮🇷 Persian
- 🇷🇴 Romanian
- 🇷🇺 Russian
- 🇬🇧 English
- 🇸🇦 Arabic

> **Note:** The dataset label is written as `Portugese` in the original dataset.

---

## ⚙️ Model Development

The model was trained using the following pipeline:

### 1. Load Dataset

```python
data = pd.read_csv('language (1).csv')
```

The dataset contains two main columns:

```text
Text
language
```

### 2. Feature Extraction

Text data is converted into numerical features using:

```python
CountVectorizer()
```

```python
cv = CountVectorizer()
X = cv.fit_transform(x)
```

### 3. Train-Test Split

The dataset is divided into training and testing sets using:

```python
train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)
```

### 4. Model Training

The classifier used is:

```python
MultinomialNB()
```

The model is trained with:

```python
model.fit(X_train, y_train)
```

### 5. Model Evaluation

The trained model achieves approximately:

```text
Accuracy: 95.32%
```

The application reports this as approximately **95.3%**.

---

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | **95.32%** |
| Rounded Accuracy | **95.3%** |
| Classification Type | Multiclass |
| Algorithm | Multinomial Naive Bayes |
| Feature Extraction | CountVectorizer |

The 95.3% figure is based on the project's actual train/test configuration and is stored as the reported test accuracy in the application.

---

## 🖥️ Application Interface

The application provides a simple workflow:

1. Enter text in the text box
2. Click **🔍 Detect Language**
3. The text is transformed using the saved CountVectorizer
4. The trained Naive Bayes model predicts the language
5. The predicted language is displayed
6. Model confidence is shown when available
7. The prediction is added to recent history

The prediction pipeline directly transforms the input text and passes it to the trained classifier.

---

## 📂 Project Structure

```text
LangDetect_AI/
│
├── app.py
├── NLP_Model.ipynb
├── language (1).csv
├── language_model.pkl
├── count_vectorizer.pkl
├── requirements.txt
└── README.md
```

### File Description

| File | Description |
|---|---|
| `app.py` | Streamlit application |
| `NLP_Model.ipynb` | Model training notebook |
| `language (1).csv` | Language detection dataset |
| `language_model.pkl` | Saved trained Multinomial Naive Bayes model |
| `count_vectorizer.pkl` | Saved CountVectorizer |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

The application expects `language_model.pkl` and `count_vectorizer.pkl` to be available alongside the application file.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| 🐍 Python | Programming Language |
| 🧠 Scikit-learn | Machine Learning |
| 🔤 CountVectorizer | Text Feature Extraction |
| 📊 Multinomial Naive Bayes | Language Classification |
| 🎨 Streamlit | Web Application |
| 💾 Joblib | Model Serialization |
| 🔢 NumPy | Numerical Operations |
| 🐼 Pandas | Dataset Handling |

The current application dependencies include Streamlit, Scikit-learn, Joblib and NumPy.

---

## 💻 Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/LangDetect_AI.git
cd LangDetect_AI
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

### 3️⃣ Activate the Environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

### 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 5️⃣ Make Sure Model Files Exist

Keep these files in the same project directory:

```text
language_model.pkl
count_vectorizer.pkl
```

The application performs a file-existence check before loading the saved model and vectorizer.

### 6️⃣ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🎯 How to Use

### Step 1
Launch the Streamlit application.

### Step 2
Enter or paste a sentence into:

```text
Enter text to analyze
```

### Step 3
Click:

```text
🔍 Detect Language
```

### Step 4
View:

```text
Detected Language
+
Model Confidence
```

### Step 5
Use **🧹 Clear** whenever you want to reset the current prediction.

---

## 🔬 Example

### Input

```text
Hello, how are you today?
```

### Output

```text
Detected Language
English

Model confidence: XX.XX%
```

> The confidence value depends on the model's probability distribution for the particular input.

---

## 🧩 How Prediction Works

For every input sentence:

```text
User Input
    ↓
Text Preprocessing / Vectorization
    ↓
CountVectorizer
    ↓
Numerical Feature Representation
    ↓
Multinomial Naive Bayes
    ↓
Language Prediction
    ↓
Probability / Confidence
    ↓
Streamlit Result Card
```

The application uses `predict()` for the final language prediction and, when supported by the loaded model, uses `predict_proba()` to calculate the displayed confidence percentage.

---

## 💡 Why This Project?

Language detection is a practical NLP classification problem with applications in:

- 🌍 Multilingual applications
- 💬 Chat applications
- 🔎 Search systems
- 📄 Document processing
- 🌐 Content localization
- 🤖 AI assistants
- 📰 News/article classification
- 📱 Social media analysis

This project demonstrates how traditional Machine Learning techniques can be used to build a practical NLP application with a user-friendly interface.

---

## 📌 Key Learning Outcomes

Through this project, I explored:

- Natural Language Processing
- Text classification
- Feature extraction using CountVectorizer
- Multinomial Naive Bayes
- Train-test splitting
- Model evaluation
- Model serialization with Joblib
- Streamlit application development
- Session state management
- Prediction confidence
- Interactive UI design
- Error handling in ML applications

---

## 🔮 Future Improvements

Some possible improvements for future versions:

- [ ] Add more language classes
- [ ] Improve performance on very short text
- [ ] Add confusion matrix visualization
- [ ] Add precision, recall and F1-score
- [ ] Compare Naive Bayes with other ML algorithms
- [ ] Experiment with TF-IDF features
- [ ] Add character-level NLP features
- [ ] Add multilingual text preprocessing
- [ ] Deploy the application online
- [ ] Add automated model retraining
- [ ] Add batch CSV prediction
- [ ] Add API support using FastAPI

---

## ⚠️ Limitations

Although the model achieves approximately **95.3% test accuracy**, predictions may still be affected by:

- Very short text
- Mixed-language sentences
- Transliteration
- Spelling mistakes
- Similar-looking languages
- Unusual vocabulary
- Text containing multiple languages

The confidence score should therefore be treated as a model estimate rather than a guarantee of correctness.

---

## 🔐 Model & Data

The Streamlit application is designed for **inference using pre-trained artifacts**. It loads the saved model and vectorizer rather than retraining them during normal application usage.

---

## 👨‍💻 Author

**Sachin Patel**

Built with ❤️ using **Python, NLP, Scikit-learn & Streamlit**.

---

## ⭐ If You Like This Project

If you found this project useful or interesting:

⭐ **Star the repository**

🍴 **Fork the project**

🐛 **Report issues**

💡 **Suggest improvements**

🤝 **Contributions are welcome!**

---

## 📜 License

This project can be used for learning and educational purposes. Add a specific open-source license such as **MIT License** if you want to formally define reuse and distribution permissions.
