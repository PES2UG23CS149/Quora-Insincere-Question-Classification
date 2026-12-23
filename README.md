# Quora Insincere Question Classification

A Machine Learning and Natural Language Processing (NLP) application that classifies Quora questions as sincere or insincere.

## Features

- Text preprocessing and stopword removal
- TF-IDF feature extraction with 8,000 features
- Logistic Regression, Random Forest and MLP classification
- Model evaluation using accuracy, precision, recall and F1-score
- Interactive Streamlit application
- Real-time question classidofication

## Technologies Used

Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn, Joblib and Streamlit.

## Dataset

The project uses the Quora Insincere Questions Classification dataset containing approximately 1.3 million questions. A sample of 100,000 questions was used for the current experiment.

Dataset: [https://www.kaggle.com/competitions/quora-insincere-questions-classification/data](https://www.kaggle.com/competitions/quora-insincere-questions-classification/data)

## Model Performance

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------: | --------: | -----: | -------: |
| Logistic Regression |   88.95% |    33.25% | 78.01% |   46.63% |
| Random Forest       |   93.98% |    53.15% | 23.20% |   32.30% |
| MLP Neural Network  |   93.76% |    49.46% | 41.07% |   44.88% |

Logistic Regression was selected based on the highest F1-score because the dataset is highly imbalanced.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Train the Models

Download the dataset from Kaggle and place `train.csv` in the project directory.

```bash
python main.py
```

## Results

### Model Comparison



### Confusion Matrix



## Future Improvements

- Hyperparameter tuning
- Classification threshold optimization
- Improved minority-class detection
- Contextual language models such as BERT
- Separate validation and test datasets

## Author

Chetan Nadichagi

Computer Science and Engineering, PES University
