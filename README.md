# UM Student Course Grade & Performance Tracker (Base 15)

An interactive Streamlit web application that calculates current course standing under a **Base 15 grading system**, determines the exact final exam score needed to hit target grade tiers, and uses a Machine Learning model (`RandomForestClassifier`) to predict a student's final performance track before the final exam.

<img width="1471" height="917" alt="image" src="https://github.com/user-attachments/assets/fdbe89ff-6c37-4a6e-9161-334900eaf4fb" />


**Live App:** [View on Streamlit Community Cloud](https://um-gradetracker-hxpyfxzgczzvnistaipz3r.streamlit.app/)

---

## Features

* **Pre-Final Grade Calculator:** Computes current raw and Base 15 standing based on completed coursework (60% of the final grade).
* **Target Score Breakdown:** Calculates the exact raw 4th exam percentage required to achieve Passing (75), Good (80), Very Good (85), Distinction (90), and High Distinction (95).
* **ML Track Prediction:** Uses a trained Random Forest classifier to predict whether a student is `At-Risk`, `Need Support`, `On-Track`, or `Excelling`, along with probability percentages for each tier.
* **What-If Exam 4 Simulator:** Lets students test different Exam 4 scores to preview their final Base 15 grade and Grade Point Equivalent.

---

## Grading System (Base 15)

### Component Weights

| Component | Weight |
| :--- | :---: |
| Exam 1 | 10% |
| Exam 2 | 10% |
| Exam 3 | 10% |
| Quizzes & Assignments | 10% |
| Activities | 20% |
| Exam 4 (Final Exam) | 40% |
| **Total** | **100%** |

### Transmutation Formula

```text
Base 15 Grade = (Total Raw Weighted Percentage × 0.85) + 15
```

The resulting Base 15 grade is rounded to the nearest whole number and mapped to the following scale:

| Rounded Grade | Grade Point | Description |
| :---: | :---: | :--- |
| 95 – 100 | 4.0 | High Distinction |
| 90 – 94 | 3.5 | Distinction |
| 85 – 89 | 3.0 | Very Good |
| 80 – 84 | 2.5 | Good |
| 75 – 79 | 2.0 | Passing |
| Below 75 | 1.0 | Failure |

---

## Project Structure

```text
├── app.py              # Main Streamlit dashboard and calculators
├── train_model.py      # Script to generate training data and train the ML model
├── grade_model.pkl     # Saved RandomForestClassifier model
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/Graerin22/UM-Grade_Tracker.git
   cd UM-Grade_Tracker
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model (optional)**
   A pre-trained `grade_model.pkl` is already included. To retrain it from scratch:
   ```bash
   python train_model.py
   ```

4. **Launch the app**
   ```bash
   streamlit run app.py
   ```

---

## Tech Stack

* **Frontend & Deployment:** Streamlit / Streamlit Community Cloud
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, Joblib

---

## Note on the ML Model

The included `grade_model.pkl` is trained on synthetic student performance data for demonstration and testing purposes. To adapt the predictor for a real course, replace the synthetic data generator in `train_model.py` with an anonymized historical CSV dataset and re-run `python train_model.py`.

## Author
* **Name:** Niño Rey A. Gealon
* **Course:** BS in Computer Science
