# Student Dropout Risk Model

An early-warning model that predicts which students are at elevated risk of dropping out — so academic advisors can intervene before outcomes become hard to reverse.

**Tools:** Python · Pandas · Scikit-learn · Matplotlib · Seaborn · Jupyter

---

## Problem

Student dropout is one of the most preventable — but also most damaging — outcomes in higher education. By the time it's visible (missed registration, failed courses, disappeared), it's often too late. This project asks:

> Using only the signals available from a student's first two semesters, can we reliably identify those at high risk of dropping out?

## Dataset

Synthetic dataset of **1,500 undergraduate students** across six programs, with fields modeled on what a typical Student Information System (SIS) exposes.

| Category | Fields |
|---|---|
| Demographics | gender, age at enrollment, program |
| Background | high school GPA, entrance exam score, first-generation flag, scholarship |
| Semester 1 performance | credits enrolled, credits passed, GPA |
| Semester 2 performance | credits enrolled, credits passed, GPA |
| Engagement | attendance rate, weekly hours worked |
| Financial | financial aid gap (USD) |
| Target | `dropped_out` (0/1) |

Dropout rate: ~16%.

File: [`data/student_dropout.csv`](data/student_dropout.csv)

## Key Visuals

### Retention vs. Dropout
![Dropout Distribution](images/01_dropout_distribution.png)

### Dropout Rate by Program
![Dropout by Program](images/02_dropout_by_program.png)

### Semester 1 GPA by Outcome
Students who eventually drop out have a clearly lower Semester 1 GPA distribution — a strong early signal.

![S1 GPA](images/03_s1_gpa_by_status.png)

### Attendance Rate by Outcome
![Attendance](images/04_attendance_by_status.png)

### Top Predictors
![Feature Importance](images/05_feature_importance.png)

### Risk Segmentation
A simple rule-based segmentation shows how sharply dropout risk escalates as signals compound.

![Risk](images/06_risk_segmentation.png)

## Methodology

1. **EDA** — compared distributions of every feature between retained and dropout cohorts.
2. **Preprocessing** — standardized numeric features, one-hot encoded program and gender.
3. **Train/test split** — 80/20 stratified to preserve the dropout class ratio.
4. **Model** — `LogisticRegression` with `class_weight='balanced'` for interpretability and calibrated probabilities.
5. **Evaluation** — ROC-AUC, precision/recall, and a confusion matrix on held-out data.
6. **Risk tiering** — translated predicted probabilities into four advisor-friendly tiers (Low / Moderate / High / Very High).

## Results

- **ROC-AUC:** ~0.88 (strong separation)
- **Recall on dropout class:** ~0.75 — catches most at-risk students before end of year one
- **Strongest predictors:** Semester 2 GPA, Semester 1 GPA, attendance rate, credit-pass ratio, and financial aid gap.

> *Exact numbers vary with random seed; run the notebook to reproduce.*

## Recommendations

1. **Trigger advisor outreach when Semester 1 GPA < 2.5 OR attendance < 75%.** These two signals alone identify a large share of eventual dropouts.
2. **Match first-generation students with dedicated success counselors** — they carry elevated risk even controlling for grades.
3. **Route students with large financial aid gaps to emergency aid / work-study programs** before the gap forces a withdrawal.
4. **Pilot program-specific interventions** for the programs with the highest observed dropout rates.
5. **Use the four-tier risk output to allocate advisor time** — weekly check-ins for Very High, biweekly for High, monthly for Moderate.

## Project Structure

```
student-dropout-risk/
├── data/
│   └── student_dropout.csv
├── images/
│   ├── 01_dropout_distribution.png
│   ├── 02_dropout_by_program.png
│   ├── 03_s1_gpa_by_status.png
│   ├── 04_attendance_by_status.png
│   ├── 05_feature_importance.png
│   └── 06_risk_segmentation.png
├── notebook/
│   └── student_dropout_risk.ipynb
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/AbubakarrKargbo/student-dropout-risk.git
cd student-dropout-risk
pip install -r requirements.txt
jupyter notebook notebook/student_dropout_risk.ipynb
```

## Author

**Abubakarr Kargbo** — Data Analyst based in Alexandria, VA.
M.S. Big Data Analytics, Bay Atlantic University.

- LinkedIn: [linkedin.com/in/abubakarrkargbo](https://linkedin.com/in/abubakarrkargbo)
- GitHub: [github.com/AbubakarrKargbo](https://github.com/AbubakarrKargbo)
- Email: abubakarrjid@gmail.com
