Insightra

Intelligent Multi-Agent System for Automated Data Analysis

Transform Raw Data into Meaningful Insights.

Insightra is an intelligent data analysis platform that automates dataset preprocessing, exploratory data analysis, machine learning workflows, data visualization and analytical report generation through a coordinated multi-agent system.

---

Overview

Insightra simplifies the data analysis process by coordinating specialized agents to perform different analytical tasks.

Users can upload CSV or Excel datasets and generate meaningful analytical insights through an automated workflow.

Key Features

- CSV and Excel dataset upload
- Dataset preview and management
- Automated data preprocessing
- Exploratory Data Analysis (EDA)
- Multi-agent orchestration
- Machine learning model training
- Classification and regression
- Clustering support
- Prediction and model evaluation
- Interactive data visualizations
- Automated PDF report generation
- CSV report export
- Analysis history
- User authentication and access control

Workflow

START
  |
  v
Dataset Upload
  |
  v
Data Collection Agent
  |
  v
Data Preprocessing Agent
  |
  v
EDA Agent
  |
  v
ML Preparation Agent
  |
  v
Machine Learning
  |
  v
Visualization
  |
  v
Report Preparation Agent
  |
  v
PDF / CSV Export
  |
  v
END

Project Structure

Insightra/
│
├── agents/
│   ├── base.py
│   ├── data_collection.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── ml_preparation.py
│   ├── orchestrator.py
│   └── report_preparation.py
│
├── core/
│   ├── auth.py
│   ├── database.py
│   ├── datasets.py
│   ├── ml_engine.py
│   └── reports.py
│
├── routes/
│   ├── admin_routes.py
│   ├── analysis_routes.py
│   ├── auth_routes.py
│   ├── dashboard_routes.py
│   ├── dataset_routes.py
│   ├── ml_routes.py
│   └── report_routes.py
│
├── static/
│   ├── css/
│   └── js/
│
├── templates/
│
├── models/
├── app.py
├── config.py
├── requirements.txt
├── .gitignore
└── README.md

Installation

1. Clone Repository

git clone https://github.com/vaishnavi-da36/Insightra.git

2. Navigate to Project

cd Insightra

3. Create Virtual Environment

python -m venv venv

4. Activate Environment

.\venv\Scripts\Activate.ps1

5. Install Dependencies

pip install -r requirements.txt

6. Start Application

python app.py

7. Access Application

http://127.0.0.1:5000

Technology Overview

- Python
- Flask
- SQLite
- Pandas
- NumPy
- Scikit-learn
- Chart.js
- HTML
- CSS
- JavaScript
- ReportLab

Security

- Password hashing
- Session-based authentication
- CSRF protection
- Protected routes
- User-specific data access
- Secret key protection

Data Protection

The following local data is excluded from the public repository:

- Application database
- Uploaded datasets
- Processed datasets
- Generated reports
- Local trained model files
- Secret configuration files

Project Objectives

1. Automate repetitive data analysis tasks.
2. Simplify dataset understanding and preprocessing.
3. Coordinate specialized analytical agents.
4. Support machine learning workflows.
5. Generate meaningful visual insights.
6. Automate analytical report generation.

Developer

Vaishnavi R

GitHub: https://github.com/vaishnavi-da36

Repository

https://github.com/vaishnavi-da36/Insightra

---

Insightra – Making Data Analysis Smarter, Simpler and More Efficient.