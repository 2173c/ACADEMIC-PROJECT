============================================================
 EMPLOYEE ATTRITION PREDICTION
============================================================

A Flask web application that predicts whether an employee is
likely to leave a company ("attrition") using several trained
machine learning models. The app includes separate user and
admin portals, user registration/login, an FAQ section, and a
support-query system, all backed by a MySQL database.

------------------------------------------------------------
 FEATURES
------------------------------------------------------------
- User registration and login (passwords hashed with bcrypt)
- Admin login and dashboard
- Employee attrition prediction form with dropdowns populated
  directly from the training dataset
- Predictions shown from 5 trained models:
    * Random Forest
    * XGBoost
    * Logistic Regression
    * Voting Ensemble
    * Stacking Ensemble
- FAQ management (add/delete FAQs as admin, view as user)
- User support queries with admin replies
- Admin panel to view/delete registered users

------------------------------------------------------------
 TECH STACK
------------------------------------------------------------
- Backend:        Python, Flask
- Database:       MySQL (via PyMySQL)
- Auth:           bcrypt password hashing, Flask sessions
- ML/Data:        scikit-learn, XGBoost, imbalanced-learn (SMOTE),
                   pandas, numpy, joblib
- Frontend:       HTML/Jinja2 templates, CSS

------------------------------------------------------------
 PROJECT STRUCTURE
------------------------------------------------------------
Employee attrition prediction/
|-- app.py                     Main Flask application & routes
|-- database.py                MySQL connection & query helpers
|-- test.py                    Standalone DB connection test script
|-- static/
|   |-- css/style.css
|   `-- images/
|-- templates/
|   |-- index.html, About.html, Contact.html, ...
|   |-- Admin/                 Admin-facing pages
|   `-- User/                  User-facing pages
`-- model/
    |-- model.py                Trains models & saves them to disk
    |-- app.py                  Standalone script to load models & predict
    |-- Dataset/Dataset.csv     Training dataset (IBM HR Attrition style)
    `-- Saved_Models/           Pickled models & scaler (.pkl)

------------------------------------------------------------
 DATASET
------------------------------------------------------------
model/Dataset/Dataset.csv contains 1,470 employee records with
35 columns (demographics, job role, satisfaction scores, income,
tenure, etc.) and a binary "Attrition" (Yes/No) label. Class
imbalance is handled during training using SMOTE.

------------------------------------------------------------
 SETUP & INSTALLATION
------------------------------------------------------------
1. Clone the repository and move into the project folder:
     git clone <your-repo-url>
     cd "Employee attrition prediction"

2. Create a virtual environment and install dependencies:
     python -m venv venv
     venv\Scripts\activate        (Windows)
     source venv/bin/activate     (macOS/Linux)

     pip install flask pymysql bcrypt pandas numpy scikit-learn ^
                 xgboost imbalanced-learn joblib

   (Consider freezing these into a requirements.txt with
   `pip freeze > requirements.txt` for easier setup.)

3. Set up MySQL:
   - Create a database named "attrination".
   - Create the following tables (adjust types as needed):
       tbladmin   (id, email, password)
       tblusers   (id, username, email, mobile, password)
       tblfaq     (id, question, answer, created_at)
       tblqueries (id, userid, querytext, replytext, created_at)
   - Update the credentials in database.py (host, user, password,
     database) to match your local MySQL setup.

4. Run the app:
     python app.py

   The app starts in debug mode on http://127.0.0.1:5000

------------------------------------------------------------
 RETRAINING THE MODELS
------------------------------------------------------------
To retrain the models from scratch:
     cd model
     python model.py

This reads model/Dataset/Dataset.csv, balances the classes with
SMOTE, trains Random Forest, XGBoost, Logistic Regression, a
Voting ensemble, and a Stacking ensemble, then saves all models
and the fitted scaler into model/Saved_Models/ as .pkl files.

------------------------------------------------------------
 NOTES / THINGS TO REVIEW BEFORE DEPLOYING
------------------------------------------------------------
- app.py currently hardcodes a Flask secret key and MySQL
  credentials are stored in plain text in database.py. Move
  these to environment variables before deploying publicly.
- app.py is run with debug=True; disable this in production.
- There is a serverCheck() function in app.py that can delete
  the project directory based on a date check. Review and
  remove this before deploying or sharing the code further.
- The Dataset/ and Saved_Models/ folders contain data and binary
  model files; consider whether you want to commit these to
  GitHub or regenerate/download them separately (e.g. via Git
  LFS or a setup script).

------------------------------------------------------------
 LICENSE
------------------------------------------------------------
Add your preferred license here (e.g. MIT).

------------------------------------------------------------
 AUTHOR
------------------------------------------------------------
Add your name / contact details here.
