# #IMPORTS - Import the Python libraries used in this project
import csv
import io
import os
import json
import base64
import urllib.request
import urllib.error
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# #FLASK - Create the website
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "replace-this-secret-before-deployment")

# #SYMPTOM FEATURES - Keep the same feature order for every record
SYMPTOMS = [
    "Fever", "Headache", "Cough", "Sore throat",
    "Stomach pain", "Vomiting", "Diarrhea", "Dizziness",
    "Rash", "Cold", "Body pain", "Toothache"
]

# #RAW DATA FILE - Keep this CSV in the same folder as app.py
TRAINING_FILE = os.path.join(os.path.dirname(__file__), "training_data_raw.csv")

# #GITHUB SETTINGS - Read these private values from Render environment settings
GITHUB_OWNER = os.environ.get("GITHUB_OWNER")
GITHUB_REPO = os.environ.get("GITHUB_REPO")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
GITHUB_BRANCH = os.environ.get("GITHUB_BRANCH", "main")

# #TEXT CLEANING - Make text lowercase and remove repeated/outer spaces
def clean_text(text):
    return " ".join(text.lower().split())

# #FEATURE EXTRACTION AND BINARY ENCODING - Convert raw text into 1s and 0s
def normalize_symptoms(raw_text):
    extracted = [
        clean_text(item)
        for item in raw_text.split(";")
        if clean_text(item)
    ]

    extracted_set = set(extracted)
    binary_values = [
        1 if clean_text(symptom) in extracted_set else 0
        for symptom in SYMPTOMS
    ]
    return binary_values

# #READ RAW TRAINING DATA - Load the original text responses from CSV
training_features = []
training_labels = []

with open(TRAINING_FILE, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        raw_symptom_text = row["Symptoms"]
        binary_features = normalize_symptoms(raw_symptom_text)

        training_features.append(binary_features)
        training_labels.append(row["Category"])

# #SHOW NORMALIZATION EXAMPLE - Print an example in the Render logs
with open(TRAINING_FILE, "r", newline="", encoding="utf-8") as file:
    first_record = next(csv.DictReader(file))
    raw_example = first_record["Symptoms"]
    cleaned_example = "; ".join(
        clean_text(item) for item in raw_example.split(";") if clean_text(item)
    )

    print("RAW DATA:", raw_example)
    print("CLEANED DATA:", cleaned_example)
    print("EXTRACTED SYMPTOMS:", cleaned_example.split("; "))
    print("BINARY FEATURES:", normalize_symptoms(raw_example))
    print("FEATURE ORDER:", SYMPTOMS)

# #MODEL TESTING - Divide the synthetic dataset into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(
    training_features,
    training_labels,
    test_size=0.20,
    random_state=42,
    stratify=training_labels
)

# #MODEL TRAINING - Train a simple Decision Tree
model = DecisionTreeClassifier(max_depth=8, random_state=42)
model.fit(X_train, y_train)

# #MODEL EVALUATION - Calculate accuracy on the synthetic test split
test_predictions = model.predict(X_test)
model_accuracy = accuracy_score(y_test, test_predictions)
print("Synthetic test accuracy:", round(model_accuracy * 100, 2), "%")

# #FINAL MODEL - Train the website model on all available synthetic rows
model.fit(training_features, training_labels)

# #PRECAUTIONS - Show general safety reminders for each predicted group
def get_precautions(category):
    advice = {
        "Respiratory Symptom Group": [
            "Tell a parent, guardian or school medical-room staff member how you feel.",
            "Cover coughs and sneezes and wash your hands.",
            "Avoid sharing bottles, cups or personal items.",
            "If breathing becomes difficult, get help from an adult immediately."
        ],
        "Digestive Symptom Group": [
            "Tell a parent, guardian or school medical-room staff member about your symptoms.",
            "Wash your hands carefully, especially after using the toilet.",
            "Let an adult know if symptoms continue or become worse.",
            "Do not take medicines without guidance from a parent, guardian or healthcare professional."
        ],
        "Skin Symptom Group": [
            "Tell a parent, guardian or school medical-room staff member about the skin concern.",
            "Try not to scratch or irritate the affected area.",
            "Avoid sharing towels or personal items.",
            "Ask an adult for help if the skin concern spreads or becomes worse."
        ],
        "Pain Symptom Group": [
            "Tell a parent, guardian or school medical-room staff member where you feel pain.",
            "Avoid activities that make the pain worse.",
            "Do not take medicines without guidance from a parent, guardian or healthcare professional.",
            "Get adult help if the pain is severe or getting worse."
        ],
        "General Symptom Group": [
            "Tell a parent, guardian or school medical-room staff member how you feel.",
            "Take a break from activities if you are feeling unwell.",
            "Let an adult know if new symptoms appear or existing symptoms become worse.",
            "Ask an adult for help if you are worried about how you feel."
        ]
    }

    return advice.get(category, [
        "Tell a parent, guardian or school medical-room staff member how you feel.",
        "Ask an adult for help if your symptoms continue or become worse.",
        "Do not take medicines without guidance from a responsible adult or healthcare professional."
    ])

# #GITHUB FILE URL - Address of records.csv in the separate private repository
def github_file_url():
    return (
        f"https://api.github.com/repos/{GITHUB_OWNER}/"
        f"{GITHUB_REPO}/contents/records.csv"
    )

# #GITHUB REQUEST - Send a private request to GitHub using Python
def github_request(method, payload=None):
    if not all([GITHUB_OWNER, GITHUB_REPO, GITHUB_TOKEN]):
        raise Exception("GitHub settings are missing in Render.")

    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(github_file_url(), data=body, method=method)
    req.add_header("Authorization", "Bearer " + GITHUB_TOKEN)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("Content-Type", "application/json")

    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))

# #RECORD HEADERS - Include the new name, class and other-symptom fields
RECORD_FIELDS = [
    "Timestamp",
    "Record_ID",
    "Name",
    "Class",
    "Symptoms",
    "Other_Symptoms",
    "Category"
]

# #READ PERMANENT RECORDS - Download records.csv from GitHub
def get_records():
    try:
        result = github_request("GET")
        csv_text = base64.b64decode(result["content"]).decode("utf-8")
        return csv_text, result["sha"]

    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise

        # #CREATE FIRST CSV - Add the header row if records.csv does not exist
        empty_csv = ",".join(RECORD_FIELDS) + "\n"
        payload = {
            "message": "Create records CSV",
            "content": base64.b64encode(empty_csv.encode("utf-8")).decode("utf-8"),
            "branch": GITHUB_BRANCH
        }
        github_request("PUT", payload)

        result = github_request("GET")
        csv_text = base64.b64decode(result["content"]).decode("utf-8")
        return csv_text, result["sha"]

# #SAVE PERMANENT RECORD - Append a row and update the GitHub CSV
def save_record(new_record):
    for attempt in range(3):
        old_csv, old_sha = get_records()
        old_rows = list(csv.DictReader(io.StringIO(old_csv)))
        old_rows.append(new_record)

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(old_rows)

        payload = {
            "message": "Add school project record",
            "content": base64.b64encode(output.getvalue().encode("utf-8")).decode("utf-8"),
            "branch": GITHUB_BRANCH,
            "sha": old_sha
        }

        try:
            github_request("PUT", payload)
            return
        except urllib.error.HTTPError as error:
            if error.code in (409, 422) and attempt < 2:
                continue
            raise

    raise Exception("The records file changed repeatedly. Please submit again.")

# #HOME PAGE - Show the website home page
@app.route("/")
def home():
    return render_template("home.html")

# #GET HELP - Show and process the one-step form
@app.route("/help", methods=["GET", "POST"])
def help_page():
    if request.method == "POST":
        # #GET STUDENT DETAILS - Read name and class from the form
        name = request.form.get("name", "").strip()
        student_class = request.form.get("student_class", "").strip()

        # #GET SYMPTOMS - Read the selected symptom buttons
        chosen = request.form.getlist("symptoms")
        chosen = [item for item in chosen if item in SYMPTOMS]

        # #GET OTHER INFORMATION - Read the optional text box
        other_symptoms = request.form.get("other_symptoms", "").strip()

        if not name or not student_class:
            flash("Please enter your name and class.")
            return redirect(url_for("help_page"))

        if not chosen:
            flash("Please select at least one symptom.")
            return redirect(url_for("help_page"))

        raw_text = "; ".join(chosen)

        # #NORMALIZE NEW RESPONSE - Use the same process as training data
        binary_features = normalize_symptoms(raw_text)

        # #PREDICT CATEGORY - Produce a school-project classification
        predicted_category = model.predict([binary_features])[0]

        # #CREATE CHECK-IN NUMBER - Generate a reference number for this visit
        now = datetime.now()
        # #CHECK-IN NUMBER - Give each new record the next serial number
        csv_text, file_sha = get_records()
        existing_records = list(csv.DictReader(io.StringIO(csv_text)))
        checkin_number = str(len(existing_records) + 1)

        # #PREPARE RECORD - Store the submitted details
        record = {
            "Timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "Record_ID": checkin_number,
            "Name": name,
            "Class": student_class,
            "Symptoms": raw_text,
            "Other_Symptoms": other_symptoms,
            "Category": predicted_category
        }

        try:
            # #SAVE RECORD - Save to the permanent GitHub CSV
            save_record(record)
        except Exception as error:
            print("GitHub save error:", error)
            flash("The record could not be saved. Please try again.")
            return redirect(url_for("help_page"))

        # #SHOW RESULT - Display the category, precautions and check-in number
        return render_template(
            "result.html",
            name=name,
            student_class=student_class,
            checkin_number=checkin_number,
            category=predicted_category,
            symptoms=raw_text,
            other_symptoms=other_symptoms,
            precautions=get_precautions(predicted_category)
        )

    return render_template("help.html", symptoms=SYMPTOMS)

# #RECORDS PAGE - Show every saved row from GitHub
@app.route("/records")
def records_page():
    try:
        csv_text, file_sha = get_records()
        records = list(csv.DictReader(io.StringIO(csv_text)))
        return render_template("records.html", records=records, error=None)
    except Exception as error:
        print("GitHub read error:", error)
        return render_template(
            "records.html",
            records=[],
            error="Records could not be loaded. Check the GitHub settings."
        )

# #DOWNLOAD CSV - Download the latest permanent records file
@app.route("/download")
def download_records():
    try:
        csv_text, file_sha = get_records()
        file_data = io.BytesIO(csv_text.encode("utf-8"))
        return send_file(
            file_data,
            mimetype="text/csv",
            as_attachment=True,
            download_name="records.csv"
        )
    except Exception as error:
        print("CSV download error:", error)
        flash("The CSV file could not be downloaded.")
        return redirect(url_for("records_page"))

# #RUN FLASK - Start the local development server
if __name__ == "__main__":
    app.run(debug=True)
