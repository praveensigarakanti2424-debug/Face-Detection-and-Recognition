import os
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMP_FILE = os.path.join(BASE_DIR, "employees.xlsx")

app = Flask(__name__)


def init_employee_file():
    """Create employees.xlsx if it doesn't exist."""
    if not os.path.exists(EMP_FILE):
        df = pd.DataFrame(columns=["emp_id", "name", "department", "created_at"])
        df.to_excel(EMP_FILE, index=False)


@app.route("/", methods=["GET"])
def index():
    return render_template("register.html")


@app.route("/register", methods=["POST"])
def register():
    emp_id = request.form.get("emp_id", "").strip()
    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()

    if not emp_id or not name:
        # simple validation
        return "Employee ID and Name are required. Go back and try again."

    init_employee_file()

    # Load existing data
    df = pd.read_excel(EMP_FILE)

    # Check if emp_id already exists
    if (df["emp_id"].astype(str) == str(emp_id)).any():
        msg = f"Employee ID {emp_id} already exists!"
        return render_template("success.html", message=msg)

    # Append new row
    new_row = {
        "emp_id": emp_id,
        "name": name,
        "department": department,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(EMP_FILE, index=False)

    msg = f"Employee {name} (ID: {emp_id}) registered successfully!"
    return render_template("success.html", message=msg)


if __name__== "__main__":
    # Run Flask app
    app.run(debug=True)