from flask import Flask, render_template_string, request, redirect, url_for, session
import os
import pandas as pd
import datetime
import shutil
from vector import build_or_load_vector
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA

# Flask setup
app = Flask(__name__)
app.secret_key = "super_secret_key"  # change in production

# File paths
CREDENTIALS_FILE = "login_credentials.txt"
CSV_FILE = "leave_balance_2025.csv"
PERSIST_DIR = "chroma_db"

# Load credentials
def load_credentials():
    creds = {}
    if os.path.exists(CREDENTIALS_FILE):
        with open(CREDENTIALS_FILE, "r") as f:
            for line in f:
                if line.strip():
                    uid, pwd = line.strip().split(",")
                    creds[uid.strip()] = pwd.strip()
    return creds

credentials = load_credentials()

# Build QA chain helper
def build_qa_chain():
    vectorstore = build_or_load_vector(CSV_FILE, persist_dir=PERSIST_DIR)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    llm = OllamaLLM(model="llama3.2")
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# HTML Templates
login_template = """
<!DOCTYPE html>
<html>
<head>
  <title>Login</title>
</head>
<body>
  <h2>Login</h2>
  {% if error %}<p style="color:red;">{{ error }}</p>{% endif %}
  <form method="POST">
    <label>UserID:</label><br>
    <input type="text" name="username"><br>
    <label>Password:</label><br>
    <input type="password" name="password"><br><br>
    <input type="submit" value="Login">
  </form>
</body>
</html>
"""

chat_template = """
<!DOCTYPE html>
<html>
<head>
  <title>Leave Balance Chat</title>
</head>
<body>
  <h2>Welcome {{ user }}</h2>

  <h3>Ask a Question about your leaves:</h3>
  <form method="POST">
    <input type="text" name="query" size="60">
    <input type="submit" name="ask" value="Ask">
  </form>

  {% if response %}
    <h4>Response:</h4>
    <p>{{ response }}</p>
  {% endif %}

  <h3>Apply for Leave</h3>
  <form method="POST">
    <label>Start Date:</label>
    <input type="date" name="start_date" required><br><br>
    <label>End Date:</label>
    <input type="date" name="end_date" required><br><br>
    <input type="submit" name="apply" value="Submit Leave Application">
  </form>

  {% if leave_msg %}
    <p style="color:blue;">{{ leave_msg }}</p>
  {% endif %}

  <br><a href="{{ url_for('logout') }}">Logout</a>
</body>
</html>
"""

def get_user_record(uid):
    """Fetch user record from CSV by UserID"""
    if not os.path.exists(CSV_FILE):
        return None
    df = pd.read_csv(CSV_FILE)
    user_row = df[df["UserID"].astype(str).str.strip() == uid]
    if not user_row.empty:
        return user_row.iloc[0]
    return None

def working_days_between(start_date, end_date):
    """Count working days between two dates (exclude Sat, Sun)."""
    day_count = 0
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:  # 0-4 = Mon-Fri
            day_count += 1
        current += datetime.timedelta(days=1)
    return day_count

def update_user_leaves(uid, start_date, end_date):
    """Update leaves in CSV if possible. Returns message."""
    global qa_chain

    today = datetime.date.today()
    min_start = today + datetime.timedelta(days=1)

    if start_date < min_start:
        return f"Start date must be at least {min_start.strftime('%Y-%m-%d')}"

    if end_date < start_date:
        return "End date cannot be before start date."

    applied = working_days_between(start_date, end_date)

    df = pd.read_csv(CSV_FILE)
    idx = df.index[df["UserID"].astype(str).str.strip() == uid].tolist()
    if not idx:
        return "User record not found."
    i = idx[0]

    used = int(df.at[i, "UsedLeaves"])
    remaining = int(df.at[i, "RemainingLeaves"])

    if applied <= 0:
        return "Invalid leave range."
    if applied > remaining:
        return f"Leave application rejected. Only {remaining} leaves remaining."

    # Approve leave
    df.at[i, "UsedLeaves"] = used + applied
    df.at[i, "RemainingLeaves"] = remaining - applied
    df.to_csv(CSV_FILE, index=False)

    # 🔄 Force refresh vector DB right after CSV update
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)
    qa_chain = build_qa_chain()

    return f"Leave application approved! {applied} working days deducted."

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        uid = request.form["username"].strip()
        pwd = request.form["password"].strip()
        if uid in credentials and credentials[uid] == pwd:
            session["user"] = uid
            return redirect(url_for("chat"))
        else:
            return render_template_string(login_template, error="Invalid credentials")
    return render_template_string(login_template, error=None)

@app.route("/chat", methods=["GET", "POST"])
def chat():
    if "user" not in session:
        return redirect(url_for("login"))

    uid = session["user"]
    response, leave_msg = None, None

    if request.method == "POST":
        if "ask" in request.form:
            query = request.form["query"]
            query = f"My UserID is {uid}. {query}"  # restrict context

            # 🔄 Always rebuild vector DB before answering
            if os.path.exists(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR, ignore_errors=True)
            qa_chain = build_qa_chain()   # <- rebuild fresh each time

            response = qa_chain.run(query)

        elif "apply" in request.form:
            try:
                start_str = request.form["start_date"]
                end_str = request.form["end_date"]
                start_date = datetime.datetime.strptime(start_str, "%Y-%m-%d").date()
                end_date = datetime.datetime.strptime(end_str, "%Y-%m-%d").date()
                leave_msg = update_user_leaves(uid, start_date, end_date)

                # 🔄 Rebuild vector DB immediately after apply
                if os.path.exists(PERSIST_DIR):
                    shutil.rmtree(PERSIST_DIR, ignore_errors=True)
                qa_chain = build_qa_chain()   # <- refresh here too

            except Exception as e:
                leave_msg = f"Error: {str(e)}"

    return render_template_string(
        chat_template,
        user=uid,
        response=response,
        leave_msg=leave_msg,
    )


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
