from flask import Flask, render_template, request
from datetime import datetime
import os

app = Flask(__name__)

LOG_FILE = "logs/web_activity.log"


def write_log(action, status_code=200):
    os.makedirs("logs", exist_ok=True)

    timestamp = datetime.now().isoformat()

    with open(LOG_FILE, "a") as file:
        file.write(
            f"{timestamp} | {request.remote_addr} | "
            f"{request.method} | {action} | {status_code}\n"
        )


@app.route("/")
def home():
    write_log("home_page")
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")

        write_log(f"login_attempt:{username}", 401)

        return "Login attempt recorded."

    write_log("login_page")
    return render_template("index.html")


@app.route("/search") 
def search():
    query = request.args.get("q", "")
    write_log(f"search:{query}")
    return f"Search recorded: {query}"


@app.errorhandler(404) 
def page_not_found(error):
    write_log("page_not_found", 404)
    return "Page not found.", 404


@app.route("/admin") 
def admin():
    write_log("unauthorized_admin_access", 403)
    return "Access denied.", 403


@app.route("/logout") 
def logout():
    write_log("logout")
    return "Logged out."


@app.route("/download") 
def download():
    write_log("file_download")
    return "File download recorded."


@app.route("/admin/download") 
def admin_download():
    write_log("unauthorized_file_access", 403)
    return "Access denied.", 403

if __name__ == "__main__":
    app.run(debug=True)