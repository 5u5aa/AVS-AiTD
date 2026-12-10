import csv
from collections import defaultdict


input_file = "dataset/generated_web_activity_dataset.csv"
output_file = "dataset/training_dataset.csv"


failed_logins = defaultdict(int)
request_counts = defaultdict(int)
not_found_counts = defaultdict(int)
unauthorized_counts = defaultdict(int)


with open(input_file, "r", newline="") as infile:
    reader = csv.DictReader(infile)

    rows = list(reader)


# The generated dataset is already chronological,
# but we sort it to make sure events are processed in time order.
rows.sort(key=lambda row: row["timestamp"])


with open(output_file, "w", newline="") as outfile:
    writer = csv.writer(outfile)

    writer.writerow([
        "timestamp",
        "ip_address",
        "method",
        "action",
        "status_code",
        "failed_login_count",
        "request_count",
        "not_found_count",
        "unauthorized_count",
        "label"
    ])

    for row in rows:
        ip_address = row["ip_address"]
        action = row["action"]
        status_code = row["status_code"]

        # Count the current request
        request_counts[ip_address] += 1

        # Count failed login attempts
        if action.startswith("login_attempt:") and status_code == "401":
            failed_logins[ip_address] += 1

        # Count 404 responses
        if action == "page_not_found":
            not_found_counts[ip_address] += 1

        # Count unauthorized activity
        if "unauthorized" in action:
            unauthorized_counts[ip_address] += 1

        writer.writerow([
            row["timestamp"],
            ip_address,
            row["method"],
            action,
            status_code,
            failed_logins[ip_address],
            request_counts[ip_address],
            not_found_counts[ip_address],
            unauthorized_counts[ip_address],
            row["label"]
        ])


print("Training dataset created successfully.")
print(f"Output file: {output_file}")