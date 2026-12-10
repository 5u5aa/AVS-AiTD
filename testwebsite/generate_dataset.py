import random
import csv
from datetime import datetime, timedelta


OUTPUT_FILE = "dataset/generated_web_activity_dataset.txt"
CSV_OUTPUT_FILE = "dataset/generated_web_activity_dataset.csv"

NORMAL_USERS = [
    "192.168.1.10",
    "192.168.1.20",
    "192.168.1.30",
    "192.168.1.40",
    "192.168.1.50",
    "192.168.1.60",
    "192.168.1.70",
]

SUSPICIOUS_USERS = [
    "192.168.1.100",
    "192.168.1.110",
    "192.168.1.120",
    "192.168.1.130",
    "192.168.1.140",
]


def random_email():
    names = [
        "user",
        "john",
        "sara",
        "ahmed",
        "maria",
        "test",
        "admin",
    ]

    domains = [
        "gmail.com",
        "example.com",
        "mail.com",
    ]

    return f"{random.choice(names)}{random.randint(1, 999)}@{random.choice(domains)}"


def normal_session(ip, start_time):
    events = []

    actions = [
    ("GET", "home_page", 200),
    ("GET", "search:python", 200),
    ("GET", "search:cybersecurity", 200),
    ("GET", "search:networking", 200),
    ("GET", "file_download", 200),
    ("POST", "login_attempt", 200),
    ("POST", "logout", 200),

    # Occasional normal errors
    ("GET", "page_not_found", 404),
    ("POST", "login_attempt", 401),
    ]

    number_of_requests = random.randint(5, 20)

    current_time = start_time

    for _ in range(number_of_requests):
        current_time += timedelta(
            seconds=random.randint(10, 120)
        )

        method, action, status_code = random.choice(actions)

        if action == "login_attempt":
            action = f"login_attempt:{random_email()}"

        events.append(
            (
                current_time,
                ip,
                method,
                action,
                status_code,
                "normal",
            )
        )

    return events


def brute_force_session(ip, start_time):
    events = []

    current_time = start_time

    # Some normal activity before the suspicious behavior
    events.append(
        (
            current_time,
            ip,
            "GET",
            "home_page",
            200,
            "normal",
        )
    )

    current_time += timedelta(seconds=20)

    # Repeated failed login attempts
    number_of_attempts = random.randint(5, 15)

    for _ in range(number_of_attempts):
        current_time += timedelta(
            seconds=random.randint(1, 8)
        )

        events.append(
            (
                current_time,
                ip,
                "POST",
                f"login_attempt:{random_email()}",
                401,
                "suspicious",
            )
        )

    return events


def unauthorized_access_session(ip, start_time):
    events = []

    current_time = start_time

    # Normal request first
    events.append(
        (
            current_time,
            ip,
            "GET",
            "home_page",
            200,
            "normal",
        )
    )

    current_time += timedelta(seconds=30)

    # Unauthorized administrator access
    events.append(
        (
            current_time,
            ip,
            "POST",
            "unauthorized_admin_access",
            403,
            "suspicious",
        )
    )

    current_time += timedelta(seconds=15)

    # Unauthorized file access
    events.append(
        (
            current_time,
            ip,
            "GET",
            "unauthorized_file_access",
            403,
            "suspicious",
        )
    )

    return events


def scanning_session(ip, start_time):
    events = []

    current_time = start_time

    # Rapid requests producing many 404 responses
    number_of_requests = random.randint(10, 25)

    for _ in range(number_of_requests):
        current_time += timedelta(
            seconds=random.randint(1, 5)
        )

        events.append(
            (
                current_time,
                ip,
                "GET",
                "page_not_found",
                404,
                "suspicious",
            )
        )

    return events


def main():
    total_sessions = 800

    events = []

    start_date = datetime.now() - timedelta(days=30)

    for _ in range(total_sessions):

        if random.random() < 0.70:
            ip = random.choice(NORMAL_USERS)

            session_start = start_date + timedelta(
                seconds=random.randint(
                    0,
                    30 * 24 * 60 * 60
                )
            )

            events.extend(
                normal_session(ip, session_start)
            )

        else:
            ip = random.choice(SUSPICIOUS_USERS)

            session_start = start_date + timedelta(
                seconds=random.randint(
                    0,
                    30 * 24 * 60 * 60
                )
            )

            scenario = random.choice([
                brute_force_session,
                unauthorized_access_session,
                scanning_session,
            ])

            events.extend(
                scenario(ip, session_start)
            )

    events.sort(key=lambda x: x[0])

    # Create clean raw log file
    with open(OUTPUT_FILE, "w") as file:
        for (
            timestamp,
            ip_address,
            method,
            action,
            status_code,
            label,
        ) in events:

            file.write(
                f"{timestamp.isoformat()} | "
                f"{ip_address} | "
                f"{method} | "
                f"{action} | "
                f"{status_code}\n"
            )

    # Create labeled CSV for machine learning
    with open(CSV_OUTPUT_FILE, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow([
            "timestamp",
            "ip_address",
            "method",
            "action",
            "status_code",
            "label"
        ])

        for (
            timestamp,
            ip_address,
            method,
            action,
            status_code,
            label,
        ) in events:

            writer.writerow([
                timestamp.isoformat(),
                ip_address,
                method,
                action,
                status_code,
                label
            ])

    print("Behavior-based dataset generated successfully.")
    print(f"Total records: {len(events)}")
    print(f"Raw log: {OUTPUT_FILE}")
    print(f"Labeled CSV: {CSV_OUTPUT_FILE}")


if __name__ == "__main__":
    main()