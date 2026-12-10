from ai_detector import predict_threat


result = predict_threat(
    method="POST",
    action="login_attempt:unknown",
    status_code=401,
    failed_login_count=12,
    request_count=20
)

print("Threat Prediction:", result)
