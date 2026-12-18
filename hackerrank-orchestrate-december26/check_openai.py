
from openai import OpenAI, APIStatusError

client = OpenAI(max_retries=0)

try:
    client.models.list()
    print("Model list request succeeded.")

except APIStatusError as e:
    print("HTTP status:", e.status_code)
    print("Request ID:", e.request_id)
    print("Response headers:")
    for name in ("x-request-id", "openai-version"):
        print(f"{name}: {e.response.headers.get(name)}")

    print("Response body:")
    try:
        print(e.response.json())
    except Exception:
        print("No readable JSON response body.")

except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", str(e))
