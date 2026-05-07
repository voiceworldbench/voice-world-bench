from google.adk.cli.fast_api import get_fast_api_app
from fastapi.responses import RedirectResponse
import uvicorn
import os

agents_dir = os.path.dirname(os.path.abspath(__file__))
# Let's see if we can provide a custom agent loader or just pass agents_dir="."
# Let's try...
app = get_fast_api_app(
    agents_dir=agents_dir,
    web=False,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)
