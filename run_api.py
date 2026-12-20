"""Run FastAPI server. Execute from project root: python run_api.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("PORT", 8050))  # or set PORT=8000 to use 8000
    host = os.environ.get("HOST", "127.0.0.1")  # use 0.0.0.0 for LAN access
    print(f"Starting Hydra API at http://{host}:{port}")
    print(f"Open in browser: http://{host}:{port}/")
    print("Press Ctrl+C to stop.")
    # Load app in same process so sys.path is used
    from api.main import app
    uvicorn.run(app, host=host, port=port, reload=False)
