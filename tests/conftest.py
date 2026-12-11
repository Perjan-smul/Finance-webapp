import os

# Tests draaien offline en zonder AI-kosten
os.environ["DEMO_MODE"] = "1"
os.environ["AI_ENABLED"] = "0"
os.environ.setdefault("CACHE_DIR", "/tmp/finance-webapp-test-cache")
