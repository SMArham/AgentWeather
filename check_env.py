"""
Environment & API Readiness Checker for AgentWeather.
Verifies configured API keys across .env, OS env, and Streamlit secrets.
"""
from utils import get_secret

REQUIRED_SECRETS = ["OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "HOPSWORKS_API_KEY", "GROQ_API_KEY"]


def verify_environment() -> None:
    """Checks environment variables and displays live vs fallback status."""
    print("\n🔑 AGENTWEATHER ENVIRONMENT & API READINESS")
    print("-" * 55)
    for key in REQUIRED_SECRETS:
        status = "✅ Configured (LIVE)" if get_secret(key) else "⚠️ Not Set (Using Fallback/Open-Meteo)"
        print(f"  {key:<22}: {status}")
    print("-" * 55 + "\n")


if __name__ == "__main__":
    verify_environment()
