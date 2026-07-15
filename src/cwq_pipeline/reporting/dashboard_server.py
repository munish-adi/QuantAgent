"""Lightweight web server utility to launch the interactive Streamlit dashboard."""

import logging
import subprocess
import sys

logger = logging.getLogger("dashboard_server")


def serve_dashboard(port: int = 8000) -> None:
    """Launch the interactive Streamlit dashboard as a subprocess.

    Args:
        port: Listening port.
    """
    logger.info(f"Launching CrowdWisdom Streamlit Dashboard on port {port}...")

    # Construct the command to launch streamlit on the selected port
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "dashboard/app.py",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]

    try:
        # Run streamlit server synchronously
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        logger.info("Stopping Streamlit dashboard server...")
    except Exception as e:
        logger.error(f"Failed to start Streamlit dashboard: {e}")
        raise e
