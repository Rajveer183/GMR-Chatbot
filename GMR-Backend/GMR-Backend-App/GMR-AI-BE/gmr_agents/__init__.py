"""GMR DISCOM agentic layer: intent router + MDM/WFM sub-agents over the
live Athena/Postgres data lake (db_connection/). Separate from backend/'s
existing SQLite/CSV agent -- see README.md in this folder for how the two
relate and why this is its own FastAPI app rather than a route bolted onto
backend/main.py.
"""
