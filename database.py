# ──────────────────────────────────────────
#  database.py  —  MongoDB version
#
#  INSTALL:
#      pip install pymongo motor
#
#  MongoDB runs on port 27017 by default
# ──────────────────────────────────────────

from pymongo import MongoClient
from datetime import datetime

# ─────────────────────────────────────────
# Connect to MongoDB
# ─────────────────────────────────────────
# MongoDB runs locally on port 27017
client = MongoClient("mongodb://localhost:27017")

# Select the database (created automatically!)
db = client["sentiment_db"]

# Select the collection (like a table in SQL)
# This is also created automatically!
predictions_collection = db["predictions"]

print("✅ Connected to MongoDB!")