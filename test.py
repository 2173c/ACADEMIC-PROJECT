# Database.py
import pymysql
from pymysql import MySQLError
from flask import session, flash
import bcrypt

# --- Database Connection ---
def get_connection():
    try:
        connection = pymysql.connect(
            host='localhost',
            user='root',              # MySQL username
            password='',              # MySQL password
            database='attrination',   # Database name
            port=3306,
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True
        )

        print("✅ Database connected successfully!")
        return connection

    except MySQLError as e:
        print("❌ Error while connecting to MySQL")
        print(f"   Error Type: {type(e).__name__}")
        print(f"   Error Message: {e}")
        return None


# --- Optional: Test connection ---
if __name__ == "__main__":
    conn = get_connection()

    if conn:
        print("🔌 Connection object is valid.")
        conn.close()
        print("🔒 Database connection closed.")
    else:
        print("⚠️ Database connection failed.")
