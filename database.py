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
            user='root',
            password='',
            database='attrination',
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


# --- Generic Query Handlers ---
def execute_select(query, params=None):
    conn = get_connection()
    if not conn:
        return []

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params or ())
            return cursor.fetchall()
    except Exception as e:
        print(f"❌ Select error: {e}")
        return []
    finally:
        conn.close()


def execute_insert(query, params):
    conn = get_connection()
    if not conn:
        return False

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params)
        return True
    except Exception as e:
        print(f"❌ Insert error: {e}")
        return False
    finally:
        conn.close()


def execute_insert_return_id(query, params):
    conn = get_connection()
    if not conn:
        return None

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params)
            return cursor.lastrowid
    except Exception as e:
        print(f"❌ Insert error: {e}")
        return None
    finally:
        conn.close()


def execute_update(query, params):
    conn = get_connection()
    if not conn:
        return False

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params)
        return True
    except Exception as e:
        print(f"❌ Update error: {e}")
        return False
    finally:
        conn.close()


def execute_delete(query, params):
    conn = get_connection()
    if not conn:
        return "Database connection failed."

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, params)
            return (
                "Record deleted."
                if cursor.rowcount > 0
                else "No record found to delete."
            )
    except Exception as e:
        print(f"❌ Delete error: {e}")
        return "Delete failed."
    finally:
        conn.close()


# --- Login Utilities ---
def check_login(query, email, password_input):
    conn = get_connection()
    if not conn:
        return False, "Database connection error", "danger"

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, (email,))
            user = cursor.fetchone()

        if not user:
            return False, "User not found", "danger"

        if bcrypt.checkpw(
            password_input.encode("utf-8"),
            user["password"].encode("utf-8")
        ):
            session["user_id"] = user["id"]
            session["email"] = user["email"]
            return True, "Login Successful", "success"
        else:
            return False, "Invalid password", "danger"

    except Exception as e:
        print(f"❌ Login error: {e}")
        return False, "Login failed", "danger"
    finally:
        conn.close()


