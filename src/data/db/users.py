"""Riders and their thresholds."""
import pandas as pd
from .dialect import Row, integrity_errors, operational_errors
from .core import backup_db, connect
from src.i18n import t

DEFAULT_FTP, DEFAULT_LTHR = 200, 170
DEFAULT_W_PRIME = 20000          # joules, when the rider has not given theirs

def save_user(name, ftp=None, lthr=None, weight=70.0, height=175.0, w_prime=None):
    """
    ftp / lthr None: stored as the defaults but flagged to be estimated from the rider's rides.
    w_prime (joules) None: DEFAULT_W_PRIME; a ride that uses more than it raises the figure (see the Power section).
    """
    try:
        with connect() as conn:
            conn.execute("""INSERT INTO users (name, ftp, lthr, weight, height, ftp_auto, lthr_auto, w_prime)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                         (name, DEFAULT_FTP if ftp is None else ftp, DEFAULT_LTHR if lthr is None else lthr,
                          weight, height, int(ftp is None), int(lthr is None),
                          DEFAULT_W_PRIME if not w_prime else float(w_prime)))
        return True, t("User saved successfully!")
    except integrity_errors():
        return False, t("User already exists.")
    except Exception as e:
        return False, t("Database Error: {e}", e=e)

def set_user_thresholds(user_name, ftp=None, lthr=None, auto_ftp=None, auto_lthr=None):
    """
    Sets FTP and/or LTHR by hand (which stops them following the data), or switches them back to
    "estimate from my rides" with auto_ftp / auto_lthr=True (the value stays until the next estimate).
    """
    with connect() as conn:
        if ftp is not None:
            conn.execute("UPDATE users SET ftp = ?, ftp_auto = 0 WHERE name = ?", (int(round(ftp)), user_name))
        if lthr is not None:
            conn.execute("UPDATE users SET lthr = ?, lthr_auto = 0 WHERE name = ?", (int(round(lthr)), user_name))
        if auto_ftp:
            conn.execute("UPDATE users SET ftp_auto = 1 WHERE name = ?", (user_name,))
        if auto_lthr:
            conn.execute("UPDATE users SET lthr_auto = 1 WHERE name = ?", (user_name,))

def set_user_timezone(user_name, timezone):
    """The rider's IANA time zone ('Europe/Madrid'); None or an unknown name goes back to this computer's zone."""
    from src.analysis.dates import valid_timezone
    with connect() as conn:
        conn.execute("UPDATE users SET timezone = ? WHERE name = ?", (valid_timezone(timezone), user_name))

def set_user_language(user_name, language):
    """The rider's language ('es'); None or a language the app does not have goes back to following the browser."""
    from src.i18n import available_languages
    code = language if language in available_languages(include_unreleased=True) else None
    with connect() as conn:
        conn.execute("UPDATE users SET language = ? WHERE name = ?", (code, user_name))

def set_user_body(user_name, weight, height):
    """Sets the rider's weight (kg, 20-300) and height (cm, 100-250). Returns False for values outside those ranges."""
    try:
        weight, height = float(weight), float(height)
    except (TypeError, ValueError):
        return False
    if not (20 <= weight <= 300 and 100 <= height <= 250):
        return False
    with connect() as conn:
        conn.execute("UPDATE users SET weight = ?, height = ? WHERE name = ?", (weight, height, user_name))
    return True

MAX_HR_RANGE = (120, 230)
REST_HR_RANGE = (30, 110)


def set_user_hr(user_name, max_hr=None, rest_hr=None):
    """
    Sets the rider's maximum and resting heart rate (bpm), used by TRIMP. None (or 0) clears a value. Returns False,
    and changes nothing, for values outside 120-230 / 30-110 bpm or a resting rate not below the maximum.
    """
    def clean(v, lo, hi):
        if v in (None, "", 0):
            return None
        try:
            v = int(round(float(v)))
        except (TypeError, ValueError):
            raise ValueError
        if not lo <= v <= hi:
            raise ValueError
        return v
    try:
        mx, rs = clean(max_hr, *MAX_HR_RANGE), clean(rest_hr, *REST_HR_RANGE)
    except ValueError:
        return False
    if mx is not None and rs is not None and rs >= mx:
        return False
    with connect() as conn:
        conn.execute("UPDATE users SET max_hr = ?, rest_hr = ? WHERE name = ?", (mx, rs, user_name))
    return True


SEXES = ('m', 'f')


def set_user_sex(user_name, sex):
    """Sets the rider's sex for the Banister TRIMP constants: 'm', 'f', or None to clear. Returns False otherwise."""
    if sex not in SEXES and sex is not None:
        return False
    with connect() as conn:
        conn.execute("UPDATE users SET sex = ? WHERE name = ?", (sex, user_name))
    return True


GOAL_NAME_MAX = 80


def set_user_goal(user_name, name, date):
    """Sets the rider's goal event (a name and a date) or clears it with date=None. Returns False if invalid."""
    if date is None or date == "":
        name, date = None, None
    else:
        try:
            date = pd.Timestamp(date).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return False
        name = (str(name or "").strip()[:GOAL_NAME_MAX]) or None
    with connect() as conn:
        conn.execute("UPDATE users SET goal_name = ?, goal_date = ? WHERE name = ?", (name, date, user_name))
    return True


def set_user_w_prime(user_name, w_prime):
    """Sets the rider's W' (joules)."""
    with connect() as conn:
        conn.execute("UPDATE users SET w_prime = ? WHERE name = ?", (float(w_prime), user_name))

def set_auto_thresholds(user_name, ftp=None, lthr=None):
    """Stores an estimate without turning the 'estimated' flag off."""
    with connect() as conn:
        if ftp is not None:
            conn.execute("UPDATE users SET ftp = ? WHERE name = ?", (int(round(ftp)), user_name))
        if lthr is not None:
            conn.execute("UPDATE users SET lthr = ? WHERE name = ?", (int(round(lthr)), user_name))

def update_user_ftp(user_name, ftp):
    """Sets the FTP only. Rides already saved keep the FTP they were scored with."""
    with connect() as conn:
        conn.execute("UPDATE users SET ftp = ?, ftp_auto = 0 WHERE name = ?", (int(round(ftp)), user_name))

def update_user_physics(user_name, cp, w_prime, update_ftp=False):
    """
    Updates the user's physiological metrics.
    Optionally updates FTP to match CP.
    """
    with connect() as conn:
        c = conn.cursor()
    
        if update_ftp:
            c.execute('''
                UPDATE users 
                SET cp = ?, w_prime = ?, ftp = ?, ftp_auto = 0 
                WHERE name = ?
            ''', (cp, w_prime, cp, user_name))
        else:
            c.execute('''
                UPDATE users 
                SET cp = ?, w_prime = ? 
                WHERE name = ?
            ''', (cp, w_prime, user_name))

def get_all_users():
    with connect() as conn:
        c = conn.cursor()
        c.execute("SELECT name FROM users")
        users = [row[0] for row in c.fetchall()]
    return users

def get_user_data(name):
    with connect() as conn:
        conn.row_factory = Row
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE name = ?", (name,))
        row = c.fetchone()
    if row:
        data = dict(row)
        data['has_password'] = bool(data.pop('password_hash', None))       # the hash itself never leaves accounts.py
        data.pop('email_verified_at', None)
        return data
    return None

def delete_user(name):
    """Deletes the rider and, by cascade, everything of theirs. A backup is taken first: this cannot be undone."""
    if get_user_data(name):
        backup_db("before-delete-user")
    with connect() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM users WHERE name = ?", (name,))

def update_user_crank(user_name, crank_mm):
    with connect() as conn:
        conn.execute("UPDATE users SET crank_mm = ? WHERE name = ?", (float(crank_mm), user_name))
