import json
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "aquasentinel.db"


def get_connection(db_path=None):
    """Open a SQLite connection to the local AquaSentinel database."""
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=None):
    """Initialize the inspections table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_code TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                structure_name TEXT NOT NULL,
                surface_region TEXT NOT NULL,
                scale_note TEXT DEFAULT '',
                lighting_condition TEXT DEFAULT '',
                enhancement_mode TEXT NOT NULL,
                source_filename TEXT DEFAULT '',
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                original_image_path TEXT NOT NULL,
                enhanced_image_path TEXT NOT NULL,
                pred_mask_path TEXT NOT NULL,
                overlay_image_path TEXT NOT NULL,
                original_blur_score REAL,
                original_contrast_score REAL,
                enhanced_blur_score REAL,
                enhanced_contrast_score REAL,
                quality_warnings_json TEXT NOT NULL,
                detected_classes_json TEXT NOT NULL,
                corrosion_pixels INTEGER NOT NULL,
                corrosion_pct REAL NOT NULL,
                crack_pixels INTEGER NOT NULL,
                crack_pct REAL NOT NULL,
                coating_damage_pixels INTEGER NOT NULL,
                coating_damage_pct REAL NOT NULL,
                total_defect_pixels INTEGER NOT NULL,
                total_defect_pct REAL NOT NULL,
                overall_confidence_pct REAL,
                defect_confidence_pct REAL,
                model_checkpoint TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            )
            """
        )
        conn.commit()


def _row_to_dict(row):
    """Convert a sqlite3.Row into a plain dict with parsed JSON fields."""
    if row is None:
        return None
    record = dict(row)
    record["quality_warnings"] = json.loads(record.get("quality_warnings_json") or "[]")
    record["detected_classes"] = json.loads(record.get("detected_classes_json") or "[]")
    return record


def insert_inspection(record, db_path=None):
    """Insert a new inspection record and return its database row ID."""
    init_db(db_path)
    columns = [
        "inspection_code",
        "created_at",
        "structure_name",
        "surface_region",
        "scale_note",
        "lighting_condition",
        "enhancement_mode",
        "source_filename",
        "image_width",
        "image_height",
        "original_image_path",
        "enhanced_image_path",
        "pred_mask_path",
        "overlay_image_path",
        "original_blur_score",
        "original_contrast_score",
        "enhanced_blur_score",
        "enhanced_contrast_score",
        "quality_warnings_json",
        "detected_classes_json",
        "corrosion_pixels",
        "corrosion_pct",
        "crack_pixels",
        "crack_pct",
        "coating_damage_pixels",
        "coating_damage_pct",
        "total_defect_pixels",
        "total_defect_pct",
        "overall_confidence_pct",
        "defect_confidence_pct",
        "model_checkpoint",
        "notes",
    ]
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO inspections ({', '.join(columns)}) VALUES ({placeholders})"

    values = [record[col] for col in columns]
    with get_connection(db_path) as conn:
        cursor = conn.execute(sql, values)
        conn.commit()
        return cursor.lastrowid


def list_inspections(structure_name=None, surface_region=None, order_asc=False, db_path=None):
    """Fetch stored inspection records, optionally filtered by structure or region."""
    init_db(db_path)
    query = "SELECT * FROM inspections WHERE 1=1"
    params = []

    if structure_name:
        query += " AND LOWER(structure_name) = LOWER(?)"
        params.append(structure_name.strip())
    if surface_region:
        query += " AND LOWER(surface_region) = LOWER(?)"
        params.append(surface_region.strip())

    direction = "ASC" if order_asc else "DESC"
    query += f" ORDER BY created_at {direction}, id {direction}"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_inspection_by_code(inspection_code, db_path=None):
    """Retrieve a single inspection record by its unique inspection code."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE inspection_code = ?",
            (inspection_code,),
        ).fetchone()
    return _row_to_dict(row)


def delete_inspection(inspection_code, db_path=None):
    """Delete an inspection record by inspection code (used in cleanup/testing)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM inspections WHERE inspection_code = ?",
            (inspection_code,),
        )
        conn.commit()
        return cursor.rowcount
