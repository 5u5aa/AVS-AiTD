import lzma
import sqlite3
import tempfile
import os

source = (
    "/Users/khukha/AVS-AiTD/public_datasets/"
    "WAMM/WAMM-Dataset-Repository-main/DS_Augmented_v2.db.xz"
)

print("Checking compressed database...")

with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as temp:
    temp_path = temp.name

try:
    total_bytes = 0

    # Decompress to a temporary file in small chunks.
    with lzma.open(source, "rb") as compressed:
        with open(temp_path, "wb") as output:
            while True:
                chunk = compressed.read(1024 * 1024)
                if not chunk:
                    break

                output.write(chunk)
                total_bytes += len(chunk)

                if total_bytes % (50 * 1024 * 1024) < len(chunk):
                    print(f"Decompressed: {total_bytes / (1024 * 1024):.1f} MB")

    print(f"\nDecompressed database size: {total_bytes / (1024 * 1024):.2f} MB")

    connection = sqlite3.connect(f"file:{temp_path}?mode=ro", uri=True)

    tables = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
    """).fetchall()

    print("\nTables:")
    for (table_name,) in tables:
        print(f"\nTable: {table_name}")

        schema = connection.execute(
            f'PRAGMA table_info("{table_name}")'
        ).fetchall()

        print("Columns:")
        for column in schema:
            print(f"  {column[1]} ({column[2]})")

        count = connection.execute(
            f'SELECT COUNT(*) FROM "{table_name}"'
        ).fetchone()[0]

        print(f"Rows: {count}")

        sample = connection.execute(
            f'SELECT * FROM "{table_name}" LIMIT 3'
        ).fetchall()

        print("First 3 rows:")
        for row in sample:
            print(" ", repr(row)[:700])

    connection.close()

finally:
    if os.path.exists(temp_path):
        os.remove(temp_path)
        print("\nTemporary database removed.")

print("\nInspection complete. Original dataset was not modified.")
