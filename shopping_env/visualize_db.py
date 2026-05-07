import sqlite3
import os
import sys

def visualize_db(db_path):
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}")
        return

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
    except Exception as e:
        print(f"Failed to connect to {db_path}: {e}")
        return

    print(f"=== Visualizing Database: {os.path.basename(db_path)} ===")
    
    # Get all tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    if not tables:
        print("Database has no tables.")
        conn.close()
        return

    table_names = [t[0] for t in tables]
    print(f"Found {len(tables)} tables: {', '.join(table_names)}\n")
    print("="*60 + "\n")

    for table_name in table_names:
        print(f"--- Table: {table_name} ---")
        
        # Get schema
        cursor.execute(f"PRAGMA table_info({table_name})")
        columnsInfo = cursor.fetchall()
        column_names = [col[1] for col in columnsInfo]
        schema_str = ", ".join([f"{col[1]} ({col[2]})" for col in columnsInfo])
        print(f"Schema: \n  {schema_str}")
        
        # Get data
        cursor.execute(f"SELECT * FROM {table_name}")
        rows = cursor.fetchall()
        
        print(f"\nTotal Rows: {len(rows)}")
        
        if len(rows) > 0:
            print("Data preview (up to 10 rows):")
            sample_rows = rows[:10]
            
            # Print table with simple formatting
            try:
                # determine max width for each column
                col_widths = [len(str(name)) for name in column_names]
                for row in sample_rows:
                    for idx, val in enumerate(row):
                        col_widths[idx] = max(col_widths[idx], len(str(val)))
                
                # print rows
                header_str = " | ".join([f"{str(name):<{col_widths[idx][:30] if isinstance(col_widths[idx], str) else min(col_widths[idx], 30)}}" for idx, name in enumerate(column_names)])
                separator = "-" * len(header_str)
                
                print(header_str)
                print(separator)
                
                for row in sample_rows:
                    row_str = " | ".join([f"{str(val)[:30]+'...' if len(str(val))>30 else str(val):<{min(col_widths[idx], 30)}}" for idx, val in enumerate(row)])
                    print(row_str)
            except Exception as e:
                # fallback simply printing everything
                print(column_names)
                for row in sample_rows:
                    print(row)
        else:
            print("No data in table.")
            
        print("\n" + "="*60 + "\n")

    conn.close()

if __name__ == "__main__":
    db_path = "shopping.db"
    
    # check default or use path of file
    if not os.path.exists(db_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        db_path = os.path.join(script_dir, "shopping.db")
        
    if len(sys.argv) > 1:
        db_path = sys.argv[1]

    visualize_db(db_path)
