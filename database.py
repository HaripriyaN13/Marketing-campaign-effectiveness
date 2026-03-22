import sqlite3

def create_database():
    conn = sqlite3.connect("campaign_data.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS campaign_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT,
            offer_type TEXT,
            original_price REAL,
            selling_price REAL,
            discount REAL,
            rating REAL,
            predicted_response INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

def insert_result(category, offer, orig_price, sell_price, discount, rating, prediction):
    conn = sqlite3.connect("campaign_data.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO campaign_results 
        (category, offer_type, original_price, selling_price, discount, rating, predicted_response)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (category, offer, orig_price, sell_price, discount, rating, prediction))

    conn.commit()
    conn.close()

def get_all_results():
    conn = sqlite3.connect("campaign_data.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM campaign_results ORDER BY id DESC")
    data = cursor.fetchall()

    conn.close()
    return data