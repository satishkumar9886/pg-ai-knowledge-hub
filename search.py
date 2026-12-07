
import os
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Natural-language search query
query = "Tell me about relational databases"

# Generate query embedding
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query
)

query_embedding = response.data[0].embedding

# Connect to PostgreSQL
conn = psycopg2.connect(
    host=os.getenv("PGHOST"),
    port=os.getenv("PGPORT"),
    dbname=os.getenv("PGDATABASE"),
    user=os.getenv("PGUSER"),
    password=os.getenv("PGPASSWORD")
)

cur = conn.cursor()

cur.execute("""
    SELECT
        d.document_name,
        dc.chunk_text,
        dc.embedding <=> %s::vector AS distance
    FROM document_chunks dc
    JOIN documents d
        ON d.document_id = dc.document_id
    WHERE dc.tenant_id = %s
    ORDER BY dc.embedding <=> %s::vector
    LIMIT 5
""", (
    str(query_embedding),
    "tenant_001",
    str(query_embedding)
))

results = cur.fetchall()

for row in results:
    print("\nDocument:", row[0])
    print("Content:", row[1])
    print("Distance:", row[2])

cur.close()
conn.close()

