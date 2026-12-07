
import os
import sys
import psycopg2

from dotenv import load_dotenv
from openai import OpenAI

# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()

BUCKET = os.getenv(
    "S3_BUCKET",
    "satish-postgres-knowledge-base-2026"
)

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

TENANT_ID = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "tenant_001"
)

QUERY = (
    " ".join(sys.argv[2:])
    if len(sys.argv) > 2
    else "Explain PostgreSQL indexing"
)

# ==================================================
# OPENAI CLIENT
# ==================================================

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# ==================================================
# POSTGRESQL CONNECTION
# ==================================================

conn = psycopg2.connect(
    host=os.getenv("PGHOST"),
    port=os.getenv("PGPORT"),
    dbname=os.getenv("PGDATABASE"),
    user=os.getenv("PGUSER"),
    password=os.getenv("PGPASSWORD")
)

cur = conn.cursor()

try:

    # ----------------------------------------------
    # Set tenant context for PostgreSQL RLS
    # ----------------------------------------------

    cur.execute(
        "SELECT set_config('app.tenant_id', %s, true)",
        (TENANT_ID,)
    )

    # ----------------------------------------------
    # Generate query embedding
    # ----------------------------------------------

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=QUERY
    )

    query_embedding = response.data[0].embedding

    # ----------------------------------------------
    # Tenant-isolated semantic search
    # ----------------------------------------------

    cur.execute("""
        SELECT
            d.document_name,
            d.s3_bucket,
            d.s3_key,
            dc.chunk_number,
            dc.chunk_text,
            dc.embedding <=> %s::vector AS distance

        FROM document_chunks dc

        JOIN documents d
            ON d.document_id = dc.document_id

        WHERE d.status = 'COMPLETED'
          AND d.s3_bucket = %s

        ORDER BY dc.embedding <=> %s::vector

        LIMIT 5

    """, (
        str(query_embedding),
        BUCKET,
        str(query_embedding)
    ))

    results = cur.fetchall()

    # ----------------------------------------------
    # Display results
    # ----------------------------------------------

    print("\nTenant:", TENANT_ID)
    print("Database user:", os.getenv("PGUSER"))
    print("Search query:", QUERY)

    print("\nSearch results:", len(results))

    for row in results:

        print("\nDocument:", row[0])
        print("S3 bucket:", row[1])
        print("S3 key:", row[2])
        print("Chunk number:", row[3])
        print("Content:", row[4])
        print("Cosine distance:", round(row[5], 4))

    conn.commit()

except Exception:

    conn.rollback()
    raise

finally:

    cur.close()
    conn.close()

