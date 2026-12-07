
import os
import io
import boto3
import psycopg2

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from docx import Document as WordDocument

# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()

BUCKET = os.getenv(
    "S3_BUCKET",
    "satish-postgres-knowledge-base-2026"
)

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

CHUNK_SIZE = 3500
CHUNK_OVERLAP = 300
EMBEDDING_BATCH_SIZE = 64

# ==================================================
# CLIENTS
# ==================================================

s3 = boto3.client("s3", region_name=AWS_REGION)

openai_client = OpenAI(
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


# ==================================================
# TEXT EXTRACTION
# ==================================================

def extract_text(file_bytes, extension):

    if extension == ".txt":

        return file_bytes.decode(
            "utf-8-sig",
            errors="replace"
        )

    elif extension == ".pdf":

        reader = PdfReader(io.BytesIO(file_bytes))

        return "\n\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":

        document = WordDocument(
            io.BytesIO(file_bytes)
        )

        paragraphs = [
            p.text
            for p in document.paragraphs
            if p.text.strip()
        ]

        for table in document.tables:

            for row in table.rows:

                paragraphs.append(
                    " | ".join(
                        cell.text for cell in row.cells
                    )
                )

        return "\n\n".join(paragraphs)

    raise ValueError(
        f"Unsupported file format: {extension}"
    )


# ==================================================
# TEXT CHUNKING
# ==================================================

def split_chunks(text):

    text = text.replace("\r\n", "\n").strip()

    chunks = []
    start = 0

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text)
        )

        if end < len(text):

            candidates = [
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind(" ", start, end)
            ]

            boundary = max(candidates)

            if boundary > start + int(CHUNK_SIZE * 0.6):
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1
        )

    return chunks


# ==================================================
# EMBEDDING GENERATION
# ==================================================

def generate_embeddings(chunks):

    embeddings = []

    for i in range(
        0,
        len(chunks),
        EMBEDDING_BATCH_SIZE
    ):

        batch = chunks[
            i:i + EMBEDDING_BATCH_SIZE
        ]

        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        batch_embeddings = sorted(
            response.data,
            key=lambda item: item.index
        )

        embeddings.extend(
            item.embedding
            for item in batch_embeddings
        )

    return embeddings


# ==================================================
# S3 DOCUMENT DISCOVERY
# ==================================================

def discover_documents():

    paginator = s3.get_paginator(
        "list_objects_v2"
    )

    for page in paginator.paginate(
        Bucket=BUCKET
    ):

        for obj in page.get("Contents", []):

            key = obj["Key"]
            parts = key.split("/")

            # Expected structure:
            # tenant_ID/documents/filename

            if len(parts) != 3:
                continue

            tenant_id = parts[0]

            if not tenant_id.startswith("tenant_"):
                continue

            if parts[1] != "documents":
                continue

            extension = os.path.splitext(
                key
            )[1].lower()

            if extension not in SUPPORTED_EXTENSIONS:
                continue

            yield {
                "tenant_id": tenant_id,
                "key": key,
                "name": os.path.basename(key),
                "extension": extension,
                "size": obj["Size"],
                "etag": obj.get(
                    "ETag", ""
                ).strip('"'),
                "last_modified": obj["LastModified"]
            }


# ==================================================
# PROCESS ONE DOCUMENT
# ==================================================

def process_document(obj):

    tenant_id = obj["tenant_id"]
    key = obj["key"]

    print("\n" + "=" * 60)
    print("Processing:", key)
    print("Tenant:", tenant_id)
    print("Format:", obj["extension"])

    # Set tenant context for PostgreSQL RLS.
    # Transaction-local setting.

    cur.execute(
        "SELECT set_config('app.tenant_id', %s, true)",
        (tenant_id,)
    )

    # ----------------------------------------------
    # Check existing document
    # ----------------------------------------------

    cur.execute("""
        SELECT
            document_id,
            s3_etag,
            s3_last_modified,
            file_size,
            status
        FROM documents
        WHERE tenant_id = %s
          AND s3_bucket = %s
          AND s3_key = %s
    """, (
        tenant_id,
        BUCKET,
        key
    ))

    existing = cur.fetchone()

    # ----------------------------------------------
    # Skip unchanged document
    # ----------------------------------------------

    if existing:

        (
            document_id,
            old_etag,
            old_modified,
            old_size,
            status
        ) = existing

        if (
            old_etag == obj["etag"]
            and old_modified == obj["last_modified"]
            and old_size == obj["size"]
            and status == "COMPLETED"
        ):

            print(
                "Document unchanged. Skipping ingestion."
            )

            conn.commit()

            return "SKIPPED"

    # ----------------------------------------------
    # Download document from S3
    # ----------------------------------------------

    response = s3.get_object(
        Bucket=BUCKET,
        Key=key
    )

    file_bytes = response["Body"].read()

    print("S3 download successful")

    # ----------------------------------------------
    # Extract text
    # ----------------------------------------------

    text = extract_text(
        file_bytes,
        obj["extension"]
    )

    if not text.strip():

        raise ValueError(
            "No extractable text found in document"
        )

    # ----------------------------------------------
    # Create chunks
    # ----------------------------------------------

    chunks = split_chunks(text)

    if not chunks:

        raise ValueError(
            "No chunks generated"
        )

    print("Chunks created:", len(chunks))

    # ----------------------------------------------
    # Generate embeddings
    # ----------------------------------------------

    embeddings = generate_embeddings(chunks)

    # ----------------------------------------------
    # Insert or update document metadata
    # ----------------------------------------------

    if existing:

        cur.execute("""
            UPDATE documents
            SET
                document_name = %s,
                file_type = %s,
                file_size = %s,
                s3_etag = %s,
                s3_last_modified = %s,
                status = 'PROCESSING'
            WHERE document_id = %s
        """, (
            obj["name"],
            obj["extension"].lstrip("."),
            obj["size"],
            obj["etag"],
            obj["last_modified"],
            document_id
        ))

        # Remove previous chunks

        cur.execute("""
            DELETE FROM document_chunks
            WHERE document_id = %s
        """, (document_id,))

    else:

        cur.execute("""
            INSERT INTO documents
            (
                tenant_id,
                document_name,
                s3_bucket,
                s3_key,
                file_type,
                file_size,
                s3_etag,
                s3_last_modified,
                status
            )
            VALUES
            (
                %s, %s, %s, %s, %s,
                %s, %s, %s, 'PROCESSING'
            )
            RETURNING document_id
        """, (
            tenant_id,
            obj["name"],
            BUCKET,
            key,
            obj["extension"].lstrip("."),
            obj["size"],
            obj["etag"],
            obj["last_modified"]
        ))

        document_id = cur.fetchone()[0]

    # ----------------------------------------------
    # Insert new chunks
    # ----------------------------------------------

    values = [
        (
            document_id,
            tenant_id,
            number,
            chunk,
            str(embedding)
        )
        for number, (chunk, embedding)
        in enumerate(
            zip(chunks, embeddings),
            start=1
        )
    ]

    cur.executemany("""
        INSERT INTO document_chunks
        (
            document_id,
            tenant_id,
            chunk_number,
            chunk_text,
            embedding
        )
        VALUES
        (
            %s, %s, %s, %s, %s::vector
        )
    """, values)

    # ----------------------------------------------
    # Mark document completed
    # ----------------------------------------------

    cur.execute("""
        UPDATE documents
        SET status = 'COMPLETED'
        WHERE document_id = %s
    """, (document_id,))

    conn.commit()

    print("Document ID:", document_id)
    print("Chunks inserted:", len(chunks))
    print("Status: COMPLETED")

    return "SUCCESS"


# ==================================================
# MAIN EXECUTION
# ==================================================

success = 0
skipped = 0
failed = 0

try:

    print("Starting S3 document discovery")
    print("Bucket:", BUCKET)
    print("Database user:", os.getenv("PGUSER"))

    documents = list(
        discover_documents()
    )

    print(
        "Supported documents discovered:",
        len(documents)
    )

    for obj in documents:

        try:

            result = process_document(obj)

            if result == "SUCCESS":
                success += 1

            elif result == "SKIPPED":
                skipped += 1

        except Exception as error:

            conn.rollback()

            failed += 1

            print(
                "ERROR processing:",
                obj["key"]
            )

            print("Reason:", str(error))

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)

    print("Successful:", success)
    print("Skipped:", skipped)
    print("Failed:", failed)

except Exception:

    conn.rollback()
    raise

finally:

    cur.close()
    conn.close()

