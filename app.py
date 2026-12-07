
import os
import streamlit as st
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

BUCKET = os.getenv("S3_BUCKET")

EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small"
)

CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "gpt-4o-mini"
)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

st.set_page_config(
    page_title="Company Knowledge Base",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection(tenant_id):

    conn = psycopg2.connect(
        host=os.getenv("PGHOST"),
        port=os.getenv("PGPORT"),
        dbname=os.getenv("PGDATABASE"),
        user=os.getenv("PGUSER"),
        password=os.getenv("PGPASSWORD")
    )

    cur = conn.cursor()

    # Set tenant context for PostgreSQL RLS
    cur.execute(
        "SELECT set_config('app.tenant_id', %s, true)",
        (tenant_id,)
    )

    cur.close()

    return conn


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🧠 Company Knowledge Base")

TENANTS = {
    "Technical": "tenant_001",
    "HR": "tenant_002",
    "IT": "tenant_003"
}

selected_tenant = st.sidebar.selectbox(
    "Select Department",
    list(TENANTS.keys())
)

tenant_id = TENANTS[selected_tenant]

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Ask Knowledge Base",
        "Documents"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    f"Active Tenant: {tenant_id}"
)

st.title("Company Knowledge Base")

st.caption(
    "AI-powered multi-tenant document search"
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Dashboard")

    conn = None

    try:

        conn = get_connection(tenant_id)
        cur = conn.cursor()

        cur.execute(
            "SELECT COUNT(*) FROM documents"
        )

        document_count = cur.fetchone()[0]

        cur.execute(
            "SELECT COUNT(*) FROM document_chunks"
        )

        chunk_count = cur.fetchone()[0]

        cur.close()

        conn.commit()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Documents",
            document_count
        )

        col2.metric(
            "Document Chunks",
            chunk_count
        )

        col3.metric(
            "Active Tenant",
            tenant_id
        )

        st.success(
            "PostgreSQL connection successful"
        )

    except Exception as e:

        if conn:
            conn.rollback()

        st.error(
            f"Database error: {e}"
        )

    finally:

        if conn:
            conn.close()


# --------------------------------------------------
# RAG - ASK KNOWLEDGE BASE
# --------------------------------------------------

elif page == "Ask Knowledge Base":

    st.subheader("Ask your Knowledge Base")

    st.write(
        "Ask questions about your uploaded company documents."
    )

    question = st.text_area(
        "Enter your question",
        placeholder="Example: What is the employee leave policy?",
        height=100
    )

    if st.button(
        "🔍 Ask AI",
        type="primary"
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            conn = None

            try:

                # ----------------------------------
                # STEP 1: GENERATE EMBEDDING
                # ----------------------------------

                with st.spinner(
                    "Generating question embedding..."
                ):

                    response = client.embeddings.create(
                        model=EMBEDDING_MODEL,
                        input=question
                    )

                    query_embedding = (
                        response.data[0].embedding
                    )

                # ----------------------------------
                # STEP 2: RETRIEVE DOCUMENT CHUNKS
                # ----------------------------------

                with st.spinner(
                    "Searching PostgreSQL knowledge base..."
                ):

                    conn = get_connection(tenant_id)

                    cur = conn.cursor()

                    cur.execute("""
                        SELECT
                            d.document_name,
                            d.s3_key,
                            dc.chunk_number,
                            dc.chunk_text,
                            dc.embedding <=> %s::vector AS distance

                        FROM document_chunks dc

                        JOIN documents d
                            ON d.document_id = dc.document_id

                        WHERE d.status = 'COMPLETED'
                          AND d.s3_bucket = %s

                        ORDER BY
                            dc.embedding <=> %s::vector

                        LIMIT 5

                    """, (
                        str(query_embedding),
                        BUCKET,
                        str(query_embedding)
                    ))

                    results = cur.fetchall()

                    cur.close()

                    conn.commit()

                    conn.close()
                    conn = None

                if not results:

                    st.warning(
                        "No relevant documents found for this tenant."
                    )

                    st.stop()

                # ----------------------------------
                # STEP 3: BUILD RETRIEVED CONTEXT
                # ----------------------------------

                context_parts = []

                for i, row in enumerate(results, 1):

                    document_name = row[0]
                    chunk_number = row[2]
                    chunk_text = row[3]

                    context_parts.append(
                        f"""
SOURCE [{i}]
Document: {document_name}
Chunk Number: {chunk_number}
Content:
{chunk_text}
"""
                    )

                context = "\n".join(context_parts)

                # ----------------------------------
                # STEP 4: GENERATE AI ANSWER
                # ----------------------------------

                with st.spinner(
                    "AI is generating your answer..."
                ):

                    ai_response = client.chat.completions.create(

                        model=CHAT_MODEL,

                        messages=[

                            {
                                "role": "system",

                                "content": """
You are an AI assistant for a company knowledge base.

Answer questions using only the supplied document context.

Rules:

1. Do not invent facts or company policies.
2. Do not use external knowledge as company policy.
3. If the answer is not available in the
   supplied context, clearly say so.
4. Give clear and simple answers.
5. Cite supporting documents using [1], [2], etc.
6. Do not claim that a document says something
   unless the supplied context supports it.
"""
                            },

                            {
                                "role": "user",

                                "content": f"""
Question:

{question}

Tenant:

{tenant_id}

Retrieved document context:

{context}

Provide a clear answer with source references.
"""
                            }

                        ],

                        temperature=0.2,

                        max_tokens=800

                    )

                answer = (
                    ai_response.choices[0].message.content
                )

                # ----------------------------------
                # STEP 5: DISPLAY ANSWER
                # ----------------------------------

                st.success(
                    f"Answer generated for {tenant_id}"
                )

                st.subheader(
                    "🤖 AI Generated Answer"
                )

                st.markdown(answer)

                # ----------------------------------
                # STEP 6: DISPLAY SOURCES
                # ----------------------------------

                st.subheader(
                    "📚 Source Documents"
                )

                for i, row in enumerate(results, 1):

                    with st.expander(
                        f"[{i}] {row[0]} - Chunk {row[2]}"
                    ):

                        st.write(row[3])

                        st.caption(
                            f"S3 Key: {row[1]}"
                        )

                        st.caption(
                            f"Vector Distance: {row[4]:.4f}"
                        )

                st.caption(
                    f"Model: {CHAT_MODEL} | "
                    f"Embedding: {EMBEDDING_MODEL}"
                )

            except Exception as e:

                if conn:
                    conn.rollback()

                st.error(
                    f"RAG processing failed: {e}"
                )

            finally:

                if conn:
                    conn.close()


# --------------------------------------------------
# DOCUMENT LISTING
# --------------------------------------------------

elif page == "Documents":

    st.subheader("Documents")

    conn = None

    try:

        conn = get_connection(tenant_id)

        cur = conn.cursor()

        cur.execute("""
            SELECT
                document_name,
                file_type,
                file_size,
                status,
                uploaded_at

            FROM documents

            WHERE s3_bucket = %s

            ORDER BY uploaded_at DESC

        """, (BUCKET,))

        documents = cur.fetchall()

        cur.close()

        conn.commit()

        if documents:

            for doc in documents:

                st.write(
                    f"**{doc[0]}**"
                )

                st.caption(
                    f"Type: {doc[1]} | "
                    f"Size: {doc[2]} bytes | "
                    f"Status: {doc[3]} | "
                    f"Uploaded: {doc[4]}"
                )

                st.divider()

        else:

            st.info(
                "No documents found for this tenant."
            )

    except Exception as e:

        if conn:
            conn.rollback()

        st.error(
            f"Database error: {e}"
        )

    finally:

        if conn:
            conn.close()

