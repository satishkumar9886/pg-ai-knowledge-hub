# PG AI Knowledge Hub

A multi-tenant enterprise AI knowledge assistant built with PostgreSQL 17, pg_pinecone, OpenAI, Amazon S3, and Streamlit.

## Overview

PG AI Knowledge Hub allows users to ask questions in natural language and receive AI-generated answers based on enterprise documents.

Documents are stored in Amazon S3, processed using Python, converted into vector embeddings, and stored in PostgreSQL for semantic search and Retrieval-Augmented Generation (RAG).

## Features

- Document ingestion from Amazon S3
- Text extraction and chunking
- Vector embeddings using OpenAI
- Semantic similarity search using PostgreSQL and pg_pinecone
- RAG-based question answering
- Department-based data separation
- Source references in AI-generated answers

## Technology Stack

- PostgreSQL 17
- pg_pinecone
- OpenAI API
- Python
- Amazon S3
- Streamlit

## Project Structure

```text
pg-ai-knowledge-hub/
├── app.py
├── ingest_s3.py
├── search.py
├── search_s3.py
├── sample_docs/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md


