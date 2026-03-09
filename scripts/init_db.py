from rag_app.db import PgVectorStore


if __name__ == "__main__":
    store = PgVectorStore()
    store.init_schema()
    print("Schema initialized")
