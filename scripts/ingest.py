from rag_app.config import settings
from rag_app.ingest import ingest_directory


if __name__ == "__main__":
    result = ingest_directory(settings.data_raw_dir)
    print(result)
