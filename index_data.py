"""Script to load and index the Natural Questions dataset."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset_loader import DatasetLoader
from src.data.preprocessor import TextPreprocessor, PreprocessingConfig
from src.data.chunker import TextChunker, ChunkerConfig, ChunkingStrategy
from src.embeddings.embedder import MultilingualEmbedder
from src.vectorstore.faiss_store import FAISSVectorStore
from src.config import get_settings


def main():
    settings = get_settings()

    print("=" * 50)
    print("Multilingual RAG - Data Indexing")
    print("=" * 50)

    # Step 1: Load datasets (both Filtered and Base-Cleaned)
    print("\n[1/5] Loading datasets...")
    loader = DatasetLoader()
    all_documents = []

    # Load Filtered dataset
    try:
        docs_filtered = loader.load_csv("Natural-Questions-Filtered.csv")
        print(f"   Loaded {len(docs_filtered)} documents from Natural-Questions-Filtered.csv")
        all_documents.extend(docs_filtered)
    except FileNotFoundError:
        print("   Natural-Questions-Filtered.csv not found (skipping)")

    # Load Base-Cleaned dataset
    try:
        docs_base = loader.load_csv("Natural-Questions-Base-Cleaned.csv")
        print(f"   Loaded {len(docs_base)} documents from Natural-Questions-Base-Cleaned.csv")
        # Update IDs to avoid conflicts with filtered dataset
        for i, doc in enumerate(docs_base):
            doc.id = f"base_{doc.id}"
        all_documents.extend(docs_base)
    except FileNotFoundError:
        print("   Natural-Questions-Base-Cleaned.csv not found (skipping)")
        # Try original Base as fallback
        try:
            docs_base = loader.load_csv("Natural-Questions-Base.csv")
            print(f"   Loaded {len(docs_base)} documents from Natural-Questions-Base.csv")
            for i, doc in enumerate(docs_base):
                doc.id = f"base_{doc.id}"
            all_documents.extend(docs_base)
        except FileNotFoundError:
            print("   Natural-Questions-Base.csv not found (skipping)")

    if not all_documents:
        print("ERROR: No dataset found in data/raw/")
        print("Please place CSV files in data/raw/")
        return

    documents = all_documents
    print(f"   Total: {len(documents)} documents")

    # Show sample
    if documents:
        print(f"   Sample question: {documents[0].question[:80]}...")

    # Step 2: Preprocess
    print("\n[2/5] Preprocessing documents...")
    preprocessor = TextPreprocessor(PreprocessingConfig(
        remove_html=True,
        normalize_whitespace=True,
        detect_language=False,  # Faster without language detection
    ))
    processed_docs = preprocessor.preprocess_documents(documents)
    print(f"   Processed {len(processed_docs)} documents")

    # Step 3: Chunk documents
    print("\n[3/5] Chunking documents...")
    chunker = TextChunker(ChunkerConfig(
        strategy=ChunkingStrategy.FIXED_SIZE,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        include_question_in_chunk=True,
    ))
    chunks = chunker.chunk_documents(processed_docs)
    print(f"   Created {len(chunks)} chunks")

    # Step 4: Generate embeddings
    print("\n[4/5] Generating embeddings (this may take a while)...")
    embedder = MultilingualEmbedder()
    print(f"   Model: {embedder.model_name}")
    print(f"   Embedding dimension: {embedder.embedding_dimension}")

    chunk_texts = [chunk.content for chunk in chunks]
    embeddings = embedder.embed_documents(chunk_texts, batch_size=32, show_progress=True)
    print(f"   Generated {len(embeddings)} embeddings")

    # Step 5: Create and save index
    print("\n[5/5] Creating FAISS index...")
    vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dimension)
    vector_store.add_chunks(chunks, embeddings)

    # Save index
    index_path = settings.index_dir
    vector_store.save(index_path)
    print(f"   Saved index to {index_path}")

    # Summary
    print("\n" + "=" * 50)
    print("Indexing Complete!")
    print("=" * 50)
    print(f"   Total documents: {len(documents)}")
    print(f"   Total chunks: {len(chunks)}")
    print(f"   Index location: {index_path}")
    print("\nYou can now run the API: python -m src.api.main")


if __name__ == "__main__":
    main()
