"""Script to load and index a SINGLE dataset (smaller index for limited RAM)."""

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
    print("Multilingual RAG - Small Data Indexing")
    print("(Uses only ONE dataset to reduce memory usage)")
    print("=" * 50)

    # Step 1: Load ONLY the Filtered dataset (smaller)
    print("\n[1/5] Loading dataset...")
    loader = DatasetLoader()
    documents = []

    # Try Filtered dataset first (smaller, ~86K documents)
    try:
        documents = loader.load_csv("Natural-Questions-Filtered.csv")
        print(f"   Loaded {len(documents)} documents from Natural-Questions-Filtered.csv")
    except FileNotFoundError:
        print("   Natural-Questions-Filtered.csv not found")
        # Fallback to Base-Cleaned
        try:
            documents = loader.load_csv("Natural-Questions-Base-Cleaned.csv")
            print(f"   Loaded {len(documents)} documents from Natural-Questions-Base-Cleaned.csv")
        except FileNotFoundError:
            print("   Natural-Questions-Base-Cleaned.csv not found")
            # Final fallback
            try:
                documents = loader.load_csv("Natural-Questions-Base.csv")
                print(f"   Loaded {len(documents)} documents from Natural-Questions-Base.csv")
            except FileNotFoundError:
                print("ERROR: No dataset found in data/raw/")
                print("Please place at least one CSV file in data/raw/")
                return

    if not documents:
        print("ERROR: No documents loaded")
        return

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

    # Step 5: Create and save index to SEPARATE folder
    print("\n[5/5] Creating FAISS index...")
    vector_store = FAISSVectorStore(embedding_dim=embedder.embedding_dimension)
    vector_store.add_chunks(chunks, embeddings)

    # Save to index_small folder (different from main index)
    index_path = settings.data_dir / "index_small"
    index_path.mkdir(parents=True, exist_ok=True)
    vector_store.save(index_path)
    print(f"   Saved index to {index_path}")

    # Summary
    print("\n" + "=" * 50)
    print("Indexing Complete!")
    print("=" * 50)
    print(f"   Total documents: {len(documents)}")
    print(f"   Total chunks: {len(chunks)}")
    print(f"   Index location: {index_path}")
    print("\n" + "=" * 50)
    print("IMPORTANT: To use this smaller index, you need to update")
    print("the INDEX_DIR environment variable in your .env file:")
    print("")
    print("   INDEX_DIR=data/index_small")
    print("")
    print("Or rename the folder:")
    print("   1. Rename 'data/index' to 'data/index_full' (backup)")
    print("   2. Rename 'data/index_small' to 'data/index'")
    print("")
    print("Then run: python -m src.api.main")
    print("=" * 50)


if __name__ == "__main__":
    main()
