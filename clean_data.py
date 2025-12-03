"""Script to clean Natural-Questions-Base.csv and make it ready for indexing."""

import pandas as pd
import re
from pathlib import Path


def clean_text(text):
    """Clean text by removing HTML tags and fixing spacing.

    Args:
        text: Input text to clean.

    Returns:
        Cleaned text.
    """
    if pd.isna(text):
        return text

    text = str(text)

    # Remove HTML tags like <P>, </P>, <Ul>, </Ul>, etc.
    text = re.sub(r'<[^>]+>', '', text)

    # Fix spaces before punctuation (e.g., "word ." -> "word.")
    text = re.sub(r'\s+([.,!?;:\'"])', r'\1', text)

    # Fix spaces after opening quotes/brackets
    text = re.sub(r'(["\'\(])\s+', r'\1', text)

    # Fix multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Fix common patterns like "`` " -> '"'
    text = text.replace('`` ', '"').replace(" ''", '"')
    text = text.replace('``', '"').replace("''", '"')

    return text.strip()


def main():
    # Paths
    base_dir = Path(__file__).parent
    input_file = base_dir / "data" / "raw" / "Natural-Questions-Base.csv"
    output_file = base_dir / "data" / "raw" / "Natural-Questions-Base-Cleaned.csv"

    print("=" * 50)
    print("Natural Questions Data Cleaner")
    print("=" * 50)

    # Check if input file exists
    if not input_file.exists():
        print(f"ERROR: Input file not found: {input_file}")
        return

    # Load CSV
    print(f"\n[1/3] Loading {input_file.name}...")
    df = pd.read_csv(input_file)
    print(f"      Loaded {len(df)} rows")

    # Show sample before cleaning
    print("\n[Sample BEFORE cleaning]")
    if len(df) > 0:
        sample = df.iloc[0]
        print(f"   Question: {sample['question'][:80]}...")
        if pd.notna(sample.get('long_answers')):
            print(f"   Long Answer: {str(sample['long_answers'])[:100]}...")

    # Clean data
    print("\n[2/3] Cleaning data...")
    df['long_answers'] = df['long_answers'].apply(clean_text)
    df['short_answers'] = df['short_answers'].apply(clean_text)
    df['question'] = df['question'].apply(clean_text)

    # Show sample after cleaning
    print("\n[Sample AFTER cleaning]")
    if len(df) > 0:
        sample = df.iloc[0]
        print(f"   Question: {sample['question'][:80]}...")
        if pd.notna(sample.get('long_answers')):
            print(f"   Long Answer: {str(sample['long_answers'])[:100]}...")

    # Save cleaned file
    print(f"\n[3/3] Saving to {output_file.name}...")
    df.to_csv(output_file, index=False)

    # Summary
    print("\n" + "=" * 50)
    print("Cleaning Complete!")
    print("=" * 50)
    print(f"   Input:  {input_file.name}")
    print(f"   Output: {output_file.name}")
    print(f"   Rows:   {len(df)}")
    print(f"\nYou can now update index_data.py to use '{output_file.name}'")


if __name__ == "__main__":
    main()
