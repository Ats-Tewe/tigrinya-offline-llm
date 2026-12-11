"""
Build final training dataset with proper train/validation split
"""

import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

os.makedirs("data/final", exist_ok=True)

print("📊 Building Final Training Dataset")
print("=" * 60)

# Load cleaned data
print("\n📥 Loading cleaned examples...")

all_examples = []
amharic_count = 0
tigrigna_count = 0

# Load Tigrigna examples
try:
    with open('data/cleaned/tigrigna_qa_cleaned.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            example = json.loads(line)
            all_examples.append(example)
            tigrigna_count += 1
    print(f"✓ Loaded {tigrigna_count} Tigrigna examples")
except FileNotFoundError:
    print("✗ Tigrigna file not found")

# Load Amharic examples
try:
    with open('data/cleaned/amharic_conversations_cleaned.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            example = json.loads(line)
            all_examples.append(example)
            amharic_count += 1
    print(f"✓ Loaded {amharic_count} Amharic examples")
except FileNotFoundError:
    print("✗ Amharic file not found")

print(f"\n✓ Total examples: {len(all_examples):,}")

# ============================================================
# BALANCE LANGUAGES
# ============================================================

print("\n⚖️  Balancing languages...")

# We have ~80% Amharic, ~20% Tigrigna
# Target: 60% Amharic, 40% Tigrigna for better bilingual capability

# Separate by language
amharic_examples = all_examples[tigrigna_count:]
tigrigna_examples = all_examples[:tigrigna_count]

print(f"Before balancing:")
print(f"  Amharic: {len(amharic_examples)} ({len(amharic_examples)/len(all_examples)*100:.1f}%)")
print(f"  Tigrigna: {len(tigrigna_examples)} ({len(tigrigna_examples)/len(all_examples)*100:.1f}%)")

# Balance: keep all Tigrigna, sample from Amharic
target_ratio = 0.6  # 60% Amharic
target_amharic_count = int(len(tigrigna_examples) * target_ratio / (1 - target_ratio))
amharic_sampled = random.sample(amharic_examples, min(target_amharic_count, len(amharic_examples)))

balanced_examples = amharic_sampled + tigrigna_examples
random.shuffle(balanced_examples)

print(f"\nAfter balancing:")
print(f"  Amharic: {len(amharic_sampled)} ({len(amharic_sampled)/len(balanced_examples)*100:.1f}%)")
print(f"  Tigrigna: {len(tigrigna_examples)} ({len(tigrigna_examples)/len(balanced_examples)*100:.1f}%)")
print(f"  Total: {len(balanced_examples):,}")

# ============================================================
# CREATE TRAIN/VAL SPLIT
# ============================================================

print("\n✂️  Creating train/validation split...")

train_examples, val_examples = train_test_split(
    balanced_examples,
    test_size=0.1,  # 10% validation
    random_state=42
)

print(f"✓ Train: {len(train_examples):,} ({len(train_examples)/len(balanced_examples)*100:.1f}%)")
print(f"✓ Val: {len(val_examples):,} ({len(val_examples)/len(balanced_examples)*100:.1f}%)")

# ============================================================
# SAVE DATASETS
# ============================================================

print("\n💾 Saving final datasets...")

# Save training set
with open('data/final/train.jsonl', 'w', encoding='utf-8') as f:
    for example in train_examples:
        f.write(json.dumps(example, ensure_ascii=False) + '\n')

# Save validation set
with open('data/final/val.jsonl', 'w', encoding='utf-8') as f:
    for example in val_examples:
        f.write(json.dumps(example, ensure_ascii=False) + '\n')

print(f"✓ Saved data/final/train.jsonl")
print(f"✓ Saved data/final/val.jsonl")

# ============================================================
# VERIFY FORMAT
# ============================================================

print("\n✅ Verifying format...")

with open('data/final/train.jsonl', 'r', encoding='utf-8') as f:
    sample = json.loads(f.readline())
    print("\nSample training example:")
    print(json.dumps(sample, ensure_ascii=False, indent=2))

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("✓ Training Dataset Ready!")
print("=" * 60)
print(f"""
Dataset Summary:
  Train: {len(train_examples):,} examples (90%)
  Val: {len(val_examples):,} examples (10%)
  Total: {len(balanced_examples):,} examples

Language Balance:
  Amharic: {len(amharic_sampled):,} ({len(amharic_sampled)/len(balanced_examples)*100:.1f}%)
  Tigrigna: {len(tigrigna_examples):,} ({len(tigrigna_examples)/len(balanced_examples)*100:.1f}%)

Location:
  data/final/train.jsonl
  data/final/val.jsonl

Next: Fine-tune with Unsloth!
""")
