"""
Data Cleaning and Normalization Pipeline
Processes raw text data for Amharic-Tigrigna LLM training
"""

import json
import os
import re
import unicodedata
from pathlib import Path
from collections import defaultdict

os.makedirs("data/cleaned", exist_ok=True)
os.makedirs("data/structured", exist_ok=True)

# ============================================================
# NORMALIZATION FUNCTIONS
# ============================================================

def normalize_ethiopic(text):
    """Normalize Ethiopic script text"""
    if not text:
        return ""
    
    # Unicode normalization
    text = unicodedata.normalize('NFC', text)
    
    # Remove invisible/control characters
    invisible_chars = ['\u200b','\u200c','\u200d','\u200e','\u200f','\ufeff','\u00ad','\u2060']
    for c in invisible_chars:
        text = text.replace(c, '')
    
    # Standardize Ethiopic punctuation
    text = re.sub(r'፡+', '፡', text)  # Space
    text = re.sub(r'።+', '።', text)  # Period
    text = re.sub(r'፠+', '፠', text)  # Section mark
    text = re.sub(r'⁂+', '⁂', text)  # Paragraph break
    
    # Fix common OCR artifacts
    text = re.sub(r'([ሀ-ፚ])\1{3,}', r'\1\1', text)  # Repeated characters
    
    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()
    
    return text

def detect_language(text):
    """Detect if text is primarily Amharic or Tigrigna"""
    if not text:
        return 'unknown'
    
    # Language markers
    tigrigna_markers = {
        'እዩ': 1, 'ኣሎ': 1, 'ኣላ': 1, 'ከኣ': 1, 'ድማ': 1, 'ኢዩ': 1,
        'ንሕና': 1, 'ኣብ': 0.5, 'ናብ': 0.5, 'ካብ': 0.5
    }
    
    amharic_markers = {
        'ነው': 1, 'ናት': 1, 'ነበር': 1, 'ስለ': 1, 'እንደ': 1,
        'የ': 0.5, 'ከ': 0.5, 'ለ': 0.5, 'በ': 0.5, 'ወደ': 0.5
    }
    
    tig_score = sum(text.count(marker) * weight 
                    for marker, weight in tigrigna_markers.items())
    amh_score = sum(text.count(marker) * weight 
                    for marker, weight in amharic_markers.items())
    
    if tig_score > amh_score * 1.3:
        return 'tigrigna'
    elif amh_score > tig_score * 1.3:
        return 'amharic'
    return 'unknown'

def is_quality_text(text, min_len=50):
    """Check if text is of sufficient quality for training"""
    if len(text) < min_len:
        return False
    
    # Check proportion of Ethiopic characters
    total_chars = len(text.replace(' ', '').replace('\n', ''))
    if total_chars == 0:
        return False
    
    ethiopic_chars = sum(1 for c in text if '\u1200' <= c <= '\u137F')
    ethiopic_ratio = ethiopic_chars / total_chars
    
    # Should be at least 40% Ethiopic script
    return ethiopic_ratio > 0.4

# ============================================================
# DATA LOADING AND CLEANING
# ============================================================

print("🧹 Data Cleaning Pipeline")
print("=" * 60)

# Statistics
stats = {
    'amharic': {'total': 0, 'kept': 0, 'skipped': 0},
    'tigrigna': {'total': 0, 'kept': 0, 'skipped': 0},
    'unknown': {'total': 0, 'kept': 0, 'skipped': 0}
}

# 1. Process Tigrinya SQuAD
print("\n📖 Processing Tigrinya-SQuAD...")
qa_examples = []

try:
    with open('data/raw/huggingface/tigrinya_squad.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                
                # Extract question and answer
                question = item.get('question', '').strip()
                context = item.get('context', '').strip()
                answers = item.get('answers', {})
                
                if isinstance(answers, dict):
                    answer_text = answers.get('text', [''])[0] if isinstance(answers.get('text'), list) else answers.get('text', '')
                else:
                    answer_text = answers[0].get('text', '') if answers else ''
                
                answer_text = answer_text.strip() if answer_text else ''
                
                if not (question and answer_text):
                    stats['tigrigna']['skipped'] += 1
                    continue
                
                # Normalize
                question = normalize_ethiopic(question)
                answer_text = normalize_ethiopic(answer_text)
                context = normalize_ethiopic(context)
                
                if not is_quality_text(question + answer_text):
                    stats['tigrigna']['skipped'] += 1
                    continue
                
                # Create ChatML format
                example = {
                    "messages": [
                        {"role": "system", "content": "<lang:tigrigna>\nYou are a helpful assistant. Respond in Tigrigna."},
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer_text}
                    ]
                }
                
                qa_examples.append(example)
                stats['tigrigna']['total'] += 1
                stats['tigrigna']['kept'] += 1
                
            except Exception as e:
                stats['tigrigna']['skipped'] += 1
                continue
    
    print(f"✓ Processed {stats['tigrigna']['kept']} Tigrigna QA examples")
except FileNotFoundError:
    print("✗ Tigrigna SQuAD file not found")

# 2. Process Amharic Corpus
print("\n📖 Processing Amharic Corpus...")
amharic_texts = []

try:
    with open('data/raw/huggingface/amharic_corpus.jsonl', 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 50000:  # Limit to first 50k for processing
                break
            try:
                item = json.loads(line)
                text = item.get('text', '').strip() if isinstance(item, dict) else str(item).strip()
                
                if not text:
                    stats['amharic']['skipped'] += 1
                    continue
                
                text = normalize_ethiopic(text)
                
                if not is_quality_text(text):
                    stats['amharic']['skipped'] += 1
                    continue
                
                amharic_texts.append(text)
                stats['amharic']['total'] += 1
                stats['amharic']['kept'] += 1
                
            except Exception as e:
                stats['amharic']['skipped'] += 1
                continue
    
    print(f"✓ Processed {stats['amharic']['kept']} Amharic corpus examples")
except FileNotFoundError:
    print("✗ Amharic corpus file not found")

# ============================================================
# CONVERT TO TRAINING FORMAT
# ============================================================

print("\n" + "=" * 60)
print("📝 Converting to ChatML Training Format")
print("=" * 60)

# Convert Amharic texts to conversations
amharic_conversations = []
for text in amharic_texts:
    # Split into sentences
    sentences = re.split(r'[።፡]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) >= 2:
        # Create Q&A pairs from adjacent sentences
        for i in range(len(sentences) - 1):
            example = {
                "messages": [
                    {"role": "system", "content": "<lang:amharic>\nYou are a helpful assistant. Respond in Amharic."},
                    {"role": "user", "content": sentences[i]},
                    {"role": "assistant", "content": sentences[i+1]}
                ]
            }
            amharic_conversations.append(example)

print(f"✓ Created {len(amharic_conversations)} Amharic conversations")
print(f"✓ Have {len(qa_examples)} Tigrigna QA pairs")

# ============================================================
# SAVE CLEANED DATA
# ============================================================

print("\n" + "=" * 60)
print("💾 Saving Cleaned Data")
print("=" * 60)

# Save cleaned versions
with open('data/cleaned/tigrigna_qa_cleaned.jsonl', 'w', encoding='utf-8') as f:
    for item in qa_examples:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

with open('data/cleaned/amharic_conversations_cleaned.jsonl', 'w', encoding='utf-8') as f:
    for item in amharic_conversations:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"✓ Saved {len(qa_examples)} Tigrigna examples to data/cleaned/tigrigna_qa_cleaned.jsonl")
print(f"✓ Saved {len(amharic_conversations)} Amharic examples to data/cleaned/amharic_conversations_cleaned.jsonl")

# ============================================================
# STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("📊 Data Quality Statistics")
print("=" * 60)

total_examples = len(qa_examples) + len(amharic_conversations)
print(f"\n✓ Total training examples: {total_examples:,}")
print(f"  - Tigrigna QA pairs: {len(qa_examples):,}")
print(f"  - Amharic conversations: {len(amharic_conversations):,}")
print(f"\n✓ Tigrigna: {stats['tigrigna']['kept']:,} kept, {stats['tigrigna']['skipped']:,} skipped")
print(f"✓ Amharic: {stats['amharic']['kept']:,} kept, {stats['amharic']['skipped']:,} skipped")

print("\n" + "=" * 60)
print("✓ Data Cleaning Complete!")
print("=" * 60)
print("""
Next steps:
  1. Review cleaned data in data/cleaned/
  2. Run build_training_set.py to create train/val splits
  3. Prepare for fine-tuning with Unsloth
""")
