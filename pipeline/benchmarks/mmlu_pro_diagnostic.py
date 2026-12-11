"""
Diagnostic: Discover MMLU-Pro's Real Structure
=====================================================================
Run this FIRST, before any translation work begins. This project has
consistently found that assuming a dataset's structure without direct
verification leads to wasted effort (see PROJECT_LOG_AND_THESIS_NOTES.md,
Part II Section 2.1 -- the Walia dataset's structure differed
substantially from what its name/documentation implied).

This script loads TIGER-Lab/MMLU-Pro and reports:
  - Every available split (test/validation/train, or whatever the
    real structure turns out to be)
  - Row counts per split
  - The actual column names and a sample row's structure
  - How many distinct 'category' (subject) values exist

Nothing is translated here -- this is purely informational, to let us
make a properly-grounded decision about the train/eval split boundary
before building the full verified translation pipeline.

Usage:
    python scripts/mmlu_pro_diagnostic.py
"""

from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names


def main():
    print("Checking available configs for TIGER-Lab/MMLU-Pro...")
    try:
        configs = get_dataset_config_names("TIGER-Lab/MMLU-Pro")
        print(f"  Configs found: {configs}")
    except Exception as e:
        print(f"  [WARN] Could not list configs: {e}")
        configs = ["default"]

    for config in configs:
        print(f"\n{'='*60}")
        print(f"  Config: {config}")
        print(f"{'='*60}")
        try:
            splits = get_dataset_split_names("TIGER-Lab/MMLU-Pro", config)
            print(f"  Available splits: {splits}")
        except Exception as e:
            print(f"  [WARN] Could not list splits: {e}")
            continue

        for split in splits:
            try:
                ds = load_dataset("TIGER-Lab/MMLU-Pro", config, split=split)
                print(f"\n  --- Split: {split} ---")
                print(f"  Row count: {len(ds)}")
                print(f"  Columns: {ds.column_names}")

                if len(ds) > 0:
                    sample = ds[0]
                    print(f"  Sample row keys and types:")
                    for key, value in sample.items():
                        value_preview = str(value)[:80]
                        print(f"    {key}: ({type(value).__name__}) {value_preview}")

                if "category" in ds.column_names:
                    categories = set(ds["category"])
                    print(f"  Distinct categories/subjects: {len(categories)}")
                    print(f"  Sample categories: {sorted(categories)[:10]}")

            except Exception as e:
                print(f"  [WARN] Could not load split '{split}': {e}")

    print(f"\n{'='*60}")
    print("Done. Review the output above before deciding the train/eval split.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
