import os

DATA_DIR = "/Users/chenguangxi/耕地检测VLM/竹镇切片线索判读真伪2026年6月6日201348训练样本"

# Read labels
labels = {}
with open(os.path.join(DATA_DIR, 'labels.txt')) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            labels[parts[0]] = int(parts[1])

# Get A and B files
a_files = set(f for f in os.listdir(os.path.join(DATA_DIR, 'A')) if f.endswith('.jpg'))
b_files = set(f for f in os.listdir(os.path.join(DATA_DIR, 'B')) if f.endswith('.jpg'))
label_files = set(labels.keys())

print(f"Labels: {len(labels)} entries")
print(f"A dir: {len(a_files)} jpg files")
print(f"B dir: {len(b_files)} jpg files")
print()

# Check coverage
in_a = label_files & a_files
in_b = label_files & b_files
in_both = in_a & in_b
only_a = in_a - b_files
only_b = in_b - a_files
missing_a = label_files - a_files
missing_b = label_files - b_files
extra_a = a_files - label_files
extra_b = b_files - label_files

print(f"Labels present in A: {len(in_a)}")
print(f"Labels present in B: {len(in_b)}")
print(f"Labels present in both A&B: {len(in_both)}")
print(f"Labels missing from A: {len(missing_a)}")
print(f"Labels missing from B: {len(missing_b)}")
print(f"Extra files in A (not in labels): {len(extra_a)}")
print(f"Extra files in B (not in labels): {len(extra_b)}")

if missing_a:
    print(f"\nMissing from A: {list(missing_a)[:5]}")
if missing_b:
    print(f"Missing from B: {list(missing_b)[:5]}")
if extra_a:
    print(f"Extra in A: {list(extra_a)[:5]}")
if extra_b:
    print(f"Extra in B: {list(extra_b)[:5]}")

print("\n--- Label distribution ---")
print(f"Label 0 count: {sum(1 for v in labels.values() if v == 0)}")
print(f"Label 1 count: {sum(1 for v in labels.values() if v == 1)}")

# Check if files unique to A or B have specific labels
only_a_labels = [labels[f] for f in only_a if f in labels]
only_b_labels = [labels[f] for f in only_b if f in labels]
print(f"\nFiles in A but not B: {len(only_a)}, labels distribution: {sum(only_a_labels)} positive out of {len(only_a_labels)}" if only_a_labels else "No files only in A")
print(f"Files in B but not A: {len(only_b)}, labels distribution: {sum(only_b_labels)} positive out of {len(only_b_labels)}" if only_b_labels else "No files only in B")

# Count labels among files present in both
both_label0 = sum(1 for f in in_both if labels[f] == 0)
both_label1 = sum(1 for f in in_both if labels[f] == 1)
print(f"\nAmong {len(in_both)} files in BOTH A&B:")
print(f"  Label 0: {both_label0}")
print(f"  Label 1: {both_label1}")
