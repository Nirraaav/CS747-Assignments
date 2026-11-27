import sys

def compare_files(file1, file2, tol=1e-6):
    with open(file1, 'r') as f1, open(file2, 'r') as f2:
        lines1 = f1.readlines()
        lines2 = f2.readlines()

    if len(lines1) != len(lines2):
        print(f"Files have different number of lines: {len(lines1)} vs {len(lines2)}")
        return

    differences = []
    for i, (l1, l2) in enumerate(zip(lines1, lines2), start=1):
        vals1 = l1.strip().split()
        vals2 = l2.strip().split()
        
        if len(vals1) != len(vals2):
            differences.append((i, "different number of columns", None, l1.strip(), l2.strip()))
            continue

        for j, (v1, v2) in enumerate(zip(vals1, vals2), start=1):
            try:
                n1, n2 = float(v1), float(v2)
                if abs(n1 - n2) > tol:
                    col_text = "value function" if j == 1 else "policy"
                    differences.append((i, f"Column {j} differs: {n1} != {n2}", col_text, l1.strip(), l2.strip()))
            except ValueError:
                if v1 != v2:
                    differences.append((i, f"Column {j} differs: {v1} != {v2}", None, l1.strip(), l2.strip()))

    if differences:
        print("Differences found at lines:")
        for line, detail, text, l1, l2 in differences:
            if text:
                print(f"Line {line}: {detail} ({text})")
            else:
                print(f"Line {line}: {detail}")
            print(f"  File1: {l1}")
            print(f"  File2: {l2}")
        print(f"\nTotal differences: {len(differences)}")
    else:
        print("Files match within tolerance.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compare.py file1.txt file2.txt")
    else:
        compare_files(sys.argv[1], sys.argv[2])
