"""Sanitize exported submission TSV files so empty match/candidate cells use blank strings."""
import argparse
import os


def sanitize_tsv(path: str) -> int:
    """Replace literal '\"\"' second-column strings with empty strings in-place.

    Returns the number of sanitized rows.
    """
    tmp = path + ".tmp"
    sanitized = 0
    with open(path, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) == 2 and parts[1].strip() == '""':
                fout.write(parts[0] + "\t\n")
                sanitized += 1
            else:
                fout.write(line.rstrip("\r\n") + "\n")
    os.replace(tmp, path)
    return sanitized


def main():
    parser = argparse.ArgumentParser(description="Sanitize submission TSV empty fields.")
    parser.add_argument(
        "paths",
        nargs="*",
        default=["output/matching_results.tsv", "output/candidate_pairs.tsv"],
        help="TSV file paths to sanitize in-place.",
    )
    args = parser.parse_args()
    for path in args.paths:
        if os.path.isfile(path):
            count = sanitize_tsv(path)
            print(f"Sanitized {path} ({count:,} empty rows normalized).")
        else:
            print(f"Skipping missing file: {path}")


if __name__ == "__main__":
    main()
