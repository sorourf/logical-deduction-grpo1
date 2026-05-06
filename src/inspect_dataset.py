"""
 Load and inspect tasksource/bigbench logical_deduction.

"""

from datasets import load_dataset
from rich import print


def main():
    ds = load_dataset("tasksource/bigbench", "logical_deduction")

    for split in ds.keys():
        print(f"Split: {split}")
        print(f"Column names: {ds[split].column_names}")

    example = ds["train"][0]
    print(example)

    for i in range(1, 4):
        print(ds["train"][i]["targets"])


if __name__ == "__main__":
    main()
