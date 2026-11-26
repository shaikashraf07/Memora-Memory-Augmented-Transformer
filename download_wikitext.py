
from pathlib import Path
from datasets import load_dataset

def main():
    output_dir = Path("data/wikitext2")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading WikiText-2...")

    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1"
    )

    split_names = {
        "train": "wiki.train.tokens",
        "validation": "wiki.valid.tokens",
        "test": "wiki.test.tokens"
    }

    for split, filename in split_names.items():
        texts = dataset[split]["text"]
        path = output_dir / filename

        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(texts))

        print(f"{split}: {len(texts)} rows saved to {path}")

    print("Download completed successfully!")


if __name__ == "__main__":
    main()
