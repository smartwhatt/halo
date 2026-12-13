"""Loading and joining the frozen real-image dataset."""

from datasets import Image, load_dataset

REPO = "SmartWhatt/thai-spatial-real-frozen"


def load_tables() -> tuple:
    images = load_dataset(REPO, "images", split="train")
    qa = load_dataset(REPO, "qa", split="train")
    audit = load_dataset(REPO, "audit", split="train")
    if not isinstance(images.features["image"], Image):
        images = images.cast_column("image", Image())
    return images, qa, audit


def main() -> None:
    images, qa, audit = load_tables()
    by_id = {row["image_id"]: row for row in images}
    print({"images": len(images), "qa": len(qa), "audit": len(audit)})
    for row in qa.select(range(3)):
        image = by_id[row["image_id"]]["image"]
        print(row["qa_id"], row["question_th"], row["answer_th"], image.size)


if __name__ == "__main__":
    main()
