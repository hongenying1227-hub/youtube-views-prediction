from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
FEATURES = ["likes", "dislikes", "comment_count", "category_id"]


def read_non_negative_int(prompt, allowed_values=None):
    while True:
        raw_value = input(prompt).strip()
        try:
            value = int(raw_value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue

        if value < 0:
            print("0 이상의 정수를 입력해 주세요.")
            continue
        if allowed_values is not None and value not in allowed_values:
            print(f"학습된 카테고리 ID 중에서 입력해 주세요: {', '.join(map(str, sorted(allowed_values)))}")
            continue
        return value


def main():
    payload = joblib.load(ROOT / "model.joblib")
    model = payload["model"]
    categories = set(payload["categories"])

    print("유튜브 예상 조회수를 입력해 주세요.")
    try:
        likes = read_non_negative_int("좋아요 수: ")
        dislikes = read_non_negative_int("싫어요 수: ")
        comment_count = read_non_negative_int("댓글 수: ")
        category_id = read_non_negative_int("카테고리 ID: ", categories)
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
        return

    features = pd.DataFrame(
        [[likes, dislikes, comment_count, category_id]],
        columns=FEATURES,
    )
    predicted_views = model.predict(features)[0]
    print(f"예상 조회수: {predicted_views:,.0f}회")


if __name__ == "__main__":
    main()