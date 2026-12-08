import math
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


def read_non_negative_rate(prompt):
    while True:
        raw_value = input(prompt).strip()
        try:
            value = float(raw_value)
        except ValueError:
            print("0 이상의 숫자(퍼센트)로 입력해 주세요.")
            continue

        if not math.isfinite(value) or value < 0:
            print("0 이상의 유효한 숫자(퍼센트)를 입력해 주세요.")
            continue
        return value


def read_video_inputs(categories):
    likes = read_non_negative_int("좋아요 수: ")
    dislikes = read_non_negative_int("싫어요 수: ")
    comment_count = read_non_negative_int("댓글 수: ")
    category_id = read_non_negative_int("카테고리 ID: ", categories)
    features = pd.DataFrame(
        [[likes, dislikes, comment_count, category_id]],
        columns=FEATURES,
    )
    return features, likes, comment_count


def predict_views(model, features):
    return model.predict(features)[0]


def run_prediction(model, categories):
    print("유튜브 예상 조회수를 입력해 주세요.")
    features, _, _ = read_video_inputs(categories)
    predicted_views = predict_views(model, features)
    print(f"예상 조회수: {predicted_views:,.0f}회")


def run_performance_analysis(model, categories):
    print("영상 성과 분석을 위해 영상 정보를 입력해 주세요.")
    features, likes, comment_count = read_video_inputs(categories)
    actual_views = read_non_negative_int("실제 조회수: ")
    predicted_views = predict_views(model, features)
    view_difference = actual_views - predicted_views

    print(f"예상 조회수: {predicted_views:,.0f}회")
    print(f"실제 조회수: {actual_views:,}회")
    print(f"조회수 차이 (실제 - 예상): {view_difference:+,.0f}회")

    if predicted_views == 0:
        print("예상 조회수 달성률: 계산 불가 (예상 조회수가 0입니다.)")
    else:
        attainment_rate = actual_views / predicted_views * 100
        print(f"예상 조회수 달성률: {attainment_rate:.1f}%")

    if actual_views == 0:
        print("좋아요 비율: 계산 불가 (실제 조회수가 0입니다.)")
        print("댓글 참여율: 계산 불가 (실제 조회수가 0입니다.)")
    else:
        print(f"좋아요 비율: {likes / actual_views * 100:.2f}%")
        print(f"댓글 참여율: {comment_count / actual_views * 100:.2f}%")

    if actual_views > predicted_views:
        print("성과 평가: 예상 조회수를 넘어선 좋은 성과입니다.")
    elif actual_views < predicted_views:
        print("성과 평가: 예상 조회수에 미치지 못했습니다.")
    else:
        print("성과 평가: 예상 조회수를 달성했습니다.")


def run_optimization_simulation(model, categories):
    print("영상 최적화 시뮬레이션을 위해 영상 정보를 입력해 주세요.")
    features, likes, comment_count = read_video_inputs(categories)
    likes_increase = read_non_negative_rate("좋아요 증가율 (%): ")
    comments_increase = read_non_negative_rate("댓글 증가율 (%): ")

    original_views = predict_views(model, features)
    changed_features = features.copy()
    changed_features["likes"] = round(likes * (1 + likes_increase / 100))
    changed_features["comment_count"] = round(
        comment_count * (1 + comments_increase / 100)
    )
    changed_views = predict_views(model, changed_features)
    view_change = changed_views - original_views

    print(f"기존 예상 조회수: {original_views:,.0f}회")
    print(f"변경 후 예상 조회수: {changed_views:,.0f}회")
    print(f"조회수 변화량: {view_change:+,.0f}회")
    if original_views == 0:
        print("조회수 변화율: 계산 불가 (기존 예상 조회수가 0입니다.)")
    else:
        view_change_rate = view_change / original_views * 100
        print(f"조회수 변화율: {view_change_rate:+.2f}%")
    print("안내: 시뮬레이션 결과는 모델의 추정치이며 실제 인과관계를 보장하지 않습니다.")


def main():
    payload = joblib.load(ROOT / "model.joblib")
    model = payload["model"]
    categories = set(payload["categories"])

    while True:
        print("\n기능을 선택하세요.")
        print("1. 조회수 예측")
        print("2. 영상 성과 분석")
        print("3. 영상 최적화 시뮬레이션")
        print("0. 종료")
        try:
            choice = input("선택: ").strip()
            if choice == "0":
                print("프로그램을 종료합니다.")
                return
            if choice not in {"1", "2", "3"}:
                print("1, 2, 3, 0 중에서 선택해 주세요.")
                continue

            if choice == "1":
                run_prediction(model, categories)
            elif choice == "2":
                run_performance_analysis(model, categories)
            else:
                run_optimization_simulation(model, categories)
        except (EOFError, KeyboardInterrupt):
            print("\n입력이 취소되었습니다.")
            return


if __name__ == "__main__":
    main()