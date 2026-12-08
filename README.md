# 유튜브 조회수 추정 및 영상 성과 분석 서비스
데이터: Kaggle Trending YouTube Video Statistics (https://www.kaggle.com/datasets/datasnaek/youtube-new). KRvideos.csv를 같은 폴더에 배치한다.

## 실행 방법
1. VS Code에서 폴더를 연다.
2. `python -m pip install -r requirements.txt`
3. `python train.py` (모델 학습, 평가, model.joblib 저장)
4. `python app.py` (메뉴에서 기능 선택)

- 기능 1: 좋아요 수, 싫어요 수, 댓글 수, 카테고리 ID로 조회수를 추정한다.
- 기능 2: 같은 입력과 실제 조회수를 받아 예상·실제 조회수 차이, 예상 조회수 달성률, 좋아요 비율, 댓글 참여율을 분석한다. 달성률은 실제 조회수 / 예상 조회수, 좋아요 비율과 댓글 참여율은 각각 좋아요 수와 댓글 수 / 실제 조회수로 계산한다. 분모가 0이면 해당 비율은 계산 불가로 표시한다.

두 기능은 게시 이후 반응을 이용한 조회수 추정·분석이며 미래 조회수 예측이나 인과 추론은 아니다. 모델 재학습 없이 app.py 실행이 가능하다.

## GitHub 제출
GitHub Education Copilot을 이용해 각 기능을 검토하고 직접 실행·수정한다. 기능 1, 2, 3을 각각 독립적으로 개발하고 commit & push한다. 공개 저장소 주소를 보고서에 기입한다. 실제 수행하지 않은 작업은 보고서에 기재하지 않는다.
