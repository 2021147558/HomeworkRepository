"""프로젝트 루트의 경기 CSV를 읽어 전체 분석을 실행한다."""

import sys
from pathlib import Path

import pandas as pd

from analysis import run_analysis
from preprocessing import preprocess
from visualization import make_figures


def main():
    """전처리, 통계 분석, 시각화 순서로 실행한다."""
    root = Path(__file__).resolve().parent
    source = root / "data" / "games.csv"
    figures, tables = (root / "results" / name for name in ("figures", "tables"))
    try:
        if not source.is_file():
            raise FileNotFoundError("프로젝트의 data/games.csv에 원본 경기 CSV를 추가해 주세요.")
        for folder in (figures, tables):
            folder.mkdir(parents=True, exist_ok=True)
        print("[1] 데이터 전처리")
        games = preprocess(source, tables)
        if games["innings"].eq(9).sum() < 2 or games.loc[games["innings"].eq(9), "pitches"].nunique() < 2:
            raise ValueError("투구 수가 서로 다른 9이닝 경기가 2개 이상 필요합니다.")
        results = run_analysis(games, tables)
        print("\n[6] 그림 저장")
        make_figures(games, *results, figures)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"실행 오류: {error}", file=sys.stderr)
        return 1
    print("저장 완료: results/games_cleaned.csv, results/tables/, results/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
