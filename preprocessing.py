"""원본 경기 기록을 점검하고 분석용 자료를 만든다."""

import numpy as np
import pandas as pd

COLUMNS = """game_id date season away home stadium crowd start end minutes innings
             pitches batters bb_hbp so runs hits outs_ip""".split()
NUMERIC = "season crowd minutes innings pitches batters bb_hbp so runs hits outs_ip".split()
FEATURES = ["hits", "runs", "bb_hbp", "so"]
VARIABLES = ["minutes", "pitches", *FEATURES, "batters", "innings"]


def save_table(frame, path, index=False):
    """Windows Excel에서도 한글이 표시되는 CSV를 저장한다."""
    frame.to_csv(path, encoding="utf-8-sig", index=index)


def preprocess(path, tables):
    """원본을 읽고 결측, 중복, 형식 및 경기 수를 점검한다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            raw = pd.read_csv(path, encoding=encoding, dtype={"game_id": "string"})
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV 인코딩을 확인해 주세요. UTF-8 및 CP949를 지원합니다.")

    print(f"원본 {raw.shape[0]:,}행 × {raw.shape[1]}열, 인코딩 {encoding}")
    print("컬럼:", ", ".join(raw.columns))
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"필수 컬럼 누락: {', '.join(missing)}")

    games = raw.copy()
    games["date"] = pd.to_datetime(games["date"], format="%Y-%m-%d", errors="coerce")
    games[NUMERIC] = games[NUMERIC].apply(pd.to_numeric, errors="coerce")
    games[NUMERIC] = games[NUMERIC].replace([np.inf, -np.inf], np.nan)
    audit = pd.DataFrame({
        "raw_dtype": raw.dtypes.astype(str), "converted_dtype": games.dtypes.astype(str),
        "raw_missing": raw.isna().sum(), "converted_missing": games.isna().sum(),
    })
    save_table(audit.rename_axis("column"), tables / "data_audit.csv", index=True)
    print(audit.to_string())

    # 결과 및 설명 변수에 필요한 값만 필수로 두고 선택 정보의 결측은 보존한다.
    required = ["game_id", "date", "season", *VARIABLES]
    incomplete = games[required].isna().any(axis=1)
    positive = ["minutes", "pitches", "innings", "batters", "season"]
    invalid = games[positive].le(0).any(axis=1) | games[FEATURES].lt(0).any(axis=1)
    duplicate = games["game_id"].notna() & games["game_id"].duplicated(keep=False)
    eligible = ~(incomplete | invalid)
    conflicting = games.loc[eligible & duplicate].drop_duplicates()["game_id"].duplicated()
    if conflicting.any():
        raise ValueError("내용이 서로 다른 중복 game_id가 있습니다. 원본을 확인해 주세요.")

    save_table(games.loc[duplicate | incomplete | invalid].assign(
        duplicate_id=duplicate, incomplete=incomplete, invalid_value=invalid
    ), tables / "data_issues.csv")
    games = games.loc[eligible].drop_duplicates("game_id").reset_index(drop=True)
    games["game_type"] = np.select(
        [games["innings"].eq(9), games["innings"].gt(9)], ["9이닝", "연장"], default="조기 종료"
    )
    counts = games.groupby(["season", "game_type"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    save_table(counts, tables / "season_counts.csv", index=True)
    print(f"중복 ID 관련 행 {duplicate.sum()}, 필수값 결측 {incomplete.sum()}, 범위 오류 {invalid.sum()}")
    print(f"전처리 전 {len(raw):,}경기 → 전처리 후 {len(games):,}경기")
    print(counts.to_string())
    save_table(games, tables.parent / "games_cleaned.csv")
    return games
