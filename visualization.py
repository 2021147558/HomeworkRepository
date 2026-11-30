"""발표 및 보고서에 사용할 300 DPI 그림을 저장한다."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

from preprocessing import FEATURES

LABELS = {"minutes": "경기시간(분)", "pitches": "투구 수(개)", "hits": "안타(개)",
          "runs": "득점(점)", "bb_hbp": "볼넷·사구(개)", "so": "삼진(개)",
          "batters": "상대 타자(명)", "innings": "이닝 수"}


def configure_font():
    """사용 가능한 한글 폰트를 선택한다. 없으면 영문 그림을 사용할 수 있다."""
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"):
        if name in fonts:
            plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})
            return True
    return False


def make_figures(games, nine, correlation, season, scores, coefficients, cases, directory):
    """9이닝을 중심으로 회귀, 분포, 모델 비교 및 경기 사례를 그린다."""
    sns.set_theme(style="whitegrid")
    korean = configure_font()
    if not korean:
        print("한글 글꼴을 찾지 못해 그림 제목과 축을 영어로 표시합니다.")

    def phrase(ko, en):
        return ko if korean else en

    labels = LABELS if korean else dict(zip(
        LABELS, ["Duration (min)", "Pitches (count)", "Hits (count)", "Runs (count)",
                 "BB + HBP (count)", "Strikeouts (count)", "Batters (count)", "Innings"]))
    residual = phrase("잔차(분)", "Residual (min)")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    for ax, data, title in zip(axes, (games, nine),
                               (phrase("전체 경기", "All games"), phrase("9이닝", "Nine innings"))):
        sns.regplot(data=data, x="pitches", y="minutes", ax=ax, ci=None,
                    scatter_kws={"s": 10, "alpha": .25}, line_kws={"color": "#bf543d"})
        ax.set(title=title, xlabel=labels["pitches"], ylabel=labels["minutes"])
    fig.suptitle(phrase("투구 수와 경기시간의 단순회귀", "Simple regression of duration on pitches"))
    save(fig, "01_pitch_regression")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, column in zip(axes, ["minutes", "pitches"]):
        sns.histplot(nine[column], bins=35, ax=ax)
        ax.set(xlabel=labels[column], ylabel=phrase("경기 수(건)", "Games (count)"))
    fig.suptitle(phrase("9이닝 경기시간과 투구 수 분포", "Nine-inning duration and pitch distributions"))
    save(fig, "02_distributions")

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation.drop(index="innings", columns="innings").rename(index=labels, columns=labels),
                vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", ax=ax,
                cbar_kws={"label": "Pearson r"})
    ax.tick_params(axis="x", rotation=35)
    ax.set_title(phrase("9이닝 주요 변수의 피어슨 상관계수", "Nine-inning Pearson correlations"))
    save(fig, "03_correlations")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(nine["residual"], bins=40, ax=ax)
    ax.axvline(0, color="#bf543d")
    ax.set(title=phrase("9이닝 단순회귀 잔차 분포", "Nine-inning simple regression residual distribution"),
           xlabel=residual, ylabel=phrase("경기 수(건)", "Games (count)"))
    save(fig, "04_residual_distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=nine, x="pitches", y="residual", hue="outlier_candidate",
                    s=12, alpha=.45, ax=ax, legend=False)
    ax.axhline(0, color="gray", linestyle="--")
    ax.set(title=phrase("9이닝 투구 수와 단순회귀 잔차", "Nine-inning pitches and residuals"),
           xlabel=labels["pitches"], ylabel=residual)
    save(fig, "05_pitch_residuals")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    for feature, ax in zip(FEATURES, axes.flat):
        sns.regplot(data=nine, x=feature, y="residual", ax=ax, ci=None,
                    scatter_kws={"s": 8, "alpha": .2}, line_kws={"color": "#bf543d"})
        ax.set(xlabel=labels[feature], ylabel=residual)
    fig.suptitle(phrase("9이닝 경기 요소와 단순회귀 잔차", "Nine-inning game statistics and residuals"))
    save(fig, "06_residual_relationships")

    fig, ax = plt.subplots(figsize=(9, 6))
    terms = coefficients.loc[coefficients["term"].isin(["pitches", *FEATURES, "batters"])].copy()
    terms["term"] = terms["term"].map(labels)
    sns.barplot(data=terms, x="standardized", y="term", hue="model", errorbar=None, ax=ax)
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(title=phrase("9이닝 모델별 표준화 회귀계수", "Standardized coefficients for nine-inning models"),
           xlabel=phrase("표준화 회귀계수(무단위)", "Standardized coefficient (unitless)"),
           ylabel=phrase("경기 요소", "Game statistic"))
    save(fig, "07_standardized_coefficients")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for metric, unit, ax in zip(["test_r2", "test_mae", "test_rmse"],
                                ["R²", phrase("MAE(분)", "MAE (min)"),
                                 phrase("RMSE(분)", "RMSE (min)")], axes):
        sns.barplot(data=scores, x="model", y=metric, errorbar=None, ax=ax, color="#46828c")
        ax.set(xlabel=phrase("모델", "Model"), ylabel=unit)
    fig.suptitle(phrase("9이닝 평가 표본의 모델 성능", "Nine-inning holdout performance"))
    save(fig, "08_model_performance")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for column, source, ax in zip(["mean_minutes", "mean_pitches"], ["minutes", "pitches"], axes):
        ax.bar(season.index.astype(str), season[column], color="#46828c")
        ax.set(xlabel=phrase("시즌(연도)", "Season (year)"), ylabel=labels[source])
    fig.suptitle(phrase("9이닝 시즌별 평균 경기시간과 투구 수", "Nine-inning season means"))
    save(fig, "09_season_changes")

    if not cases.empty:
        examples = cases.groupby("category", sort=False).head(1)
        fig, axes = plt.subplots(1, len(examples), figsize=(6 * len(examples), 4.5), squeeze=False)
        for row, ax in zip(examples.itertuples(index=False), axes.flat):
            names = [f"{row.game_id_a}\n{row.pitches_a} {phrase('구', 'pitches')}",
                     f"{row.game_id_b}\n{row.pitches_b} {phrase('구', 'pitches')}"]
            bars = ax.bar(names, [row.minutes_a, row.minutes_b], color=["#46828c", "#bf543d"])
            ax.bar_label(bars, padding=3)
            ax.set_ylim(0, max(row.minutes_a, row.minutes_b) * 1.15)
            ax.set(title=f"{phrase('투구 수 차이', 'Pitch difference')} {row.pitches_gap}",
                   xlabel=phrase("경기 ID 및 투구 수", "Game ID and pitch count"),
                   ylabel=labels["minutes"])
        fig.suptitle(phrase("투구 수가 비슷한 9이닝 경기 사례", "Nine-inning games with similar pitch counts"))
        save(fig, "10_similar_games")
