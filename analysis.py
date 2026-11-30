"""탐색적 분석, 선형회귀, 잔차 및 가설 검증을 수행한다."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

from preprocessing import FEATURES, VARIABLES, save_table

MODELS = {
    "Model 1": ["pitches"],
    "Model 2": ["pitches", *FEATURES],
    "Model 3": ["pitches", *FEATURES, "batters"],
}


def exploratory(games, tables):
    """분포 요약, 피어슨 상관계수 및 시즌별 요약을 저장한다."""
    data = games[VARIABLES]
    correlation = data.corr()
    season = games.groupby("season").agg(
        games=("minutes", "size"), mean_minutes=("minutes", "mean"),
        sd_minutes=("minutes", "std"), mean_pitches=("pitches", "mean"),
        sd_pitches=("pitches", "std"),
    )
    for name, frame in (("descriptive", data.describe().T), ("correlation", correlation),
                        ("season_summary", season)):
        save_table(frame, tables / f"{name}.csv", index=True)
    return correlation, season


def fit_simple(games):
    """전체 표본에 적합한 단순회귀와 표본 내 적합도를 반환한다."""
    design = sm.add_constant(games[["pitches"]], has_constant="add")
    model = sm.OLS(games["minutes"], design).fit()
    summary = {
        "n": len(games), "intercept": model.params["const"], "slope": model.params["pitches"],
        "p_value": model.pvalues["pitches"], "r2": model.rsquared,
        "mae": mean_absolute_error(games["minutes"], model.fittedvalues),
        "rmse": root_mean_squared_error(games["minutes"], model.fittedvalues),
    }
    return model, summary


def residual_analysis(games, model, tables, prefix):
    """잔차를 계산하고 Tukey 1.5 IQR 바깥의 관측치를 후보로 기록한다."""
    residuals = games.assign(predicted_minutes=model.fittedvalues, residual=model.resid)
    q1, q3 = residuals["residual"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    residuals["outlier_candidate"] = ~residuals["residual"].between(lower, upper)
    save_table(residuals, tables / f"{prefix}_residuals.csv")
    save_table(residuals.loc[residuals["outlier_candidate"]], tables / f"{prefix}_outliers.csv")
    save_table(pd.DataFrame([{"lower": lower, "upper": upper,
                              "candidates": residuals["outlier_candidate"].sum()}]),
               tables / f"{prefix}_outlier_threshold.csv")
    save_table(residuals.nlargest(10, "residual"), tables / f"{prefix}_slowest.csv")
    save_table(residuals.nsmallest(10, "residual"), tables / f"{prefix}_fastest.csv")
    relationships = []
    for feature in FEATURES:
        result = stats.pearsonr(residuals[feature], residuals["residual"])
        relationships.append({"feature": feature, "pearson_r": result.statistic,
                              "p_value": result.pvalue})
    save_table(pd.DataFrame(relationships), tables / f"{prefix}_residual_relationships.csv")
    return residuals


def similar_games(games, tables):
    """투구 수 차이 5개 이하인 경기 중 시간 차이가 큰 쌍을 찾는다."""
    pairs = []
    columns = ["game_id", "date", "away", "home", "pitches", "minutes", *FEATURES, "residual"]
    ordered = games.sort_values(["pitches", "game_id"])
    # 투구 수 기준 근접 구간만 비교한다.
    for pitches, group in ordered.groupby("pitches", sort=True):
        neighbors = ordered[ordered["pitches"].between(pitches, pitches + 5)]
        candidates = list(neighbors[columns].itertuples(index=False))
        for index, first in enumerate(candidates[:len(group)]):
            for second in candidates[index + 1:]:
                pairs.append((abs(first.minutes - second.minutes),
                              second.pitches - first.pitches, first, second))
    ranked = sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2].game_id, pair[3].game_id))
    records = []
    for label, selected in (("동일", [pair for pair in ranked if pair[1] == 0]),
                            ("1~5개 차이", [pair for pair in ranked if pair[1] > 0])):
        for gap, pitch_gap, first, second in selected[:10]:
            row = {"category": label, "minutes_gap": gap, "pitches_gap": pitch_gap}
            for suffix, game in (("a", first), ("b", second)):
                row.update({f"{column}_{suffix}": getattr(game, column) for column in columns})
            records.append(row)
    cases = pd.DataFrame(records)
    save_table(cases, tables / "similar_games.csv")
    return cases


def compare_models(games, train_ids, test_ids, label, tables):
    """같은 학습·평가 행에서 OLS 모델의 설명력과 예측 성능을 계산한다."""
    train, test = games.loc[train_ids], games.loc[test_ids]
    y_train, y_test = train["minutes"], test["minutes"]
    levels = sorted(train["season"].unique())
    if not test["season"].isin(levels).all():
        raise ValueError("학습 표본에 없는 시즌이 평가 표본에 있습니다.")
    scores, coefficients, predictions = [], [], []

    for name, predictors in MODELS.items():
        design = games[predictors].astype(float)
        if name == "Model 3":
            seasons = pd.Series(pd.Categorical(games["season"], categories=levels), index=games.index)
            dummies = pd.get_dummies(seasons, prefix="season", drop_first=True, dtype=float)
            design = design.join(dummies)
        design = sm.add_constant(design, has_constant="add")
        x_train, x_test = design.loc[train_ids], design.loc[test_ids]
        model = sm.OLS(y_train, x_train).fit()
        predicted = model.predict(x_test)
        if name == "Model 3":
            # 상대 타자 수까지 통제한 뒤 시즌 항만 추가한 효과를 비교한다.
            without_season = sm.OLS(y_train, x_train[["const", *predictors]]).fit()
            f_stat, p_value, df_diff = model.compare_f_test(without_season)
            baseline_prediction = without_season.predict(x_test[["const", *predictors]])
            season_effect = pd.DataFrame([{
                "reference_season": levels[0], "f_stat": f_stat, "p_value": p_value,
                "df_diff": df_diff, "change_train_adjusted_r2": model.rsquared_adj - without_season.rsquared_adj,
                "change_test_mae": mean_absolute_error(y_test, predicted)
                - mean_absolute_error(y_test, baseline_prediction),
                "change_test_rmse": root_mean_squared_error(y_test, predicted)
                - root_mean_squared_error(y_test, baseline_prediction),
            }])
            save_table(season_effect, tables / f"{label}_season_effect.csv")
        scores.append({
            "sample": label, "model": name, "n_train": len(train), "n_test": len(test),
            "train_r2": model.rsquared, "train_adjusted_r2": model.rsquared_adj,
            "test_r2": r2_score(y_test, predicted), "test_mae": mean_absolute_error(y_test, predicted),
            "test_rmse": root_mean_squared_error(y_test, predicted),
        })
        intervals = model.conf_int()
        for position, term in enumerate(x_train.columns):
            coefficients.append({
                "sample": label, "model": name, "term": term, "coefficient": model.params[term],
                "standardized": (model.params[term] * x_train[term].std() / y_train.std()
                                 if term != "const" else np.nan),
                "p_value": model.pvalues[term], "ci_low": intervals.loc[term, 0],
                "ci_high": intervals.loc[term, 1],
                "vif": (variance_inflation_factor(x_train.to_numpy(), position)
                        if term != "const" else np.nan),
            })
        predictions.append(test[["game_id", "season", "minutes"]].assign(
            model=name, predicted_minutes=predicted, residual=y_test - predicted))

    evaluation = pd.concat(predictions, ignore_index=True)
    save_table(evaluation, tables / f"{label}_test_predictions.csv")
    by_season = []
    for (name, season), rows in evaluation.groupby(["model", "season"]):
        by_season.append({"model": name, "season": season, "n": len(rows),
                          "mae": rows["residual"].abs().mean(),
                          "rmse": np.sqrt(rows["residual"].pow(2).mean()),
                          "mean_residual": rows["residual"].mean()})
    save_table(pd.DataFrame(by_season), tables / f"{label}_test_by_season.csv")
    return pd.DataFrame(scores), pd.DataFrame(coefficients)


def sensitivity_split(games, train_ids, test_ids, label, tables):
    """학습 표본에서 산출한 잔차 기준으로 후보를 제외하고 재평가한다."""
    fit, _ = fit_simple(games.loc[train_ids])
    q1, q3 = fit.resid.quantile([0.25, 0.75])
    iqr = q3 - q1
    residual = games["minutes"] - (fit.params["const"] + fit.params["pitches"] * games["pitches"])
    retained = residual.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return compare_models(games, train_ids[retained.loc[train_ids]],
                          test_ids[retained.loc[test_ids]], label, tables)


def hypothesis_results(coefficients, scores, tables):
    """9이닝 주 분석에서 가설의 방향, 유의성 및 성능 근거를 기록한다."""
    coefficients = coefficients.set_index(["model", "term"])
    scores = scores.set_index("model").drop(columns="sample")
    rows = []
    for hypothesis, model, terms, direction in [
        ("H1", "Model 1", ["pitches"], 1), ("H2", "Model 2", ["runs", "bb_hbp"], 1),
        ("H3", "Model 2", ["so"], -1),
    ]:
        terms_table = coefficients.loc[[(model, term) for term in terms]]
        passes = (direction * terms_table["coefficient"] > 0) & (terms_table["p_value"] < .05)
        verdict = "지지" if passes.all() else ("부분 지지" if passes.any() else "미지지")
        evidence = []
        for (_, term), row in terms_table.iterrows():
            unit = "점" if term == "runs" else "개"
            significance = f"p={row.p_value:.3g}" if row.p_value > 0 else "p<0.001"
            evidence.append(f"{term}: {row.coefficient:+.3f}분/{unit} ({significance})")
        rows.append({"hypothesis": hypothesis, "verdict": verdict, "evidence": ", ".join(evidence)})
    base = scores.loc["Model 1"]
    for model in ("Model 2", "Model 3"):
        change = scores.loc[model] - base
        passed = (change.train_adjusted_r2 > 0 and change.test_mae < 0 and change.test_rmse < 0)
        rows.append({
            "hypothesis": f"H4 ({model})", "verdict": "지지" if passed else "미지지",
            "evidence": (f"학습 수정 R² {change.train_adjusted_r2:+.4f}, "
                         f"평가 MAE {change.test_mae:+.3f}분, RMSE {change.test_rmse:+.3f}분"),
        })
    results = pd.DataFrame(rows)
    save_table(results, tables / "hypotheses.csv")
    return results


def run_analysis(games, tables):
    """전체 경기와 9이닝 경기에서 분석을 실행하고 시각화 자료를 반환한다."""
    nine = games.loc[games["game_type"].eq("9이닝")]
    print("\n[2] 탐색적 분석")
    for label, data in (("all", games), ("nine", nine)):
        folder = tables / label
        folder.mkdir(exist_ok=True)
        correlation, season = exploratory(data, folder)
    print(season.to_string())

    print("\n[3] 단순회귀와 잔차 분석")
    simple_rows, score_frames, coefficient_frames = [], [], []
    for label, data in (("all", games), ("nine", nine)):
        model, summary = fit_simple(data)
        residuals = residual_analysis(data, model, tables, label)
        _, trimmed = fit_simple(residuals.loc[~residuals["outlier_candidate"]])
        simple_rows.extend([{"sample": label, "outliers": "included", **summary},
                            {"sample": label, "outliers": "excluded", **trimmed}])
        print(f"{label}: 경기시간 = {summary['intercept']:.3f} + "
              f"{summary['slope']:.3f} × 투구 수, R²={summary['r2']:.4f}, "
              f"MAE={summary['mae']:.2f}분, RMSE={summary['rmse']:.2f}분")
        print(f"잔차 이상치 후보 {residuals['outlier_candidate'].sum()}경기")
        # 시즌별 비율을 보존한 동일 난수 분할을 모든 모델이 공유한다.
        train, test = train_test_split(data.index, test_size=.2, random_state=42,
                                       stratify=data["season"])
        scores, coefficients = compare_models(data, train, test, label, tables)
        trimmed_scores, trimmed_coefficients = sensitivity_split(
            data, train, test, f"{label}_trimmed", tables)
        score_frames.extend([scores, trimmed_scores])
        coefficient_frames.extend([coefficients, trimmed_coefficients])

    save_table(pd.DataFrame(simple_rows), tables / "simple_regression.csv")
    cases = similar_games(residuals, tables)
    if not cases.empty:
        print(cases.groupby("category", sort=False).head(1)[
            ["category", "game_id_a", "game_id_b", "pitches_gap", "minutes_gap"]
        ].to_string(index=False))
    print("\n[4] 다중회귀 및 평가")
    all_scores = pd.concat(score_frames, ignore_index=True)
    all_coefficients = pd.concat(coefficient_frames, ignore_index=True)
    save_table(all_scores, tables / "model_performance.csv")
    save_table(all_coefficients, tables / "model_coefficients_vif.csv")
    print(all_scores.round(4).to_string(index=False))
    print(coefficients.round(4).to_string(index=False))
    print("\n[5] 가설 검증")
    print(hypothesis_results(coefficients, scores, tables).to_string(index=False))
    return residuals, correlation, season, scores, coefficients, cases
