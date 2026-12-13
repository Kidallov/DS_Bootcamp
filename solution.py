import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

KEY = ["search_id", "item_id"]
HISTORY = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
DTYPES = {name: "string" for name in KEY + ["query", "title"]}
DTYPES.update({name: "float32" for name in HISTORY})


def read_train():
    labels = pd.read_csv("train.csv.gz", usecols=["search_id", "target"], dtype=DTYPES)

    mask = labels["target"] > 0
    active_searches = labels.loc[mask, "search_id"]
    active = active_searches.unique()

    print(f"Выдач с действием: {len(active)} из {labels['search_id'].nunique()}")
    del labels

    parts = []

    with pd.read_csv("train.csv.gz", dtype=DTYPES, chunksize=120_000) as reader:
        for chunk in reader:
            mask = chunk["search_id"].isin(active)
            filtered_chunk = chunk.loc[mask]
            parts.append(filtered_chunk)
    return pd.concat(parts, ignore_index=True)


def dcg10(rows, scores):
    ranked = rows[KEY + ["target"]].assign(score=np.asarray(scores))
    ranked = ranked.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    position = ranked.groupby("search_id", sort=False).cumcount() + 1
    gain = ranked["target"] / np.log2(position + 1)
    return gain.where(position <= 10, 0).groupby(ranked["search_id"], sort=False).sum()


def ndcg10(rows, scores):
    ideal = dcg10(rows, rows["target"])
    actual = dcg10(rows, scores)
    return (actual / ideal.where(ideal > 0)).mean()


def training_labels(rows):
    ideal = dcg10(rows, rows["target"])
    return rows["target"] / rows["search_id"].map(ideal)


def words(text):
    return re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))


def trigrams(tokens):
    line = " ".join(tokens)
    return {line[i : i + 3] for i in range(len(line) - 2)}


def compare_text(query, title):
    q, t = words(query), words(title)
    query_set, title_set = set(q), set(t)
    numbers = {word for word in q if word.isdigit()}
    qs, ts = trigrams(q), trigrams(t)
    common = len(qs & ts)
    qn, tn = set(re.findall(r"\d+", query)), set(re.findall(r"\d+", title))
    return (
        len(q),
        len(t),
        len(title),
        len(query_set & title_set) / max(len(query_set), 1),
        len(query_set & title_set) / max(len(title_set), 1),
        len(numbers - title_set),
        bool(q) and t[: len(q)] == q,
        len("".join(q)),
        common / max(len(qs), 1),
        common / max(len(ts), 1),
        len(qn - tn),
        len(tn - qn),
        len(title_set),
        bool(q) and " ".join(q) in " ".join(t),
    )


TEXT = [
    "query_words",
    "title_words",
    "title_chars",
    "coverage",
    "precision",
    "missing_numbers",
    "starts_with_query",
]
DETAILS = [
    "qlen",
    "tri_q",
    "tri_t",
    "missing_digits",
    "extra_digits",
    "unique_title",
    "substring",
]
EXTRA = DETAILS + [
    "rel_tri_q",
    "rel_coverage",
    "rel_title",
    "loc_pctr",
    "pctr_z",
    "pctr_share",
    "rel_price_abs",
]


def make_features(rows):
    groups = rows.groupby("search_id", sort=False)
    x = rows[["pctr", "price", "item_age_days"]].copy()
    x["group_size"] = groups["item_id"].transform("size")
    x["pctr_rank"] = groups["pctr"].rank(ascending=False, method="min")
    x["pctr_gap"] = groups["pctr"].transform("max") - rows["pctr"]
    x["price_rank"] = groups["price"].rank(pct=True)
    x["age_rank"] = groups["item_age_days"].rank(pct=True)
    x["relative_price"] = np.log1p(rows["price"]) - np.log1p(
        groups["price"].transform("median")
    )
    location = rows.groupby(["search_id", "location_id"], sort=False)
    x["location_share"] = location["item_id"].transform("size") / x["group_size"]

    pairs = zip(rows["query"].fillna(""), rows["title"].fillna(""))
    values = np.empty((len(rows), len(TEXT + DETAILS)), dtype="float32")
    for i, (query, title) in enumerate(pairs):
        values[i] = compare_text(query, title)
    text = pd.DataFrame(values, columns=TEXT + DETAILS, index=rows.index)
    x[TEXT] = text[TEXT]
    x[HISTORY] = rows[HISTORY]
    x = x.astype("float32")
    x["category"] = rows["category"].astype("int32")

    relative = text[DETAILS].copy()
    relative["rel_tri_q"] = text["tri_q"].groupby(rows["search_id"]).rank(pct=True)
    relative["rel_coverage"] = x["coverage"].groupby(rows["search_id"]).rank(pct=True)
    relative["rel_title"] = x["title_chars"].groupby(rows["search_id"]).rank(pct=True)
    mean = groups["pctr"].transform("mean")
    relative["loc_pctr"] = location["pctr"].transform("mean") - mean
    relative["pctr_z"] = (x["pctr"] - mean) / (groups["pctr"].transform("std") + 1e-6)
    relative["pctr_share"] = x["pctr"] / (mean + 1e-6)
    relative["rel_price_abs"] = x["relative_price"].abs()
    return pd.concat([x, relative.astype("float32")], axis=1)


VARIANTS = {
    "base": TEXT + HISTORY + EXTRA,
    "base+text": HISTORY + EXTRA,
    "base+text+history": EXTRA,
    "full": [],
}


def fit_model(x, y):
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=180,
        depth=7,
        learning_rate=0.08,
        cat_features=["category"],
        one_hot_max_size=50,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(x, y)


def validate(rows, x, y, day=4):
    train = rows["day"] < day
    check = rows["day"] == day
    valid = rows.loc[check, KEY + ["target", "pctr"]]
    print(
        f"День {day}: {len(valid)} показов, {valid['search_id'].nunique()} выдач с действием"
    )
    zero = ndcg10(valid, np.zeros(len(valid)))
    print(f"Нулевой прогноз: {zero:.8f}")
    results = {"pctr": ndcg10(valid, valid["pctr"])}
    print(f"pctr: {results['pctr']:.8f}")
    for name, excluded in VARIANTS.items():
        features = x.drop(columns=excluded)
        model = fit_model(features.loc[train], y.loc[train])
        scores = model.predict(features.loc[check])
        results[name] = ndcg10(valid, scores)
        print(f"{name}: {results[name]:.8f}")
    return max(results, key=results.get)


def predict_test():
    rows = read_train()
    x = make_features(rows)
    y = training_labels(rows)
    best = validate(rows, x, y)
    print(f"Выбран вариант: {best}")
    del rows
    if best != "pctr":
        model = fit_model(x.drop(columns=VARIANTS[best]), y)
        importance = pd.Series(model.feature_importances_, index=model.feature_names_)
        print("Пять самых важных признаков модели:")
        print(importance.nlargest(5).round(2).to_string())
    del x, y

    test = pd.read_csv("test.csv.gz", dtype=DTYPES)
    if best == "pctr":
        scores = test["pctr"]
    else:
        scores = model.predict(make_features(test).drop(columns=VARIANTS[best]))
    return test[KEY].assign(score=scores)


def fill_template(template, predictions):
    pairs = template[KEY]
    if len(predictions) != len(pairs):
        raise ValueError("Разное число прогнозов и строк шаблона")
    result = pairs.merge(predictions, on=KEY, how="left", validate="one_to_one")
    if not np.isfinite(result["score"]).all():
        raise ValueError("Пропущена пара или получен неконечный score")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("."))
    out = parser.parse_args().out
    csv_path = out / "submission.csv"
    txt_path = out / "submission-top10.txt"
    if csv_path.exists() or txt_path.exists():
        parser.error("Ответ уже существует. Задайте другую папку через --out.")
    predictions = predict_test()
    template = pd.read_csv("sample_submission.csv", dtype=DTYPES)
    result = fill_template(template, predictions)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(csv_path, index=False, mode="x")
    print(f"{csv_path}: {len(result)} строк")
    subprocess.run(
        [
            sys.executable,
            "-B",
            "pack_submission.py",
            str(csv_path),
            "--candidates",
            "test.csv.gz",
            "--output",
            str(txt_path),
        ],
        check=True,
        timeout=180,
    )


if __name__ == "__main__":
    main()
