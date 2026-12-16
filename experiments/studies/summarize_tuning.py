"""Summarize paired tuning results across initializations within each public split."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from statistics import mean, stdev


def summarize(folder):
    sql = """SELECT model,dataset,common_accuracy,tuned_accuracy,delta_pp,tuned_params
             FROM paired_results ORDER BY model,dataset,seed"""
    paired = defaultdict(list)
    with closing(sqlite3.connect((folder / "tuned-test.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for model, dataset, common, tuned, delta, params in db.execute(sql):
            paired[model, dataset].append((common, tuned, delta, params))
    if len(paired) != 26 or any(len(pairs) != 3 for pairs in paired.values()):
        raise ValueError("The comparison requires three paired fits for each of 13 models on both citation graphs.")
    out = folder / "citation-tuning.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "dataset", "paired_fits", "common_mean_pct", "tuned_mean_pct",
                         "mean_difference_pp", "difference_sd_pp", "lr", "updates", "weight_decay"])
        for (model, dataset), pairs in paired.items():
            common, tuned, difference, settings = zip(*pairs)
            params = json.loads(settings[0])
            writer.writerow([model, dataset, len(pairs), 100*mean(common), 100*mean(tuned),
                             mean(difference), stdev(difference), params["lr"], params["updates"],
                             params["weight_decay"]])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(summarize(parser.parse_args().results))
