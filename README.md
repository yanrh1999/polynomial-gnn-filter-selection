# Polynomial Graph Neural Networks

Experiments for *A Critical Review of Filter Design and Selection for Node Classification*.

The studies compare short validation runs with filter selection informed by graph, feature and training-label summaries. They also examine how pilot duration affects that comparison, how tuning affects two citation benchmarks, and how well training progress can be predicted in synthetic regression.

## Local setup

Use Python 3.11 or 3.12 and a CUDA-capable NVIDIA GPU. Install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) in your Python environment. From this directory, run

```shell
python -m pip install -r requirements.txt
python run.py demo
```

The demo generates one synthetic graph, runs one fit on the GPU and writes a record to `results/demo.db`. It requires no datasets or additional model files. Regression uses NumPy and SciPy on the CPU. The other studies use the local GPU. Once dependencies and inputs are in place, experiments run offline.

## Studies

| Command | Study | Required inputs | Main output under `results/` |
|---|---|---|---|
| `python run.py regression` | 20 new graphs each from two synthetic families, 5,120 fits | Bundled regression predictors | `regression.db` and `regression.json` |
| `python run.py duration` | Compare pilots of 5, 10 and 20 updates | Bundled selection inputs | `selector.db` |
| `python run.py transfer` | Apply the fixed selection rules on six public networks | Six datasets below | `selector.db` |
| `python run.py tuning` | Joint citation study, 50 completed Optuna trials per architecture | Cora, PubMed and four source directories below | `optuna.db`, `tuned-test.db` and `citation-tuning.csv` |

Use `python run.py all` to run these four studies sequentially. Run one process per output directory. Repeat a command to resume from committed records. Use `python run.py summary` to regenerate `selector-summary.json` from the available decisions. Results depend on the local compute budget and hardware. See the [selection protocol](experiments/studies/selector-protocol.md) for the paired comparisons.

The citation search selects a shared configuration for Cora and PubMed. The separate network-specific search reported in Table 7 is outside this release.

## Public datasets

Put the original files together in `data/raw/`. Use `--data PATH` to choose a different parent of `raw/`. The loaders read local files and write a processed cache under that parent.

* [Planetoid data](https://github.com/kimiyoung/planetoid/tree/master/data) supplies Cora, CiteSeer and PubMed. For each name `cora`, `citeseer` and `pubmed`, copy the eight files `ind.NAME.SUFFIX` with suffixes `x`, `y`, `tx`, `ty`, `allx`, `ally`, `graph` and `test.index`.
* [Heterophilous graph datasets](https://github.com/yandex-research/heterophilous-graphs/tree/main/data) supplies `roman_empire.npz`, `amazon_ratings.npz` and `tolokers.npz`.

## Model implementations for citation tuning

Obtain the following source releases from the model authors. Extract them locally under the directory names shown. Each folder should contain the source files directly at the indicated relative paths, without an extra archive directory. Use `--sources PATH` to change the parent of these folders.

| Directory | Source release | Required subdirectories |
|---|---|---|
| `sources/BernNet` | [BernNet](https://github.com/ivam-he/BernNet/tree/79ef2bab5930477a12795f9c8530eb685e7c9262) | `NodeClassification/` |
| `sources/ChebNetII` | [ChebNetII](https://github.com/ivam-he/ChebNetII/tree/ded6c18cbe9673234071031767d17826ad632aca) | `main/` |
| `sources/JacobiConv` | [JacobiConv](https://github.com/GraphPKU/JacobiConv/tree/5e9e671fac63e680e0681fa9b4d8074960d2d65e) | `impl/` |
| `sources/FarOptBasis` | [FavardGNN and OptBasisGNN](https://github.com/yuziGuo/FarOptBasis/tree/1e3fdac8ea03b8c98110f740cd79afea9fd4831b) | `models/` and `layers/` |

The adapters load these Python modules locally. Third-party software and data remain subject to their original licenses. The repository includes the study settings and fitted selection inputs. Raw datasets, third-party packages and result databases are excluded.
