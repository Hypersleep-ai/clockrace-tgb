# ClockRace 2 with delayed feedback

ClockRace 2 improved our original scores on all four datasets. Each prediction excludes the current batch of 200 events and every event at the query timestamp. The [technical report](REPORT.md) gives the measured improvements, five fits per task, decisions on validation and prior use of the benchmark. The [earlier timing comparison](../README.md#delayed-feedback) keeps the model fixed to isolate the effect of waiting.

## Reproduce a score

Start at the root of this repository. Follow the [Python setup](../README.md#environment) and use GNU C++ with C++20 support on Linux. Keep `src/` beside `clockrace2/`. Run the synthetic checks without downloading any data.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python clockrace2/test_models.py
```

Choose one row. The second column selects the matching [weight file](https://github.com/Hypersleep-ai/clockrace-tgb/releases/tag/clockrace2-200-v1).

| Dataset | File suffix | Validation queries | Test queries | Disk arrays for refitting |
| --- | --- | ---: | ---: | ---: |
| tgbl-flight-v2 | `flight` | 10,099,015 | 10,026,943 | 6,616,000,000 bytes |
| thgl-forum | `forum` | 3,563,658 | 3,563,653 | 11,051,600,000 bytes |
| tgbl-review-v2 | `review` | 730,784 | 728,919 | 12,748,400,000 bytes |
| thgl-myket | `myket` | 8,044,922 | 8,044,915 | 7,624,000,000 bytes |

```sh
entry=tgbl-flight-v2
name=flight
file="clockrace2-$name.npz"
mkdir -p clockrace2/weights
curl -fL "https://github.com/Hypersleep-ai/clockrace-tgb/releases/download/clockrace2-200-v1/$file" -o "clockrace2/weights/$file"
```

The archive holds numeric arrays for five runs. The loader checks its SHA-256 against the [matching manifest](manifests/) before loading it with pickle disabled. Use only the original TGB datasets under their terms. If you already have the official files, pass `--data PATH` to each command. Point to the directory containing the dataset folders, such as `tgbl_flight/`. Otherwise the following command fetches the dataset via py-tgb 2.3.0 into the default directory. The downloaded dataset covers all splits.

```sh
PYTHONPATH="$PWD/src/.cache/pylib_tgb" python - "$entry" <<'PY'
import os, sys
from pathlib import Path
from tgb.linkproppred.dataset import LinkPropPredDataset
from tgb.utils.info import PROJ_DIR
folder = Path("src/data/tgb/root").resolve()
folder.mkdir(parents=True, exist_ok=True)
LinkPropPredDataset(name=sys.argv[1].removesuffix("-v2"), root=os.path.relpath(folder, PROJ_DIR))
PY
python clockrace2/run.py "$entry"
```

This evaluates validation. It prints each run's mean reciprocal rank, the mean and sample standard deviation over runs, counts and rank hashes. Compare with the [reported runs](REPORT.md#runs). Compiler, library and CPU differences can move close scores across ties. For an independent final evaluation of the frozen entry use `python clockrace2/run.py "$entry" --split test`. Use validation for model choices.

## Refit

The first command below trains the original five models with their original per-timestamp validation and replays them at the new delay. Use a clean copy if the original output files exist. The second trains the two added stages with the same delay as the new evaluation. The third evaluates the resulting models on validation.

```sh
scratch="$PWD/local-$entry"
mkdir -p "$scratch"
python timing.py "$entry" --fit
python clockrace2/train.py "$entry" --anchors src/experiments/results/tgb \
  --scratch "$scratch" --out "$scratch/refit"
python clockrace2/run.py "$entry" --weights "$scratch/refit" --manifests "$scratch/refit"
```

To refit only the added stages, download the matching weight file, omit the `timing.py` command and omit `--anchors src/experiments/results/tgb`. Each fit requires a new output directory. Use disk for scratch. The table counts only the temporary training arrays. Allow additional space for the raw and processed data, headers, compiler output and checkpoints. The report gives measured evaluation resources. A new fit can select a different original checkpoint or produce different weights.

## Where to look

[Event order and split boundaries](events.py) · [training rows and alternatives](training_data.py) · [training](train.py) · [model](model.py) · [history](stream.py) · [predictions](predict.py) · [toolkit verification](check_tgb.py) · [weight format and CLI](run.py)
