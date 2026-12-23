# rowblame

Finds **which slice of a data update hurts your model**, even when the update helps overall.

You retrain on this month's data and the score moves. Thousands of rows changed. Which ones hurt? `rowblame` compares the two versions, describes the changed rows as slices (`source = 'vendor_b'`, `month = 'Jan' and scanner = 'C'`), reverts slices one at a time and retrains to see what really happens to the score.

```python
from rowblame import blame

def evaluate(train, seed):
    model = fit(train)                 # your training code
    return -log_loss(y_test, model.predict_proba(X_test))   # fixed test set, higher is better

print(blame(old_df, new_df, key="id", evaluate=evaluate, columns=["source", "month"]))
```

It gives one of three answers: the slice to blame and the score you gain by reverting it, a warning that the update as a whole is harmful, or nothing clearly harmful.

## How it works

1. **Diff** the versions by key into added, removed and modified rows.
2. **Race** the slices: revert each one, retrain, drop the weakest, and repeat with more seeds. The leaders are then combined into two-column slices.
3. **Confirm** the winner with seeds the search never used. Reverting it must beat both keeping the update and reverting the same number of random changed rows. The second check rules out effects that come only from having less new data.

## Does it work?

I planted known faults in updates to scikit-learn's digits data: 80 updates, 10 per row. The baseline is the usual shortcut: blame the slice where the old model has the highest loss.

| Fault | Update | rowblame | Baseline |
|---|---|---:|---:|
| Wrong labels from one scanner | plain | 10/10 | 10/10 |
| | also adds a digit the old data lacked | 10/10 | 0/10 |
| Wrong labels from one scanner in one month | plain | 10/10 | 10/10 |
| | also adds a new digit | 10/10 | 0/10 |
| Mirrored images from one scanner | plain | 1/10 | 10/10 |
| | also adds a new digit | 7/10 | 0/10 |
| No fault (correct answer: blame nothing) | both | 20/20 | 0/20 |

The baseline works when the only unusual rows are the bad ones. It fails when the update also brings something new and useful, because new looks the same as wrong to the old model.

rowblame ignores faults that don't hurt the score. Fixing the mirrored images was worth only about 0.01 in log loss, which is why it often left them alone. Among the 50 faults worth at least 0.01, it found 47 and the baseline found 23.

**The score you pick matters.** With plain accuracy on the same 497-image test set, most faults moved the score by less than a point. rowblame then found 9 of the 14 worth at least a point, and the baseline found 5. Use a smooth score such as log loss if you can.

Rerun it with `python benchmarks/planted_faults.py "log loss"` or `accuracy`.

## Limits

- It retrains about 150 times with two slicing columns, so it suits models that train in seconds or minutes. Set `n_jobs` to run in parallel.
- It names one slice, of at most two columns. If there are several faults, fix one and run it again.
- Text columns with more than 50 different values are skipped, with a warning.
- The benchmark is one small dataset with planted faults. I haven't tested it on a real production incident.
- The intervals cover training noise, not test-set noise. Set `min_gain` to the smallest change you would act on.

## Install and test

```bash
pip install -e .[test]
pytest
```

## Related work

[df-bisect](https://github.com/droppey/df-bisect) shrinks a DataFrame that triggers a failure, and [trainsect](https://github.com/habib-analyst/trainsect) bisects the steps of one training run. In research, [Gopher](https://arxiv.org/abs/2112.09745) finds training-data slices that explain a model's bias, and [ModelDiff](https://arxiv.org/abs/2211.12491) compares two learning algorithms through their training data. The ideas of slicing data and retraining without it are not new. What I had not found, as of December 2026, is a tool that applies them to the difference between two dataset versions and checks the answer against reverting random rows. If you know one, please open an issue.

## Author

[Manognya Lokesh Reddy](https://github.com/Manognya86). Built with AI assistance (Claude Code). MIT license.
