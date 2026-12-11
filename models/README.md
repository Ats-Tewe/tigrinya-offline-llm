# models/

`amharic_detector.pkl` belongs here.

It is the trained same-script Amharic drift detector described in Section 3.2
of the paper, which rejected 1,771 records that no script-level filter would
have caught. Tigrinya and Amharic share the Ge'ez script, so an Amharic
passage inside a Tigrinya corpus is invisible to a script-based filter; this
classifier is what catches it.

It is not in this repository yet because it still only exists on the machine
the project was trained on. `docs/DATA_AND_REPRODUCTION.md` has the commands
to copy it off.

`pipeline/train_amharic_detector.py` loads it from
`$TIGRINYA_ROOT/models/amharic_detector.pkl`, and can also retrain it from
scratch given the Tigrinya corpus and the Amharic comparison set.

## A note for anyone else loading this

`.pkl` is a Python pickle, and unpickling executes code. Only load this file
if you trust where you got it. If you would rather not,
`pipeline/train_amharic_detector.py` retrains the classifier from the corpus
and an Amharic comparison set, which is the safer route for a stranger.
