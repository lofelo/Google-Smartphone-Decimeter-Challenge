# Smartphone decimeter positioning

Built for the Kaggle competition
[Google Smartphone Decimeter Challenge 2023-2024](https://www.kaggle.com/competitions/smartphone-decimeter-2023).
Error in meters on its test trips (average of the 50th and 95th percentiles), lower is better:

| | Private | Public |
|---|---|---|
| **This project** (late submission, not ranked) | **0.401** | **0.404** |
| Competition winner | 0.883 | 0.905 |

## Run it

You need Python 3.13, 16 GB of memory and 30 GB of free disk space (16 GB for the dataset).

1. Install the libraries: `pip install -r requirements.txt`
2. Download the [dataset](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) and
   unzip it in a folder called `data`, so that `data/sdc2023/train` exists.
3. Run `python run.py`

It writes `submission.csv`, ready to upload to Kaggle. On an 8-core laptop it takes about 15 minutes,
including 1 GB of downloads. `python run.py --validate` solves the training trips instead and prints
the error against their real routes (0.28 m on average).

## How it works

1. **Base stations** ([corrections.py](gsdc/corrections.py)). Fixed stations in the area, whose
   position is known, show how wrong each satellite is at every moment.
2. **Phone errors** ([code_errors.py](gsdc/code_errors.py), [antenna.py](gsdc/antenna.py)). Each phone
   model makes its own typical errors, learned from the training trips.
3. **The whole trip at once** ([fusion.py](gsdc/fusion.py)). Finds the route that best fits all the
   satellite signals and motion sensors together.
4. **The wave as a ruler** ([ambiguity.py](gsdc/ambiguity.py)). The satellite signal is a wave of about
   20 cm. Only one position makes the waves of all the satellites fit. Cheap phones are too noisy
   for this step.
5. **Lanes** ([lane_map.py](gsdc/lane_map.py)). The routes of other trips show where the lanes are.

## Limitations

It does not work live: it needs the whole recording and data from nearby base stations that is
published later. It is tuned on the training trips of this competition, so expect larger errors with
other phones or on other roads. Cheap phones do much worse (about 0.9 m, against 0.2 m for good
ones), and the lanes only help on streets that also appear in other trips.

## Credits

Base station data from [SOPAC](http://sopac-csrc.ucsd.edu), satellite orbits from
[BKG](https://igs.bkg.bund.de) and station coordinates from the
[Nevada Geodetic Laboratory](https://geodesy.unr.edu). Several ideas come from the published solutions
of other participants, above all [Taro Suzuki's](https://github.com/taroz/gsdc2023).
