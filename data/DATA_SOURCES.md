# Data sources (all real, all openly licensed)
| Data | Source | Licence | Used for |
|---|---|---|---|
| 154 labelled local earthquakes (P at sample 3000, S pick, 100 Hz, vertical comp. extracted) | PhaseNet repo `dataset/waveform_train` – https://github.com/AI4EPS/PhaseNet (Zhu & Beroza 2019). NCEDC networks NC, BG, BK, PG, NN, PB, CI, NP, TA | MIT | event episodes + 30 s real pre-event noise |
| 100 labelled local earthquakes, station TA.109C, with magnitude/distance metadata | STEAD sample in EQTransformer repo – https://github.com/smousavi05/EQTransformer (Mousavi et al. 2020; STEAD, Mousavi et al. 2019) | MIT / CC0 | event episodes |
| 7 h continuous 100 Hz, CI.CLC & CI.CCC, 2019-07-04 (Ridgecrest sequence) | PhaseNet repo `demo/mseed` | MIT | 30 min real ambient noise (pre-M6.4) as the noise pool; main-shock stream for the dashboard demo |
| Pakistan earthquake catalogue (29 events 1935–2023) | Wikipedia "List of earthquakes in Pakistan" (cites USGS ComCat); EarthSky for the 2013 Awaran epicentre | CC BY-SA | dashboard map / `earthquakes` table. Coordinates = approximate locality centres |

## Limitation (important)
No Pakistani waveforms were downloadable where this was built (USGS/IRIS blocked). All detector results are on **California** data.
`scripts/00_fetch_pakistan_waveforms.py` (untested) shows how to pull II.NIL (Islamabad) waveforms with ObsPy; labelling P arrivals is then needed.
Noise-only episodes are real but unlabelled: they may contain small unlisted local events, which inflates false-alarm rates even at "Clean".
