"""OPTIONAL (needs internet to IRIS/USGS - was NOT run in the build sandbox, which blocked those hosts). (Member A)
Downloads real vertical-component waveforms from a seismic station in Pakistan for catalogue events, so the same
pipeline (episodes -> detectors) can be re-run on Pakistan data.
Verify station codes/coordinates at https://ds.iris.edu/gmap/ before use. II.NIL (Nilore, Islamabad) is a GSN station."""
from obspy.clients.fdsn import Client
from obspy import UTCDateTime
import numpy as np, pathlib
out = pathlib.Path("data/raw/pakistan"); out.mkdir(parents=True, exist_ok=True)
iris, usgs = Client("IRIS"), Client("USGS")
cat = usgs.get_events(starttime=UTCDateTime("2022-01-01"), endtime=UTCDateTime("2024-12-31"), minmagnitude=4.0,
                      minlatitude=24, maxlatitude=37, minlongitude=61, maxlongitude=77)
for ev in cat:
    o = ev.preferred_origin(); t = o.time
    try:
        st = iris.get_waveforms("II", "NIL", "*", "BHZ", t - 300, t + 1500)   # 5 min before, 25 min after origin
        st.merge(fill_value=0); st.resample(100.0); st.detrend("demean")
        np.save(out / f"NIL_{t.strftime('%Y%m%dT%H%M%S')}_M{ev.preferred_magnitude().mag:.1f}.npy", st[0].data.astype("float32"))
        print("saved", t)
    except Exception as e:
        print("skip", t, e)
# Then: label P arrivals with a travel-time model (obspy.taup) or manual picks, cut 20-s episodes, and extend data.build_episodes().
