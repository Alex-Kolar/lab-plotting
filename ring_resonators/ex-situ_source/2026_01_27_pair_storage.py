import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from lmfit.models import GaussianModel, ConstantModel


FILENAME = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_01_27/pair_storage_1_27_2026_194988882MHz_pump.txt')
FILENAME_OFFRES = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
                   '/Mounted_device_mk_5/10mK/2026_01_27/pair_storage_1_27_2026_194988720MHz_pump.txt')


# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
xlim_range = 4.5  # size of x lims (in us)
color_offres = 'cornflowerblue'
color = 'coral'


# NOTE: first line of csv needs extra tab added
# otherwise the columns will not be read properly
df = pd.read_csv(FILENAME, sep='\t')
df_offres = pd.read_csv(FILENAME_OFFRES, sep='\t')
coincidence = df["Counts"]
coincidence_offres = df_offres["Counts"]
time = df["Time(ps)"]  # unit: ps
time *= 1e-6  # unit: us
time_diff = time[1] - time[0]  # spacing of histogram

center = time[np.argmax(coincidence)]
time -= center


# plot coincidence (no echo)
fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(time, coincidence_offres, color=color_offres)

ax.set_xlim(-xlim_range/2, xlim_range/2)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Offres)")

fig.tight_layout()
fig.show()

# plot coincidence
fig, ax = plt.subplots(figsize=(8, 6))

# ax.bar(time, coincidence, width=time_diff, color=color)
ax.plot(time, coincidence, color=color)

xlim = (-xlim_range/2, xlim_range/2)
ax.set_xlim(xlim)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence")

fig.tight_layout()
fig.show()
