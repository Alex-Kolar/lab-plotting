import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import glob
import os


FILENAME = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_03_30/afc_longterm/afc_storage_experiment.npz')
FILENAME_OFFRES = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
                   '/Mounted_device_mk_5/10mK/2026_03_31/afc_longterm/afc_storage_experiment.npz')
DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_03_30/afc_longterm')


# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
# xlim_range = 4.5  # size of x lims (in us)
xlim_echo = (-0.5, 1.5)
xlim_range_small = 0.06
color_offres = 'cornflowerblue'
color = 'coral'


# load all data for longer integration storage experiment
def sort_func(filename):
    file_parts = filename.split('_')
    try:
        return int(file_parts[-1].split('.')[0])
    except ValueError:
        return 0

# gather files
all_files = glob.glob(os.path.join(DATA_DIR, '*.npz'))
all_files.sort(key=sort_func)
# load data and plot individual files
all_counts = []
all_bins = []

for file in all_files:
    try:
        file_number = int(file.split('/')[-1].split('.')[0].split('_')[-1])
    except ValueError:
        file_number = 0

    data = np.load(file)
    counts = data['counts']
    bins = data['bins']
    freqs_start = data['freq_start']
    freqs_end = data['freq_end']
    all_counts.append(counts)
    all_bins.append(bins)

all_hist = np.sum(all_counts, axis=0)

# get data from first file
bins = all_bins[0]
center = bins[np.argmax(all_counts[0])]
bins -= center


# load data for efficiency measurement
data = np.load(FILENAME)
data_offres = np.load(FILENAME_OFFRES)
coincidence = data["counts"]
coincidence_offres = data_offres["counts"]
time = data["bins"]

center = time[np.argmax(coincidence)]
time -= center


# plot overlaid
plt.plot(time, coincidence_offres, color=color_offres)
plt.plot(time, coincidence, color=color)
plt.xlim(xlim_echo)
plt.xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
plt.ylabel("Coincidence Counts")
plt.title("Two-Photon Coincidence with AFC Storage")
plt.tight_layout()
plt.show()

# plot zoomed-in input coincidence (no echo)
fig, ax = plt.subplots()
ax.plot(time, coincidence_offres, color=color_offres)
ax.set_xlim(-xlim_range_small/2, xlim_range_small/2)
ax.set_ylim(0, 1750)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Input)")

fig.tight_layout()
fig.show()

# plot zoomed-in echo only (no input)
fig, ax = plt.subplots()
ax.plot(time, coincidence, color=color)
ax.set_xlim(-xlim_range_small/2 + 1, xlim_range_small/2 + 1)
ax.set_ylim(0, 60)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Echo)")

fig.tight_layout()
fig.show()


# combined into subplots
fig, axs = plt.subplots(1, 3, dpi=300, figsize=(12, 3))

axs[0].plot(time, coincidence_offres, color=color_offres,
            label='Waveguide Input')
axs[0].plot(time, coincidence, color=color,
            label='Waveguide Output')
axs[0].set_xlim(xlim_echo)
axs[0].set_ylim(0, 2000)
axs[0].set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
axs[0].set_ylabel("Coincidence Counts")
axs[0].legend(frameon=False)
# axs[0].set_title("Two-Photon Coincidence with AFC Storage")

axs[1].plot(time, coincidence_offres, color=color_offres)
axs[1].set_xlim(-xlim_range_small/2, xlim_range_small/2)
axs[1].set_ylim(0, 2000)
axs[1].set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
# axs[1].set_title("Two-Photon Coincidence (Input)")

axs[2].plot(time, all_hist, color=color)
axs[2].set_xlim(-xlim_range_small/2 + 1, xlim_range_small/2 + 1)
axs[2].set_ylim(0, 1000)
axs[2].set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
# axs[2].set_title("Two-Photon Coincidence (Echo)")

fig.tight_layout()
fig.show()
