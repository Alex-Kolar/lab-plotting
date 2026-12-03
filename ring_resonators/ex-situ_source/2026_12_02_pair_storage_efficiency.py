import pandas as pd
import numpy as np
import glob
import os
import matplotlib as mpl
import matplotlib.pyplot as plt


DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_12_02/afc_longterm_194991_900_GHz')
FILENAME_OFFRES = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
                   '/Mounted_device_mk_5/10mK/2026_12_01/1hr_offres.txt')


# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
xlim_range = 4.5  # size of x lims (in us)
xlim_echo = (-0.5, 1.5)
xlim_range_small = 0.1
color_offres = 'cornflowerblue'
color = 'coral'

# data params
time_offres = (-0.001, 0.005)
time_echo = np.array(time_offres) + 1
time_uncorr = np.array(time_offres) - 1


def sort_func(filename):
    file_parts = filename.split('_')
    try:
        return int(file_parts[-1].split('.')[0])
    except ValueError:
        return 0


# load data and plot individual files
all_files = glob.glob(os.path.join(DATA_DIR, '*.npz'))
all_files.sort(key=sort_func)

all_counts = []
all_bins = []
all_freqs = []
file_numbers = []
for file in all_files:
    try:
        file_number = int(file.split('/')[-1].split('.')[0].split('_')[-1])
    except ValueError:
        file_number = 0
    file_numbers.append(file_number)

    data = np.load(file)
    counts = data['counts']
    bins = data['bins']
    freqs_start = data['freq_start']
    freqs_end = data['freq_end']
    all_counts.append(counts)
    all_bins.append(bins)
    all_freqs.append((freqs_start, freqs_end))

# sum and normalize
total_counts = np.sum(all_counts, axis=0)
coincidence = total_counts / len(all_counts)  # per-hour rate
time = all_bins[0]

df_offres = pd.read_csv(FILENAME_OFFRES, sep='\t')
coincidence_offres = df_offres["Counts"]
coincidence_offres = np.flip(coincidence_offres)  # since offres recorded with flipped snspd channels
coincidence_offres = coincidence_offres.to_numpy()

center = time[np.argmax(coincidence)]
time -= center


# plot overlaid
plt.plot(time, coincidence_offres, color=color_offres)
plt.plot(time, coincidence, color=color)
# plt.xlim(-xlim_range/2, xlim_range/2)
plt.xlim(xlim_echo)
plt.xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
plt.ylabel("Coincidence Counts")
plt.title("Two-Photon Coincidence with AFC Storage")
plt.tight_layout()
plt.show()

# gather number of counts
idx_in = np.logical_and(time > time_offres[0], time < time_offres[1])
idx_echo = np.logical_and(time > time_echo[0], time < time_echo[1])
idx_uncorr = np.logical_and(time > time_uncorr[0], time < time_uncorr[1])
counts_in = np.sum(coincidence_offres[idx_in])
counts_echo = np.sum(coincidence[idx_echo])
counts_uncorr = np.sum(coincidence[idx_uncorr])
print(coincidence_offres[idx_in])
print(coincidence[idx_echo])
print(coincidence[idx_uncorr])
print(f'Efficiency: {counts_echo/counts_in}')
print(f'g(2): {counts_echo/counts_uncorr}')


# plot zoomed-in input coincidence (no echo)
fig, ax = plt.subplots()

ax.plot(time, coincidence_offres, color=color_offres)

ax.set_xlim(-xlim_range_small/2, xlim_range_small/2)
ax.set_ylim(0, 500)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Off Resonance)")

fig.tight_layout()
fig.show()

# plot echo only (no input)
fig, ax = plt.subplots()

ax.plot(time, coincidence, color=color)

xlim = (-xlim_range/2, xlim_range/2)
ax.set_xlim(xlim)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Echo)")

fig.tight_layout()
fig.show()

# plot zoomed-in echo coincidence (no input)
fig, ax = plt.subplots()

ax.plot(time, coincidence, color=color)

ax.set_xlim(-xlim_range_small/2 + 1, xlim_range_small/2 + 1)
ax.set_ylim(0, 25)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts")
ax.set_title("Two-Photon Coincidence (Off Resonance)")

fig.tight_layout()
fig.show()
