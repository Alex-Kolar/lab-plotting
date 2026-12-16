import pandas as pd
import numpy as np
import glob
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from lmfit import Model


DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_12_03/afc_longterm')
DATA_DIR_OFFRES = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
                   '/Mounted_device_mk_5/10mK/2026_12_03')
START_FILE = 2  # for file collection
END_FILE = 10  # for file collection


# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
xlim_echo = (-0.5, 1.5)
xlim_range_small = 0.1
ylim_input = (0, 150)
ylim_echo = (0, 7)
color_offres = 'cornflowerblue'
color = 'coral'
color_uncorr = 'mediumpurple'

# data params
time_offres = (-0.002, 0.005)
time_echo = np.array(time_offres) + 1
time_uncorr = np.array(time_offres) - 1
echo_bg_region = (0.99, 1.01)
echo_bg_region_wide = (0.9, 1.1)


# data functions
def sort_func(filename):
    file_parts = filename.split('_')
    try:
        return int(file_parts[-1].split('.')[0])
    except ValueError:
        return 0

def triangle_bg(t,t0,slope,height):
    return height - np.abs(slope*(t-t0))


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
total_counts = np.sum(all_counts[START_FILE:END_FILE], axis=0)
coincidence = total_counts / (END_FILE-START_FILE)  # per-hour rate
time = all_bins[0]

# gather offres data
all_files_offres = glob.glob(os.path.join(DATA_DIR_OFFRES, 'offres*.txt'))
all_files_offres.sort(key=sort_func)
all_counts_offres = []
for file in all_files_offres:
    data = pd.read_csv(file, sep='\t')
    all_counts_offres.append(data["Counts"])

total_offres = np.sum(all_counts_offres, axis=0)
coincidence_offres = total_offres / len(all_counts_offres)  # per-hour rate

center = time[np.argmax(coincidence)]
time -= center


# plot overlaid
plt.plot(time, coincidence_offres, color=color_offres)
plt.plot(time, coincidence, color=color)
plt.xlim(xlim_echo)
plt.xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
plt.ylabel("Coincidence Counts per Hour")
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

# calculate g(2) using mean and std of uncorrelated echo
# idx_echo = np.where(np.logical_and(time >= echo_bg_region[0], time <= echo_bg_region[1]))[0]
# print('echo idx:', idx_echo)
idx_uncorr_echo = np.where(np.logical_and(time >= echo_bg_region[0] - 2, time <= echo_bg_region[1] - 2))[0]
print('uncorrelated echo idx:', idx_uncorr_echo)

bg = np.mean(total_counts[idx_uncorr_echo])
bg_err = np.std(total_counts[idx_uncorr_echo])
# max_echo = np.max(total_counts[idx_echo])
echo = np.mean(total_counts[idx_echo])
g2 = echo / bg
g2_err = g2 * (bg_err / bg)
print(f'Background per bin: {bg:.3f} +/- {bg_err:.3f}')
print(f'Echo counts per bin: {echo:.3f}')
print(f'g(2) = {g2:.3f} +/- {g2_err:.3f}')


# plot zoomed-in input coincidence (no echo)
fig, ax = plt.subplots()

ax.plot(time, coincidence_offres, color=color_offres)

ax.set_xlim(-xlim_range_small/2, xlim_range_small/2)
ax.set_ylim(0, 150)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts per Hour")
ax.set_title("Two-Photon Coincidence (Off Resonance)")

fig.tight_layout()
fig.show()

# plot echo only (no input)
fig, ax = plt.subplots()

ax.plot(time, coincidence, color=color)

ax.set_xlim(-xlim_range_small/2 + 1, xlim_range_small/2 + 1)
ax.set_ylim(0, 7)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts per Hour")
ax.set_title("Two-Photon Coincidence (Echo)")

fig.tight_layout()
fig.show()

# plot uncorrelated echo only (no input)
fig, ax = plt.subplots()

ax.plot(time, coincidence, color=color_uncorr)

ax.set_xlim(-xlim_range_small/2 - 1, xlim_range_small/2 - 1)
ax.set_ylim(0, 7)
ax.set_xlabel(r"Timing Offset ($\mathrm{\mu}$s)")
ax.set_ylabel("Coincidence Counts per Hour")
ax.set_title("Two-Photon Coincidence (Uncorrelated Echo)")

fig.tight_layout()
fig.show()
