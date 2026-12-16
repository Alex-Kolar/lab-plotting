import glob
import os
import numpy as np
import matplotlib as mpl
import matplotlib.ticker as tck
import matplotlib.pyplot as plt
from lmfit.models import SineModel, ConstantModel


DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_12_15/afc_longterm')
START_FILE = 0
END_FILE = 13

# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
PLOT_ALL_FILES = False
target_freq = 194991.9  # unit: GHz
xlim_input = (-0.1, 0.1)
xlim_echo = (0.9, 1.1)
xlim_echo_uncorr = np.array(xlim_echo) - 2


def sort_func(filename):
    file_parts = filename.split('_')
    try:
        return int(file_parts[-1].split('.')[0])
    except ValueError:
        return 0


all_files = glob.glob(os.path.join(DATA_DIR, '*.npz'))
all_files.sort(key=sort_func)

# load data and plot individual files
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

    if PLOT_ALL_FILES:
        plt.plot(bins, counts,
                 color='cornflowerblue')
        plt.title(f'AFC Experiment {file_number}')
        plt.show()

# get center data
all_hist = np.sum(all_counts[START_FILE:END_FILE], axis=0)
bins = all_bins[0]
center = bins[np.argmax(all_hist)]
print(center)
bins -= center
# bins = all_bins[0]
# bins -= 0.2

# plot total number of counts from each file
all_sum = np.sum(all_counts, axis=1)
plt.plot(file_numbers, all_sum,
         marker='o', color='cornflowerblue')
plt.xlabel('File Number')
plt.ylabel('Total Counts')
plt.title('Total Counts from Each File')
plt.tight_layout()
plt.show()

# plot frequencies
start_freqs = [freq[0] for freq in all_freqs]
end_freqs = [freq[1] for freq in all_freqs]
plt.plot(file_numbers, np.array(start_freqs)-target_freq,
         color='cornflowerblue', marker='o', label='Start Frequency')
plt.plot(file_numbers, np.array(end_freqs)-target_freq,
         color='coral', marker='o', label='End Frequency')
plt.xlabel('File Number')
plt.ylabel('Detuning (GHz) From Target')
plt.title('Start and End Frequencies')
# plt.ylim(194991.935 - 0.1, 194991.935 + 0.1)
plt.legend()
plt.tight_layout()
plt.show()

# plot summed histogram
# all_hist = np.sum(all_counts[START_FILE:END_FILE], axis=0)
plt.plot(bins, all_hist,
         color='coral')
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Summed Histogram')
plt.tight_layout()
plt.show()

plt.plot(bins, all_hist,
         color='coral')
plt.xlim(xlim_input)
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Input Coincidence')
plt.tight_layout()
plt.show()

plt.plot(bins, all_hist,
         color='coral')
plt.xlim(xlim_echo)
plt.ylim(0, 70)
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Echo Coincidence')
plt.tight_layout()
plt.show()

plt.plot(bins, all_hist,
         color='mediumpurple')
plt.xlim(xlim_echo_uncorr)
plt.ylim(0, 70)
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Uncorrelated Echo Coincidence')
plt.tight_layout()
plt.show()

# plot echo + uncorrelated
fig, ax = plt.subplots()

ax.plot(bins, all_hist, color='coral',
        label='Echo Coincidences')
ax.plot(bins+2, all_hist, color='mediumpurple', linestyle='--',
        label='Background')

ax.set_xlim(xlim_echo)
ax.set_ylim(0, 70)
ax.set_xlabel(r"Time ($\mathrm{\mu}$s)")
ax.set_ylabel("Counts")
ax.legend(frameon=False)
ax.set_title("Two-Photon Coincidence (Echo)")

fig.tight_layout()
fig.show()
