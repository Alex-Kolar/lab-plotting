import glob
import os
import numpy as np
import matplotlib as mpl
import matplotlib.ticker as tck
import matplotlib.pyplot as plt
from lmfit.models import SineModel, ConstantModel


DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Mounted_device_mk_5/10mK/2026_03_30/afc_longterm')

# experiment params
visibility = 0.378
visibility_err = 0.031

# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
PLOT_ALL_FILES = False
PLOT_COUNTS = False  # plot total counts from each file
PLOT_FREQS = False  # plot frequencies from each file
xlim_input = (-0.05, 0.05)
xlim_echo = (0.95, 1.05)
echo_bg_region = (0.96, 1.04)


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

# get data from first file
bins = all_bins[0]
center = bins[np.argmax(all_counts[0])]
# print(center)
bins -= center
# bins = all_bins[0]
# bins -= 0.2

# calculate g(2)
all_hist = np.sum(all_counts, axis=0)
idx_echo = np.where(np.logical_and(bins >= echo_bg_region[0], bins <= echo_bg_region[1]))[0]
print('echo idx:', idx_echo)
idx_uncorr_echo = np.where(np.logical_and(bins >= echo_bg_region[0] - 2, bins <= echo_bg_region[1] - 2))[0]
print('uncorrelated echo idx:', idx_uncorr_echo)

bg = np.mean(all_hist[idx_uncorr_echo])
bg_err = np.std(all_hist[idx_uncorr_echo])
max_echo = np.max(all_hist[idx_echo])
g2 = max_echo / bg
g2_err = g2 * (bg_err / bg)
print(f'Background: {bg:.3f} +/- {bg_err:.3f}')
print(f'Max Echo: {max_echo:.3f}')
print(f'g(2) = {g2:.3f} +/- {g2_err:.3f}')

# calculate witness
witness = 1/(g2 + 2) - (visibility/2)
witness_err_g2 = (g2_err / g2) / (g2 + 2)
witness_err = np.sqrt(witness_err_g2**2 + visibility_err**2)
print(f'Witness: {witness:.3f} +/- {witness_err:.3f}')


# plot total number of counts from each file
if PLOT_COUNTS:
    all_sum = np.sum(all_counts, axis=1)
    plt.plot(file_numbers, all_sum,
             marker='o', color='cornflowerblue')
    plt.xlabel('File Number')
    plt.ylabel('Total Counts')
    plt.title('Total Counts from Each File')
    plt.tight_layout()
    plt.show()

# plot frequencies
if PLOT_FREQS:
    start_freqs = [freq[0] for freq in all_freqs]
    end_freqs = [freq[1] for freq in all_freqs]
    plt.plot(file_numbers, start_freqs,
             color='cornflowerblue', marker='o', label='Start Frequency')
    plt.plot(file_numbers, end_freqs,
             color='coral', marker='o', label='End Frequency')
    plt.xlabel('File Number')
    plt.ylabel('Frequency (GHz)')
    plt.title('Start and End Frequencies')
    plt.ylim(194991.935 - 0.1, 194991.935 + 0.1)
    plt.legend()
    plt.tight_layout()
    plt.show()

# plot summed histogram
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
plt.title('Reflected Input')
plt.tight_layout()
plt.show()

plt.plot(bins, all_hist,
         color='coral')
plt.axvline(x=bins[idx_echo[0]])
plt.axvline(x=bins[idx_echo[-1]])
plt.xlim(xlim_echo)
plt.ylim(0, 800)
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Echo')
plt.tight_layout()
plt.show()

plt.plot(bins, all_hist,
         color='coral')
plt.axvline(x=bins[idx_uncorr_echo[0]])
plt.axvline(x=bins[idx_uncorr_echo[-1]])
plt.xlim(xlim_echo[0]-2, xlim_echo[1]-2)
plt.ylim(0, 800)
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('Counts')
plt.title('Non-Correlated Echo')
plt.tight_layout()
plt.show()

g2_counts = all_hist[idx_echo] / all_hist[idx_uncorr_echo]
plt.plot(bins[idx_echo], g2_counts,
         color='cornflowerblue')
plt.xlabel(r'Time ($\mathrm{\mu}$s)')
plt.ylabel('g(2)')
plt.title('g(2) Correlation')
plt.tight_layout()
plt.show()
