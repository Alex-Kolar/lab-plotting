import glob
import os
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from lmfit import Model

from ring_resonators.cavity_fit.cavity_metrics import g_2_exp_bg


DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Silicon_test_devices/positive_resist/mk_3/200_dose/2026_08_04/pair_generation')
SINGLES_DATA_FILE = 'device_08_15mW_singles.txt'
SINGLES_OFFRES_FILE = 'device_08_15mW_singles_offres.txt'
SINGLES_COINC_REF_FILE = 'device_08_15mW.txt'
integration_time = 120  # units: s

# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 10})
color = 'cornflowerblue'
color_area = 'mediumpurple'
color_coincidence = 'coral'
x_range = 10
PLOT_ALL_COINCIDENCE = False  # plot all fitted coincidence curves

# power parameters from experiment
input_power = 480  # unit: uW (measured at 15 mW nominal power)
output_power = 4.5  # unit: uW
total_efficiency = output_power / input_power
efficiency_input = np.sqrt(total_efficiency)
efficiency_output = efficiency_input
efficiency_pairs = efficiency_output ** 2
print('Total efficiency: ', total_efficiency, ' (output/input)')
print('Input efficiency: ', efficiency_input)

# map of nominal newport power to power measured after beamsplitter
meas_power_bs = {2: 0.799,
                 5: 2.900,
                 10: 6.38,
                 15: 9.67}
bs_ratio = input_power / meas_power_bs[15]

# coincidence_params
num_bins = 40  # 100 ps bins
num_bins_exclude_bg = 200


# fitting function versus power
def quadratic(x, a):
    return a * (x ** 2)


# gather data for singles
df_singles = pd.read_csv(os.path.join(DATA_DIR, SINGLES_DATA_FILE), sep='\t')
df_singles_offres = pd.read_csv(os.path.join(DATA_DIR, SINGLES_OFFRES_FILE), sep='\t')
singles_bin_size = df_singles['x(ps)'][1] - df_singles['x(ps)'][0]
singles_bin_size *= 1e-12  # convert to s
idx_to_include = len(df_singles) // 2
singles_signal = np.mean(df_singles['counts']) / singles_bin_size
singles_offres_signal = np.mean(df_singles_offres['counts'][idx_to_include:]) / singles_bin_size
singles_idler = np.mean(df_singles['counts.1']) / singles_bin_size
singles_offres_idler = np.mean(df_singles_offres['counts.1'][idx_to_include:]) / singles_bin_size

# estimate efficiency using singles
df_singles_ref = pd.read_csv(os.path.join(DATA_DIR, SINGLES_COINC_REF_FILE), sep='\t')
coincidences = df_singles_ref['Counts']
center_bin = np.argmax(coincidences)
idx_start = center_bin - num_bins // 2
idx_end = center_bin + num_bins // 2 + 1
counts = np.sum(coincidences[idx_start:idx_end])
counts_per_sec = counts / integration_time

signal_efficiency = counts_per_sec / (singles_idler - singles_offres_idler)
print('Signal efficiency: ', signal_efficiency)
idler_efficiency = counts_per_sec / (singles_signal - singles_offres_signal)
print('Idler efficiency: ', idler_efficiency)

# gather data for coincidences
coincidence_files = sorted(glob.glob('device_08_*mW.txt', root_dir=DATA_DIR))
dfs_coinc = []  # store all dataframes
powers = []  # store all pump powers
all_counts = []  # store all coincidence counts
all_counts_no_bg = []
car = []

# set up model for fitting
model = Model(g_2_exp_bg)

for filename in coincidence_files:
    file_str = os.path.splitext(filename)[0]
    file_path = os.path.join(DATA_DIR, filename)

    # get metadata from file
    file_info = file_str.split('_')  # device, XX, XXmW
    nominal_power = float(file_info[2][:2])
    actual_power = nominal_power * bs_ratio
    power_on_chip = actual_power * efficiency_input
    powers.append(power_on_chip)

    # read coincidence data
    df = pd.read_csv(file_path, sep='\t')
    dfs_coinc.append(df)
    time = df['Time(ps)'] * 1e-3  # convert to ns
    coincidences = df['Counts']
    bin_width = time[1] - time[0]

    # extract coincidences and CAR
    center_bin = np.argmax(coincidences)
    center_time = time[center_bin]
    idx_start = center_bin - num_bins // 2
    idx_end = center_bin + num_bins // 2 + 1
    idx_bg_exclude_start = center_bin - num_bins_exclude_bg // 2
    idx_bg_exclude_end = center_bin + num_bins_exclude_bg // 2 + 1

    counts = np.sum(coincidences[idx_start:idx_end])
    all_counts.append(counts)

    num_bg_bins = len(coincidences) - num_bins_exclude_bg
    bg = np.sum(coincidences[:idx_bg_exclude_start]) + np.sum(coincidences[idx_bg_exclude_end:])
    bg /= num_bg_bins  # per bin
    bg *= num_bins  # over coincidence window
    car.append((counts - bg) / bg)
    all_counts_no_bg.append(counts - bg)

    # plot data for coincidences
    if PLOT_ALL_COINCIDENCE:
        fig, ax = plt.subplots(dpi=400)

        plt.bar(time, coincidences, color=color_coincidence, width=bin_width,
                label='Data')

        plt.title(rf'Coincidences with {power_on_chip:.0f} $\mathrm{{\mu}}$W Pump Power On-Chip')
        # plt.title('Two-Photon Coincidence')
        plt.xlabel('Time (ns)')
        plt.ylabel('Coincidences')
        plt.legend()

        # x_start = res.params['x0'].value - (x_range / 2)
        # x_end = res.params['x0'].value + (x_range / 2)
        # plt.xlim((x_start, x_end))
        plt.xlim((center_time-(x_range/2), center_time+(x_range/2)))

        plt.tight_layout()
        plt.show()

print(all_counts)
print(car)

# fit areas versus pump power
model = Model(quadratic)
res_area = model.fit(all_counts, x=powers, a=2)
print(res_area.fit_report())

# calculate pair rate
pair_rate_1mW = res_area.params['a'].value * 1e6  # convert from uW^2 to mW^2
pair_rate_1mW /= integration_time
print('Observed pair rate (s^-1 mW^-2):', pair_rate_1mW)
# pair_rate_device_1mW = pair_rate_1mW / (signal_efficiency * idler_efficiency)
# print('Device pair rate (s^-1 mW^-2):', pair_rate_device_1mW)


# plot of counts versus pump power
powers_for_fit = np.linspace(min(powers), max(powers), 100)
plt.errorbar(powers, all_counts,
             color='cornflowerblue', ls='', marker='o', capsize=3,
             label='Fitted Data')
plt.plot(powers_for_fit, quadratic(powers_for_fit, **res_area.best_values),
         color='k', ls='--',
         label='Fitted Trend')

plt.title('Coincidences versus Pump Power')
plt.xlabel(r'On-Chip Pump Power ($\mathrm{\mu}$W)')
plt.ylabel('Observed Coincidence Counts')
# plt.xscale('log')
# plt.yscale('log')
plt.legend()

plt.tight_layout()
plt.show()
