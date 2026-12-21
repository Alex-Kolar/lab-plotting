import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lmfit import Model


# data params
DATA_DIR = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
            '/Unmounted_device_mk_3/2026_12_18/interference_no_afc')
measured_dT = 15.2e-9  # unit: s
freq_diff = -600e6  # unit: Hz
ref_voltage = 6

# plotting params
plot_init_guess = False


# model functions
def phase_lock(V, A, B):
    """Returns lock phase given voltage V

    The voltage is assumed to be
        V = A + B*cos(phi_L)
    where phi_L is the interferometer phase of the locking frequency.

    Args:
        V (np.ndarray): voltage array
        A: fit parameter
        B: fit parameter
    """
    return np.arccos(np.clip((V - A) / B, -1, 1))


def coincidence_model(x, a, b, A, B, d):
    return b + a * np.cos(2*phase_lock(x, A, B) + d)


"""
Data functions
"""


def load_data_voltages(data_dir):
    files = glob.glob(os.path.join(data_dir, '*.txt'))
    dfs = []
    voltages = []
    for file in files:
        dfs.append(pd.read_csv(file, sep='\t'))

        m = re.search(r"_(\d+)_(\d+)_V", os.path.basename(file))
        voltages.append(float(f"{m.group(1)}.{m.group(2)}"))

    voltages, dfs = zip(*sorted(zip(voltages, dfs)))  # sort by voltage
    voltages = np.array(voltages)
    return dfs, voltages


def interference_bins(df_constructive, num_bins=6):
    time = df_constructive['Time(ps)']
    time *= 1e-3  # convert to ns

    center_bin = np.argmax(df_constructive['Counts'])
    idx_start = center_bin - num_bins // 2
    idx_end = center_bin + num_bins // 2 + 1

    return idx_start, idx_end


if __name__ == "__main__":
    delta = 2 * freq_diff * measured_dT  # unit: rotations
    delta = delta - np.floor(delta)  # modulo
    delta *= 2 * np.pi  # unit: radians

    data_dfs, voltages = load_data_voltages(DATA_DIR)

    # get count data
    ref_df = data_dfs[np.argmin(np.abs(voltages - ref_voltage))]
    idx_start, idx_end = interference_bins(ref_df)
    counts = [np.sum(df['Counts'][idx_start:idx_end]) for df in data_dfs]

    # fit model
    model = Model(coincidence_model)
    params = model.make_params()
    params.add('a', value=300)
    params.add('b', value=300)
    params.add('A', value=3.5)
    params.add('B', value=4)
    params.add('d', value=delta, vary=False)
    res = model.fit(counts, x=voltages, params=params)
    print(res.fit_report())

    fit_plot_min_x = res.params['A'].value - res.params['B'].value
    fit_plot_max_x = res.params['A'].value + res.params['B'].value
    fit_x = np.linspace(fit_plot_min_x, fit_plot_max_x, 1000)
    fit_y = res.eval(x=fit_x, **res.best_values)

    init_min_x = params['A'].value - params['B'].value
    init_max_x = params['A'].value + params['B'].value
    init_x = np.linspace(init_min_x, init_max_x, 1000)
    init_y = res.eval(x=init_x, **res.init_values)

    plt.plot(voltages, counts,
             ls='', marker='o', color='cornflowerblue',
             label='Data')
    if plot_init_guess:
        plt.plot(init_x, init_y,
                 ls='--', color='r',
                 label='Initial Fit')
    plt.plot(fit_x, fit_y,
             ls='--', color='k',
             label='Fit')
    plt.xlabel('Reference Photodiode Voltage (V)')
    plt.ylabel('Coincidence Counts')
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.show()

    fit_a = res.params['a'].value
    fit_a_err = res.params['a'].stderr
    fit_b = res.params['b'].value
    fit_b_err = res.params['b'].stderr
    visibility = fit_a / fit_b
    visibility_err = visibility * np.sqrt((fit_a_err / fit_a)**2 + (fit_b_err / fit_b)**2)
    print(f'Fitted visibility: {visibility:.2f} +/- {visibility_err:.2f}')

    meas_max_counts = np.max(counts)
    meas_min_counts = np.min(counts)
    meas_visibility = (meas_max_counts - meas_min_counts) / (meas_max_counts + meas_min_counts)
    print(f'Measured visibility: {meas_visibility:.2f}')
