import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


FILE_PATH = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
             '/Unmounted_device_mk_3/2026_11_13/105mA_203mA/Correlation_2026-11-13_15-20-04.txt')

# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
PLOT_ALL_FILES = True
coincidence_xlim = (-25, 25)
color_coincidence = 'cornflowerblue'
color_car = 'coral'


data_df = pd.read_csv(FILE_PATH, sep='\t')

center_bin = np.argmax(data_df['Counts'])
print(f'Center bin: {center_bin}')
print(f'Center time: {data_df["Time(ps)"][center_bin] * 1e-3:.2f} ns')

time_series = data_df['Time(ps)'] * 1e-3  # convert to ns
time_series -= time_series[center_bin]
plt.plot(time_series, data_df['Counts'])
plt.xlabel('Time (ns)')
plt.ylabel('Counts')
plt.xlim(coincidence_xlim)
plt.tight_layout()
plt.show()