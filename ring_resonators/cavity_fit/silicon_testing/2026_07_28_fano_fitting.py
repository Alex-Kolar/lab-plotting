import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from lmfit.models import BreitWignerModel, ConstantModel


DATA = ('/Users/alexkolar/Library/CloudStorage/Box-Box/Zhonglab/Lab data/Ring Resonators'
        '/Silicon_test_devices/positive_resist/mk_2/07282026/SDS00001.csv')
TITLE = 'Cavity Resonance'
START_FREQ = 195404.604
END_FREQ = 195408.726

# plotting params
mpl.rcParams.update({'font.sans-serif': 'Helvetica',
                     'font.size': 12})
# xlim = (-4, 4)
color = 'cornflowerblue'

# fitting params
# fit_range = (13000, 17000)
# fit_range = (0, 4)


df = pd.read_csv(DATA, header=10, skiprows=[11])

ramp = df['CH1'].astype(float).to_numpy()
transmission = df['CH2'].astype(float).to_numpy()

plt.plot(transmission)
plt.show()

id_min = np.argmin(ramp)
id_max = np.argmax(ramp)
ramp = ramp[id_min:id_max]
transmission = transmission[id_min:id_max]

# convert time to frequency
freq = np.linspace(0, (END_FREQ - START_FREQ), id_max-id_min)  # unit: GHz

# fitting
# idx_to_fit = np.where(np.logical_and(freq >= fit_range[0],
#                                      freq <= fit_range[1]))
# idx_to_fit = idx_to_fit[0]
model = ConstantModel() + BreitWignerModel()
out = model.fit(transmission, x=freq,
                center=2, amplitude=0.2, q=0,
                c=0.1, sigma=0.4)
print(out.fit_report())

# print out relevant information
kappa = out.params['sigma'].value  # unit: MHz
print("kappa:", kappa, "GHz")
freq_light = START_FREQ + out.params['center'].value
print("Cavity freq:", freq_light, "GHz")
q = freq_light / kappa
print("Q:", q)
amplitude = out.params['amplitude'].value
constant = out.params['c'].value
contrast = amplitude / (amplitude + constant)
print("Contrast:", contrast)
print("Reflection:", 1-contrast)


freq = freq - out.params['center'].value
plt.plot(freq, transmission, color=color, label="Transmission")
plt.plot(freq, out.best_fit, '--k', label="Fit")
# plt.plot(freq, out.init_fit, '--r', label="Initial")
# plt.xlim(xlim)
plt.legend()
plt.title(TITLE)
plt.xlabel("Detuning (GHz)")
plt.ylabel("Transmission (A.U.)")

plt.tight_layout()
plt.show()
