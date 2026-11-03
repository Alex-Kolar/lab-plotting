import matplotlib.pyplot as plt
import numpy as np
import pickle


DATA_FILE = ('/Users/alexkolar/Desktop/Lab/lab-plotting/output_figs/ring_resonators'
             '/silicon_testing/positive_resist/mk_7/reflow_160C_hf_ox/res_data_2.bin')

# plotting params
bar_width = 0.8
color_q = 'cornflowerblue'
color_contrast = 'coral'
no_in_group = 3
group_spacing = 4


with open(DATA_FILE, "rb") as f:
    data = pickle.load(f)

devices = np.array(list(data['q'].keys()))

max_qs = []
contrasts = []
centers = []
for device in devices:
    try:
        max_q = np.max(data['q'][device])
        max_q_idx = np.argmax(data['q'][device])
        contrast = data['contrasts'][device][max_q_idx]
        center = data['centers'][device][max_q_idx]
    except ValueError:
        max_q = 0
        contrast = 0
    max_qs.append(max_q)
    contrasts.append(contrast)
    centers.append(center)

# extract intrinsic/extrinsic kappas for over, undercoupled
kappa_low = []
kappa_high = []

for device, q, contrast, center in zip(devices, max_qs, contrasts, centers):
    reflection = 1 - contrast
    kappa = center / q  # unit: MHz

    kappa_low.append((kappa / 2) * (1 - np.sqrt(reflection)))
    kappa_high.append((kappa / 2) * (1 + np.sqrt(reflection)))


# plotting of q and contrast
fig, axs = plt.subplots(2, 1)

# create bar points
device_no_in_group = devices % no_in_group
group_no = devices // no_in_group
bar_locations = device_no_in_group + (group_no * group_spacing)

axs[0].bar(bar_locations, max_qs,
           width=bar_width, color=color_q, edgecolor='k')
axs[1].bar(bar_locations, contrasts,
           width=bar_width, color=color_contrast, edgecolor='k')
axs[-1].set_xlabel("Device Number")
axs[0].set_ylabel("Q Factor")
axs[1].set_ylabel("Contrast")
axs[0].set_xticks(bar_locations, devices)
axs[1].set_xticks(bar_locations, devices)

fig.tight_layout()
fig.show()

print(kappa_high)
print(kappa_low)
print(np.array(centers)/np.array(kappa_high))

# # plotting of kappas
# fig, axs = plt.subplots(2, 1)
#
# # create bar points
# device_no_in_group = devices % no_in_group
# group_no = devices // no_in_group
# bar_locations = device_no_in_group + (group_no * group_spacing)
#
# axs[0].bar(bar_locations, max_qs,
#            width=bar_width, color=color_q, edgecolor='k')
# axs[1].bar(bar_locations, contrasts,
#            width=bar_width, color=color_contrast, edgecolor='k')
# axs[-1].set_xlabel("Device Number")
# axs[0].set_ylabel("Q Factor")
# axs[1].set_ylabel("Contrast")
# axs[0].set_xticks(bar_locations, devices)
# axs[1].set_xticks(bar_locations, devices)
#
# fig.tight_layout()
# fig.show()
