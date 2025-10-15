import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

# Initial angles for unit vectors in degrees
A_angle_init = 0
B_angle_init = 60
C_angle_init = 120

def unit_vector_from_angle(angle_deg):
    angle_rad = np.radians(angle_deg)
    return np.array([np.cos(angle_rad), np.sin(angle_rad)])

def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm != 0 else v

A_init = unit_vector_from_angle(A_angle_init)
B_init = unit_vector_from_angle(B_angle_init)
C_init = unit_vector_from_angle(C_angle_init)
ABC_init = normalize(normalize(A_init + B_init) + normalize(B_init + C_init) + normalize(C_init + A_init))

fig, ax = plt.subplots()
plt.subplots_adjust(left=0.1, bottom=0.35)
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_aspect('equal', adjustable='box')
ax.grid(True)

# Plot placeholders
quivers = {
    'A': ax.quiver(0, 0, *A_init, color='r', label='A', scale=1, scale_units='xy', angles='xy'),
    'B': ax.quiver(0, 0, *B_init, color='g', label='B', scale=1, scale_units='xy', angles='xy'),
    'C': ax.quiver(0, 0, *C_init, color='b', label='C', scale=1, scale_units='xy', angles='xy'),
    'AB': ax.quiver(0, 0, *normalize(A_init + B_init), color='m', label='AB', alpha=0.5, scale=1, scale_units='xy', angles='xy'),
    'BC': ax.quiver(0, 0, *normalize(B_init + C_init), color='c', label='BC', alpha=0.5, scale=1, scale_units='xy', angles='xy'),
    'CA': ax.quiver(0, 0, *normalize(C_init + A_init), color='y', label='CA', alpha=0.5, scale=1, scale_units='xy', angles='xy'),
    'ABC': ax.quiver(0, 0, *ABC_init, color='k', label='AB+BC+CA', alpha=0.05, scale=1, scale_units='xy', angles='xy')
}
ax.legend()

# Slider axes for angles
slider_axes = [
    plt.axes([0.1, 0.25 - i*0.05, 0.8, 0.03]) for i in range(3)
]

# Sliders for angles of A, B, C (in degrees)
sliders = [
    Slider(slider_axes[0], 'A_angle', 0, 360, valinit=A_angle_init),
    Slider(slider_axes[1], 'B_angle', 0, 360, valinit=B_angle_init),
    Slider(slider_axes[2], 'C_angle', 0, 360, valinit=C_angle_init)
]

def update(val):
    A = unit_vector_from_angle(sliders[0].val)
    B = unit_vector_from_angle(sliders[1].val)
    C = unit_vector_from_angle(sliders[2].val)
    AB = normalize(A + B)
    BC = normalize(B + C)
    CA = normalize(C + A)
    ABC = AB + BC + CA
    ABC_length = np.linalg.norm(ABC)

    quivers['A'].set_UVC(*A)
    quivers['B'].set_UVC(*B)
    quivers['C'].set_UVC(*C)
    quivers['AB'].set_UVC(*AB)
    quivers['BC'].set_UVC(*BC)
    quivers['CA'].set_UVC(*CA)
    quivers['ABC'].set_UVC(*ABC)

    # Display the length
    ax.set_title(f'AB + BC + CA length: {ABC_length:.3f}')

    fig.canvas.draw_idle()

for slider in sliders:
    slider.on_changed(update)

plt.show()
