import matplotlib
matplotlib.use('QtAgg')

import copy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import random

# ---------------------------------------------------------------
# Задача трёх точечных масс — механика Ньютона
#
# Второй закон Ньютона для тела i:
#   m_i * a_i = sum_{j!=i} F_ij
#
# Закон всемирного тяготения:
#   F_ij = G * m_i * m_j / |r_ij|^2  (по направлению к j)
#
# Ускорение тела i:
#   a_i = sum_{j!=i} G * m_j * (r_j - r_i) / |r_j - r_i|^3
#
# Интегрирование — метод Velocity Verlet:
#   x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt^2
#   v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt
# ---------------------------------------------------------------

G  = 1.0
dt = 0.01


class Body:
    def __init__(self, mass, position, velocity, color, label=''):
        self.mass  = mass
        self.pos   = np.array(position, dtype=float)
        self.vel   = np.array(velocity, dtype=float)
        self.traj  = []
        self.color = color
        self.label = label


# --- Ляпунов ---
epsilon       = 1e-6
shadow_bodies = None
lyapunov_log  = []
lyapunov_active = False


def init_lyapunov(b_list):
    global shadow_bodies, lyapunov_log
    shadow_bodies = copy.deepcopy(b_list)
    shadow_bodies[0].pos += np.array([epsilon, 0.0])
    lyapunov_log = []


def update_lyapunov():
    global shadow_bodies
    if shadow_bodies is None:
        return
    update(shadow_bodies)
    delta = np.linalg.norm(bodies[0].pos - shadow_bodies[0].pos)
    if delta > 0:
        lyapunov_log.append(np.log(delta / epsilon))


# ---------------------------------------------------------------
# Пресеты
# ---------------------------------------------------------------

def generate_random_system(n_bodies=3, max_mass=5.0):
    colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'lime', 'pink']
    masses, positions, velocities = [], [], []

    for i in range(n_bodies):
        masses.append(random.uniform(1.0, max_mass))
        positions.append([random.uniform(-3, 3), random.uniform(-3, 3)])
        velocities.append([random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)])

    # Обнуляем суммарный импульс
    total_mass = sum(masses)
    vcm_x = sum(masses[i] * velocities[i][0] for i in range(n_bodies)) / total_mass
    vcm_y = sum(masses[i] * velocities[i][1] for i in range(n_bodies)) / total_mass
    for i in range(n_bodies):
        velocities[i][0] -= vcm_x
        velocities[i][1] -= vcm_y

    # Считаем энергии
    KE = sum(0.5 * masses[i] * (velocities[i][0]**2 + velocities[i][1]**2)
             for i in range(n_bodies))
    PE = 0.0
    for i in range(n_bodies):
        for j in range(i+1, n_bodies):
            r = np.linalg.norm(np.array(positions[i]) - np.array(positions[j])) + 0.001
            PE -= G * masses[i] * masses[j] / r

    # Если E > 0 — уменьшаем скорости, пока система не станет связанной
    if KE + PE > 0 and abs(PE) > 0:
        scale = np.sqrt(abs(PE) / (2 * KE) * 0.5)  # коэффициент сжатия скоростей
        for i in range(n_bodies):
            velocities[i][0] *= scale
            velocities[i][1] *= scale

    new_bodies = []
    for i in range(n_bodies):
        color = random.choice(colors)
        new_bodies.append(Body(masses[i], positions[i], velocities[i], color, f'M{i+1}'))
    return new_bodies


def two_body_preset():
    """
    Два тела на круговой орбите вокруг общего центра масс.
    Условие: центростремительное ускорение = гравитационное
    G*M/(2r)^2 = v^2/r  =>  v = sqrt(G*M/4r)
    """
    r = 3.0
    M = 1.0
    v = np.sqrt(G * M / (4 * r))

    return [
        Body(M, [ r, 0.0], [0.0,  v], 'red',  'M1'),
        Body(M, [-r, 0.0], [0.0, -v], 'blue', 'M2'),
    ]

def figure_eight_preset():
    """
    Периодическое решение Чувинера-Монтгомери (1993).
    Три равные массы гоняются друг за другом по траектории
    в форме восьмёрки. Единственное стабильное решение задачи трёх тел.
    """
    return [
        Body(1.0, [ 0.97000436, -0.24308753], [ 0.93240737/2,  0.86473146/2], 'red',   'M1'),
        Body(1.0, [-0.97000436,  0.24308753], [ 0.93240737/2,  0.86473146/2], 'blue',  'M2'),
        Body(1.0, [ 0.0,         0.0       ], [-0.93240737,   -0.86473146  ], 'green', 'M3'),
    ]


def lagrange_triangle_preset():
    """
    Конфигурация Лагранжа — равносторонний треугольник.
    Расстояние между телами: a
    Расстояние от центра до вершины: r = a / sqrt(3)
    Omega из силового баланса: G*M/a^2 = omega^2 * r
    => omega = sqrt(G * M / (a^2 * r)) = sqrt(G * M * sqrt(3) / a^3)
    """
    a     = 4.0
    M     = 1.0
    r     = a / np.sqrt(3)
    omega = np.sqrt(G * M * np.sqrt(3) / a**3)

    angles = [np.pi/2, np.pi/2 + 2*np.pi/3, np.pi/2 + 4*np.pi/3]
    colors = ['red', 'blue', 'green']
    result = []
    for i, angle in enumerate(angles):
        px =  r * np.cos(angle)
        py =  r * np.sin(angle)
        vx = -omega * r * np.sin(angle)
        vy =  omega * r * np.cos(angle)
        result.append(Body(M, [px, py], [vx, vy], colors[i], f'M{i+1}'))
    return result

# ---------------------------------------------------------------
# Физика
# ---------------------------------------------------------------

def get_accelerations_numpy(positions, masses):
    """
    Векторизованное вычисление ускорений через NumPy.
    Softening 0.001 предотвращает численный взрыв при сближениях.
    """
    pos = np.array(positions)
    m   = np.array(masses)

    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (n, n, 2)
    dist = np.linalg.norm(diff, axis=-1) + 0.001           # (n, n)
    np.fill_diagonal(dist, np.inf)

    acc = -G * (m[np.newaxis, :, np.newaxis] * diff) / dist[:, :, np.newaxis] ** 3
    return acc.sum(axis=1)  # (n, 2)


def update(b_list):
    """Velocity Verlet — симплектический интегратор второго порядка"""
    n = len(b_list)
    if n == 0:
        return

    positions = [b.pos.copy() for b in b_list]
    masses    = [b.mass for b in b_list]
    a_curr    = get_accelerations_numpy(positions, masses)

    for i, b in enumerate(b_list):
        b.pos += b.vel * dt + 0.5 * a_curr[i] * dt ** 2
        b.traj.append(b.pos.copy())
        if len(b.traj) > 500:
            b.traj.pop(0)

    new_positions = [b.pos.copy() for b in b_list]
    a_next = get_accelerations_numpy(new_positions, masses)

    for i, b in enumerate(b_list):
        b.vel += 0.5 * (a_curr[i] + a_next[i]) * dt


def auto_scale(axis, b_list, margin=1.4):
    if not b_list:
        return
    all_pos    = np.array([b.pos for b in b_list])
    xmin, ymin = all_pos.min(axis=0)
    xmax, ymax = all_pos.max(axis=0)
    cx, cy     = (xmin + xmax) / 2, (ymin + ymax) / 2
    max_range  = max(xmax - xmin, ymax - ymin) * margin / 2 + 3.0
    axis.set_xlim(cx - max_range, cx + max_range)
    axis.set_ylim(cy - max_range, cy + max_range)


# ---------------------------------------------------------------
# Графика
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
plt.subplots_adjust(bottom=0.18)
ax.set_aspect('equal')
ax.grid(True, linestyle=':', alpha=0.5)

points    = []
lines     = []
labels_tx = []
com_point, = ax.plot([], [], 'k+', ms=14, mew=2.5, zorder=10)


def sync_plot_objects():
    global points, lines, labels_tx
    for p in points:    p.remove()
    for l in lines:     l.remove()
    for t in labels_tx: t.remove()
    points.clear()
    lines.clear()
    labels_tx.clear()

    for b in bodies:
        ms = np.clip(np.sqrt(b.mass) * 3 + 3, 4, 20)
        p, = ax.plot([], [], 'o', color=b.color, ms=ms, zorder=5)
        l, = ax.plot([], [], '-', color=b.color, lw=1.2, alpha=0.5, zorder=3)
        t  = ax.text(0, 0, b.label, color=b.color, fontsize=8,
                     zorder=6, ha='left', va='bottom')
        points.append(p)
        lines.append(l)
        labels_tx.append(t)


def update_center_of_mass():
    total_m = sum(b.mass for b in bodies)
    cx = sum(b.mass * b.pos[0] for b in bodies) / total_m
    cy = sum(b.mass * b.pos[1] for b in bodies) / total_m
    com_point.set_data([cx], [cy])


# ---------------------------------------------------------------
# Виджеты — одна строка из пяти кнопок
# ---------------------------------------------------------------
ax_btn_restart  = plt.axes([0.03, 0.06, 0.17, 0.05])
ax_btn_two_body = plt.axes([0.22, 0.06, 0.17, 0.05])
ax_btn_figure8  = plt.axes([0.41, 0.06, 0.17, 0.05])
ax_btn_lagrange = plt.axes([0.60, 0.06, 0.17, 0.05])
ax_btn_lyapunov = plt.axes([0.79, 0.06, 0.18, 0.05])

btn_restart  = Button(ax_btn_restart,  'Restart')
btn_two_body = Button(ax_btn_two_body, '2 тела')
btn_figure8  = Button(ax_btn_figure8,  'Фигура-8')
btn_lagrange = Button(ax_btn_lagrange, 'Лагранж')
btn_lyapunov = Button(ax_btn_lyapunov, 'Ляпунов')

bodies = generate_random_system()
sync_plot_objects()


# ---------------------------------------------------------------
# Обработчики
# ---------------------------------------------------------------
def _reset_lyapunov():
    global lyapunov_active, shadow_bodies, lyapunov_log
    lyapunov_active = False
    shadow_bodies   = None
    lyapunov_log    = []


def reset(event):
    global bodies
    bodies = generate_random_system()
    _reset_lyapunov()
    sync_plot_objects()
    plt.suptitle('Задача трёх тел — случайная система')


def load_two_body(event):
    global bodies
    bodies = two_body_preset()
    _reset_lyapunov()
    sync_plot_objects()
    plt.suptitle('Два тела — стабильная круговая орбита')


def load_figure8(event):
    global bodies
    bodies = figure_eight_preset()
    _reset_lyapunov()
    sync_plot_objects()
    plt.suptitle('Фигура восьмёрки (Чувинер-Монтгомери, 1993)')


def load_lagrange(event):
    global bodies
    bodies = lagrange_triangle_preset()
    _reset_lyapunov()
    sync_plot_objects()
    plt.suptitle('Лагранж — равносторонний треугольник (1772)')


def toggle_lyapunov(event):
    global lyapunov_active
    lyapunov_active = not lyapunov_active
    if lyapunov_active:
        init_lyapunov(bodies)
        print('Ляпунов: включён')
    else:
        msg = f'{lyapunov_log[-1]:.3f}' if lyapunov_log else 'нет данных'
        print(f'Ляпунов: выключен. Последнее λ = {msg}')


btn_restart.on_clicked(reset)
btn_two_body.on_clicked(load_two_body)
btn_figure8.on_clicked(load_figure8)
btn_lagrange.on_clicked(load_lagrange)
btn_lyapunov.on_clicked(toggle_lyapunov)


# ---------------------------------------------------------------
# Анимация
# ---------------------------------------------------------------
def animate(frame):
    for _ in range(4):
        update(bodies)
        if lyapunov_active:
            update_lyapunov()

    auto_scale(ax, bodies)
    update_center_of_mass()

    for i, body in enumerate(bodies):
        if i < len(points):
            traj = np.array(body.traj)
            points[i].set_data([body.pos[0]], [body.pos[1]])
            if len(traj) > 1:
                lines[i].set_data(traj[:, 0], traj[:, 1])
            if body.label:
                labels_tx[i].set_position((body.pos[0], body.pos[1]))

    if lyapunov_active and lyapunov_log:
        ax.set_title(f'λ ≈ {lyapunov_log[-1]:.3f}', fontsize=10)
    else:
        ax.set_title('')

    return points + lines + [com_point] + labels_tx


ani = FuncAnimation(fig, animate, interval=20, blit=False)
plt.suptitle('Задача трёх тел')
plt.show()
