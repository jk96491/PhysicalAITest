"""Factory environment around the robot work cell.

Coordinate convention: the work-table top is z = 0 (the robot base and all task
coordinates live there); the factory floor is at FLOOR_Z below it. Everything
except the table top and the outfeed tote is visual-only (contype=0) so that it
never disturbs the physics of the task.
"""
import mujoco
import numpy as np

FLOOR_Z = -0.76
G = mujoco.mjtGeom


def euler_quat(euler):
    """xyz Euler angles (rad) -> MuJoCo quaternion."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.asarray(euler, float), "xyz")
    return q.tolist()


def _tex_mat(spec, name, builtin, rgb1, rgb2, repeat, mark=None, markrgb=None, reflect=0.0,
             w=256, h=256):
    kw = dict(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=builtin,
              rgb1=rgb1, rgb2=rgb2, width=w, height=h)
    if mark is not None:
        kw.update(mark=mark, markrgb=markrgb)
    spec.add_texture(**kw)
    mat = spec.add_material(name=name, texrepeat=repeat, texuniform=True, reflectance=reflect)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"tex_{name}"


class _Builder:
    def __init__(self, spec):
        self.spec = spec
        self.wb = spec.worldbody
        self.n = 0

    def box(self, pos, half, rgba=None, material=None, collide=False, name=None, euler=None,
            emission=None):
        return self._geom(G.mjGEOM_BOX, pos, half, rgba, material, collide, name, euler)

    def cyl(self, pos, radius, half_len, rgba, collide=False, euler=None, name=None):
        return self._geom(G.mjGEOM_CYLINDER, pos, [radius, half_len, 0], rgba, None, collide,
                          name, euler)

    def _geom(self, gtype, pos, size, rgba, material, collide, name, euler):
        self.n += 1
        kw = dict(name=name or f"deco{self.n}", type=gtype, pos=list(pos), size=list(size))
        if material:
            kw["material"] = material
        if rgba is not None:
            kw["rgba"] = list(rgba)
        if not collide:
            kw.update(contype=0, conaffinity=0)
        g = self.wb.add_geom(**kw)
        if euler is not None:
            g.quat = euler_quat(euler)
        return g


def add_factory(spec: mujoco.MjSpec, floor_z: float = FLOOR_Z, cell: bool = True) -> None:
    """Building shell + decor. cell=True adds the v1 fixed-arm work cell."""
    FLOOR_Z = floor_z  # noqa: N806 (local override of the module default)
    _tex_mat(spec, "concrete", mujoco.mjtBuiltin.mjBUILTIN_CHECKER, [0.46, 0.47, 0.48],
             [0.42, 0.43, 0.44], [0.5, 0.5], mujoco.mjtMark.mjMARK_EDGE, [0.36, 0.37, 0.38],
             reflect=0.05)
    _tex_mat(spec, "steel_top", mujoco.mjtBuiltin.mjBUILTIN_FLAT, [0.62, 0.64, 0.66],
             [0.62, 0.64, 0.66], [1, 1], mujoco.mjtMark.mjMARK_RANDOM, [0.7, 0.72, 0.74],
             reflect=0.15)
    _tex_mat(spec, "wall", mujoco.mjtBuiltin.mjBUILTIN_CHECKER, [0.80, 0.81, 0.80],
             [0.77, 0.78, 0.77], [0.25, 0.5], mujoco.mjtMark.mjMARK_EDGE, [0.7, 0.7, 0.7])
    _tex_mat(spec, "belt", mujoco.mjtBuiltin.mjBUILTIN_CHECKER, [0.10, 0.10, 0.11],
             [0.14, 0.14, 0.15], [20, 1])

    b = _Builder(spec)
    YELLOW = [0.96, 0.78, 0.05, 1]
    BLACK = [0.08, 0.08, 0.08, 1]
    STEEL = [0.55, 0.57, 0.60, 1]
    DARK = [0.20, 0.22, 0.25, 1]
    ORANGE = [0.93, 0.42, 0.08, 1]
    CARDBOARD = [0.70, 0.52, 0.32, 1]
    WOOD = [0.62, 0.48, 0.30, 1]

    # ---------------------------------------------------------- building shell
    b.wb.add_geom(name="factory_floor", type=G.mjGEOM_PLANE, pos=[0, 0, FLOOR_Z],
                  size=[12, 12, 0.1], material="concrete")
    H = 6.0
    for pos, half in [([-6.0, 0, FLOOR_Z + H / 2], [0.15, 8, H / 2]),
                      ([9.0, 0, FLOOR_Z + H / 2], [0.15, 8, H / 2]),
                      ([1.5, -8.0, FLOOR_Z + H / 2], [7.5, 0.15, H / 2]),
                      ([1.5, 8.0, FLOOR_Z + H / 2], [7.5, 0.15, H / 2])]:
        b.box(pos, half, material="wall")
    # dark wainscot band at the bottom of the walls
    for pos, half in [([-5.84, 0, FLOOR_Z + 0.6], [0.01, 8, 0.6]),
                      ([1.5, -7.84, FLOOR_Z + 0.6], [7.5, 0.01, 0.6]),
                      ([1.5, 7.84, FLOOR_Z + 0.6], [7.5, 0.01, 0.6])]:
        b.box(pos, half, rgba=[0.25, 0.32, 0.40, 1])
    # steel I-beam columns + roof trusses
    for x in (-3.0, 1.5, 6.0):
        for y in (-4.5, 4.5):
            zc = FLOOR_Z + H / 2
            b.box([x, y, zc], [0.12, 0.012, H / 2], rgba=[0.15, 0.30, 0.55, 1])
            b.box([x, y - 0.11, zc], [0.12, 0.012, H / 2], rgba=[0.15, 0.30, 0.55, 1])
            b.box([x, y - 0.055, zc], [0.01, 0.055, H / 2], rgba=[0.15, 0.30, 0.55, 1])
            b.box([x, y - 0.055, FLOOR_Z + 1.0], [0.16, 0.08, 0.004], rgba=YELLOW)
        b.box([x, 0, FLOOR_Z + H - 0.2], [0.08, 7.9, 0.18], rgba=[0.15, 0.30, 0.55, 1])
    # high-bay lamps (emissive) + matching light sources
    for x in (-1.5, 1.5, 4.5):
        for y in (-2.5, 0.0, 2.5):
            b.box([x, y, FLOOR_Z + H - 0.9], [0.35, 0.12, 0.03], rgba=[1, 1, 0.95, 1])
            b.box([x, y, FLOOR_Z + H - 0.86], [0.37, 0.14, 0.015], rgba=DARK)
    b.wb.add_light(name="bay_light_1", pos=[0.4, -1.0, 3.5], dir=[0, 0.25, -1],
                   diffuse=[0.45, 0.45, 0.42], cutoff=70, exponent=5, castshadow=True)
    b.wb.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                   dir=[-0.3, 0.4, -1], diffuse=[0.35, 0.35, 0.33], castshadow=False)

    if cell:
        # ------------------------------------------------------------- work table
        # Top surface at z = 0 (collidable) - the robot and the boxes stand on it.
        b.box([0.30, -0.05, -0.02], [0.55, 0.62, 0.02], material="steel_top", collide=True,
              name="table_top")
        b.box([0.30, -0.05, -0.045], [0.56, 0.63, 0.005], rgba=DARK)  # frame lip
        for x in (-0.22, 0.82):
            for y in (-0.64, 0.54):
                b.box([x, y, (FLOOR_Z - 0.05) / 2], [0.03, 0.03, (-0.05 - FLOOR_Z) / 2], rgba=STEEL)
        b.box([0.30, -0.05, FLOOR_Z + 0.18], [0.50, 0.58, 0.01], rgba=DARK)   # lower shelf
        b.cyl([0.0, 0.0, 0.004], 0.11, 0.004, rgba=[0.12, 0.12, 0.13, 1])     # robot base plate
        # hazard tape on the table edge
        for i in range(14):
            x0 = -0.25 + i * 0.08
            b.box([x0 + 0.02, 0.56, 0.0006], [0.02, 0.008, 0.0006], rgba=YELLOW if i % 2 else BLACK)

        # ---------------------------------------------- outfeed tote (collidable)
        tote = dict(cx=0.50, cy=-0.37, hx=0.18, hy=0.13, h=0.035, t=0.006)
        TOTE = [0.12, 0.35, 0.65, 1]
        b.box([tote["cx"], tote["cy"], 0.002], [tote["hx"], tote["hy"], 0.002], rgba=TOTE,
              collide=True, name="tote_floor")
        for sx in (-1, 1):
            b.box([tote["cx"] + sx * tote["hx"], tote["cy"], tote["h"] / 2],
                  [tote["t"], tote["hy"], tote["h"] / 2], rgba=TOTE, collide=True)
        for sy in (-1, 1):
            b.box([tote["cx"], tote["cy"] + sy * tote["hy"], tote["h"] / 2],
                  [tote["hx"], tote["t"], tote["h"] / 2], rgba=TOTE, collide=True)

        # ------------------------------------------------------- infeed conveyor
        cy, ztop, x0, x1 = 0.88, -0.02, -2.2, 2.6
        xc, hx = (x0 + x1) / 2, (x1 - x0) / 2
        b.box([xc, cy, ztop - 0.01], [hx, 0.17, 0.01], material="belt")
        for sy in (-1, 1):
            b.box([xc, cy + sy * 0.19, ztop + 0.01], [hx, 0.02, 0.04], rgba=STEEL)
        for x in np.arange(x0 + 0.3, x1, 0.9):
            for sy in (-1, 1):
                b.box([x, cy + sy * 0.15, (FLOOR_Z + ztop - 0.05) / 2],
                      [0.025, 0.025, (ztop - 0.05 - FLOOR_Z) / 2], rgba=STEEL)
        for x in (x0, x1):
            b.cyl([x, cy, ztop - 0.04], 0.045, 0.18, rgba=DARK, euler=[np.pi / 2, 0, 0])
        b.box([x0 - 0.15, cy - 0.30, ztop - 0.12], [0.12, 0.08, 0.10], rgba=[0.2, 0.45, 0.75, 1])  # motor
        for x, s in [(-1.6, 0.09), (-0.9, 0.07), (1.3, 0.08), (2.1, 0.1)]:
            b.box([x, cy + 0.02, ztop + s], [s * 1.2, s, s], rgba=CARDBOARD)
            b.box([x, cy + 0.02, ztop + 2 * s + 0.001], [s * 1.21, 0.012, 0.0008], rgba=[0.85, 0.75, 0.55, 1])

        # ------------------------------------------- overhead camera gantry (C1)
        gx = 0.50
        for y in (-0.98, 1.20):
            b.box([gx, y, (FLOOR_Z + 1.40) / 2], [0.04, 0.04, (1.40 - FLOOR_Z) / 2], rgba=STEEL)
        b.box([gx, 0.11, 1.42], [0.04, 1.13, 0.04], rgba=STEEL)
        b.box([gx, 0.08, 1.33], [0.012, 0.012, 0.05], rgba=DARK)
        b.box([gx, 0.08, 1.27], [0.045, 0.02, 0.02], rgba=[0.1, 0.1, 0.1, 1])  # camera body

        # --------------------------------------------------- safety fence (cell)
        fx0, fx1, fy0, fy1 = -1.0, 1.7, -1.35, 1.35
        fh = 1.8
        PANEL = [0.35, 0.38, 0.40, 0.28]

        def fence_line(p0, p1, gaps=()):
            p0, p1 = np.array(p0, float), np.array(p1, float)
            L = np.linalg.norm(p1 - p0)
            d = (p1 - p0) / L
            n = max(1, int(np.ceil(L / 0.9)))
            for k in range(n + 1):
                p = p0 + d * L * k / n
                b.box([p[0], p[1], FLOOR_Z + fh / 2], [0.025, 0.025, fh / 2], rgba=YELLOW)
            for k in range(n):
                a, c = p0 + d * L * k / n, p0 + d * L * (k + 1) / n
                mid = (a + c) / 2
                if any(lo < mid[0 if abs(d[0]) > 0.5 else 1] < hi for lo, hi in gaps):
                    continue
                half_len = L / n / 2 - 0.03
                hs = [half_len, 0.004] if abs(d[0]) > 0.5 else [0.004, half_len]
                b.box([mid[0], mid[1], FLOOR_Z + 0.15 + (fh - 0.2) / 2], hs + [(fh - 0.2) / 2], rgba=PANEL)
                b.box([mid[0], mid[1], FLOOR_Z + fh - 0.02], hs[:2] + [0.02], rgba=YELLOW)

        fence_line([fx0, fy0], [fx1, fy0])
        fence_line([fx0, fy1], [fx1, fy1])
        fence_line([fx0, fy0], [fx0, fy1], gaps=[(0.6, 1.2)])          # conveyor passes through
        fence_line([fx1, fy0], [fx1, fy1], gaps=[(0.6, 1.2), (-0.9, -0.1)])  # conveyor + door
        # light curtains at the conveyor openings (red emitter strips)
        for x in (fx0, fx1):
            for y in (0.62, 1.14):
                b.box([x, y, FLOOR_Z + 0.9], [0.02, 0.02, 0.9], rgba=[0.15, 0.15, 0.15, 1])
                b.box([x, y, FLOOR_Z + 0.9], [0.022, 0.006, 0.85], rgba=[0.9, 0.1, 0.1, 1])
        # door frame at the operator side
        b.box([fx1, -0.5, FLOOR_Z + fh + 0.02], [0.03, 0.42, 0.03], rgba=YELLOW)

        # floor markings: hazard stripes around the fence, green walkways
        for (xa, xb, ya, yb) in [(fx0 - 0.15, fx1 + 0.15, fy0 - 0.12, fy0 - 0.12),
                                 (fx0 - 0.15, fx1 + 0.15, fy1 + 0.12, fy1 + 0.12)]:
            n = int((xb - xa) / 0.2)
            for i in range(n):
                b.box([xa + 0.1 + i * 0.2, ya, FLOOR_Z + 0.001], [0.1, 0.05, 0.001],
                      rgba=YELLOW if i % 2 else BLACK)
        for (xa, ya, yb) in [(fx0 - 0.12, fy0 - 0.12, fy1 + 0.12), (fx1 + 0.12, fy0 - 0.12, fy1 + 0.12)]:
            n = int((yb - ya) / 0.2)
            for i in range(n):
                b.box([xa, ya + 0.1 + i * 0.2, FLOOR_Z + 0.001], [0.05, 0.1, 0.001],
                      rgba=YELLOW if i % 2 else BLACK)
        for y in (-2.2, 2.2):
            b.box([1.5, y, FLOOR_Z + 0.001], [7.0, 0.04, 0.001], rgba=[0.15, 0.65, 0.3, 1])
        b.box([2.6, -0.5, FLOOR_Z + 0.001], [0.5, 0.42, 0.001], rgba=[0.9, 0.9, 0.9, 0.5])  # operator box

        # ---------------------------------------------- stack light & control box
        sx, sy = fx1, fy0
        b.cyl([sx, sy, FLOOR_Z + fh + 0.12], 0.012, 0.12, rgba=STEEL)
        for k, col in enumerate([[0.1, 0.9, 0.2, 1], [0.95, 0.75, 0.1, 0.6], [0.9, 0.1, 0.1, 0.6]]):
            b.cyl([sx, sy, FLOOR_Z + fh + 0.27 + k * 0.07], 0.035, 0.033, rgba=col)
        cab = [2.15, -1.05]
        b.box([cab[0], cab[1], FLOOR_Z + 0.9], [0.22, 0.30, 0.9], rgba=[0.80, 0.80, 0.78, 1])
        b.box([cab[0] - 0.225, cab[1], FLOOR_Z + 1.35], [0.004, 0.20, 0.13], rgba=[0.05, 0.25, 0.4, 1])
        b.box([cab[0] - 0.228, cab[1], FLOOR_Z + 1.35], [0.002, 0.18, 0.11], rgba=[0.2, 0.75, 0.9, 1])
        b.cyl([cab[0] - 0.235, cab[1] + 0.15, FLOOR_Z + 1.05], 0.03, 0.012, rgba=[0.9, 0.05, 0.05, 1],
              euler=[0, np.pi / 2, 0])
        b.box([cab[0] - 0.226, cab[1] + 0.15, FLOOR_Z + 1.05], [0.002, 0.045, 0.045], rgba=YELLOW)
        for k, col in enumerate([[0.1, 0.8, 0.2, 1], [0.95, 0.95, 0.95, 1], [0.1, 0.3, 0.9, 1]]):
            b.cyl([cab[0] - 0.232, cab[1] - 0.12 + k * 0.06, FLOOR_Z + 1.05], 0.014, 0.01, rgba=col,
                  euler=[0, np.pi / 2, 0])

    # ---------------------------------------------------- pallet rack (left)
    rx, ry0, ry1 = -4.6, -5.0, 3.0
    levels = [FLOOR_Z + 0.05, FLOOR_Z + 1.5, FLOOR_Z + 3.0]
    for y in np.arange(ry0, ry1 + 0.01, 2.0):
        for x in (rx - 0.5, rx + 0.5):
            b.box([x, y, FLOOR_Z + 2.1], [0.04, 0.04, 2.1], rgba=[0.15, 0.30, 0.55, 1])
    for z in levels[1:]:
        for x in (rx - 0.5, rx + 0.5):
            b.box([x, (ry0 + ry1) / 2, z], [0.03, (ry1 - ry0) / 2, 0.06], rgba=ORANGE)
    rng = np.random.default_rng(7)
    for z in levels:
        for y in np.arange(ry0 + 1.0, ry1, 2.0):
            _pallet(b, [rx, y, z + (0.06 if z > FLOOR_Z + 0.1 else 0)], WOOD)
            for j in range(rng.integers(2, 5)):
                s = rng.uniform(0.16, 0.25)
                px = rx + rng.uniform(-0.25, 0.25)
                py = y + rng.uniform(-0.5, 0.5)
                b.box([px, py, z + 0.2 + s], [s, s * 1.2, s], rgba=CARDBOARD)

    # ---------------------------------------------- pallets with shrink-wrap
    for (px, py) in [(-2.4, -3.2), (-1.2, -3.2), (3.8, 3.4)]:
        _pallet(b, [px, py, FLOOR_Z], WOOD)
        b.box([px, py, FLOOR_Z + 0.15 + 0.45], [0.55, 0.5, 0.45], rgba=[0.72, 0.56, 0.36, 1])
        b.box([px, py, FLOOR_Z + 0.15 + 0.45], [0.56, 0.51, 0.46], rgba=[0.9, 0.95, 1.0, 0.25])

    # ------------------------------------ neighbouring machine (CNC-like cell)
    mx, my = 4.6, -3.2
    b.box([mx, my, FLOOR_Z + 1.0], [1.0, 0.8, 1.0], rgba=[0.85, 0.86, 0.88, 1])
    b.box([mx - 1.002, my, FLOOR_Z + 1.15], [0.002, 0.45, 0.4], rgba=[0.3, 0.45, 0.55, 0.6])
    b.box([mx, my, FLOOR_Z + 2.02], [1.0, 0.8, 0.02], rgba=[0.15, 0.30, 0.55, 1])
    b.box([mx - 1.004, my + 0.62, FLOOR_Z + 1.4], [0.004, 0.12, 0.18], rgba=[0.05, 0.05, 0.08, 1])
    b.box([mx - 1.008, my + 0.62, FLOOR_Z + 1.42], [0.002, 0.10, 0.12], rgba=[0.3, 0.9, 0.5, 1])
    b.cyl([mx + 0.8, my - 0.6, FLOOR_Z + 2.25], 0.012, 0.22, rgba=STEEL)
    b.cyl([mx + 0.8, my - 0.6, FLOOR_Z + 2.5], 0.03, 0.03, rgba=[0.1, 0.9, 0.2, 1])

    if cell:
        # ------------------------------------------------ AGV parked at the wall
        ax, ay = 3.2, 1.9
        b.box([ax, ay, FLOOR_Z + 0.16], [0.6, 0.4, 0.13], rgba=[0.95, 0.65, 0.05, 1])
        b.box([ax, ay, FLOOR_Z + 0.30], [0.58, 0.38, 0.01], rgba=DARK)
        b.box([ax + 0.601, ay, FLOOR_Z + 0.17], [0.002, 0.25, 0.03], rgba=[0.1, 0.1, 0.1, 1])
        for sx_ in (-1, 1):
            for sy_ in (-1, 1):
                b.cyl([ax + sx_ * 0.42, ay + sy_ * 0.41, FLOOR_Z + 0.06], 0.06, 0.02, rgba=BLACK,
                      euler=[np.pi / 2, 0, 0])
        b.box([ax, ay, FLOOR_Z + 0.31 + 0.15], [0.3, 0.25, 0.15], rgba=CARDBOARD)

    # viewer defaults
    spec.visual.global_.azimuth = 140
    spec.visual.global_.elevation = -22
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.visual.quality.shadowsize = 4096
    if cell:
        spec.stat.center = [0.4, 0.0, 0.1]
        spec.stat.extent = 1.6


def _pallet(b, pos, wood):
    x, y, z = pos
    b.box([x, y, z + 0.13], [0.6, 0.5, 0.012], rgba=wood)
    for dy in (-0.42, 0.0, 0.42):
        b.box([x, y + dy, z + 0.06], [0.6, 0.05, 0.06], rgba=[wood[0] * 0.85, wood[1] * 0.85, wood[2] * 0.85, 1])
