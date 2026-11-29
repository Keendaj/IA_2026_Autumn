from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, sqrt
from pathlib import Path


GRID = 10**24
STEPS = 3
OUTPUT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        products = (self.lo * other.lo, self.lo * other.hi,
                    self.hi * other.lo, self.hi * other.hi)
        return Interval(min(products), max(products))

    @property
    def mid(self):
        return (self.lo + self.hi) / 2

    @property
    def width(self):
        return self.hi - self.lo

    def rounded_out(self):
        return Interval(Fraction(floor(self.lo * GRID), GRID),
                        Fraction(ceil(self.hi * GRID), GRID))


def point(value):
    exact = Fraction(value)
    return Interval(exact, exact)


def centered(x1, x2, r1="0.05", r2="0.05"):
    return tuple(Interval(Fraction(x) - Fraction(r), Fraction(x) + Fraction(r))
                 for x, r in ((x1, r1), (x2, r2)))


def jacobian(box, c):
    u, v = box
    return ((point(1), point(-2) * v),
            (point(2) * (u - point(c)), point(2) * v))


def residual(position, c):
    a, b = position
    return a - b**2, (a - c)**2 + b**2 - 1


def box_point(box, position):
    return tuple(getattr(interval, position) for interval in box)


def krawczyk(box, c, center=None, matrix_point=None):
    if center is None or matrix_point is None:
        midpoint = box_point(box, "mid")
        center = midpoint if center is None else center
        matrix_point = midpoint if matrix_point is None else matrix_point
    a, b = matrix_point
    j = jacobian(tuple(map(point, matrix_point)), c)
    det = 2 * b * (1 + 2 * (a - c))
    if det == 0:
        return None

    y = ((j[1][1].mid / det, -j[0][1].mid / det),
         (-j[1][0].mid / det, j[0][0].mid / det))
    f = residual(center, c)
    j = jacobian(box, c)
    matrix = tuple(
        tuple(point(int(i == k)) - point(y[i][0]) * j[0][k] - point(y[i][1]) * j[1][k]
              for k in range(2))
        for i in range(2)
    )
    delta = tuple(interval - point(m) for interval, m in zip(box, center))
    raw = tuple(
        (point(m - sum(yi * fi for yi, fi in zip(y[i], f)))
         + matrix[i][0] * delta[0] + matrix[i][1] * delta[1]).rounded_out()
        for i, m in enumerate(center)
    )
    ((m11, m12), (m21, m22)) = tuple(tuple(max(abs(entry.lo), abs(entry.hi)) for entry in row) for row in matrix)
    radius = (float(m11 + m22) + sqrt((m11 - m22)**2 + 4 * m12 * m21)) / 2
    contracts = m11 < 1 and m22 < 1 and (1 - m11) * (1 - m22) > m12 * m21
    return raw, radius, contracts


@dataclass(frozen=True)
class Step:
    raw: tuple[Interval, Interval]
    box: tuple[Interval, Interval] | None
    spectral_radius: float
    certified: bool
    center: tuple[Fraction, Fraction]
    matrix_point: tuple[Fraction, Fraction]


def iterate(initial, c, *, center_position="mid", matrix_position="mid"):
    box = initial
    steps = []
    for _ in range(STEPS):
        center = box_point(box, center_position)
        matrix_point = box_point(box, matrix_position)
        result = krawczyk(box, c, center, matrix_point)
        if result is None:
            break
        raw, spectral_radius, contracts = result
        certified = contracts and all(x.lo < k.lo <= k.hi < x.hi for x, k in zip(box, raw))
        clipped = tuple(Interval(max(x.lo, k.lo), min(x.hi, k.hi)) for x, k in zip(box, raw))
        box = clipped if all(i.lo <= i.hi for i in clipped) else None
        steps.append(Step(raw, box, spectral_radius, certified, center, matrix_point))
        if box is None:
            break
    return steps


def analytic_roots(c):
    for t in (float(c) - 0.5 - sqrt(5 - 4 * float(c)) / 2,
              float(c) - 0.5 + sqrt(5 - 4 * float(c)) / 2):
        if t > 0:
            yield t, sqrt(t)
            yield t, -sqrt(t)
        elif t == 0:
            yield 0.0, 0.0


CASES = {
    Fraction("0"): (("0.62", "0.79"),),
    Fraction("0.5"): (("0.87", "0.93"),),
    Fraction("1"): (("1", "1"),),
    Fraction("1.2"): (("0.48", "0.69"), ("0.92", "0.96")),
}


def experiments():
    for c, centers in CASES.items():
        for branch, (x1, x2) in enumerate(centers, 1):
            for sign in (1, -1):
                start = centered(x1, sign * Fraction(x2))
                yield c, f"{branch}{'+' if sign > 0 else '-'}", start, iterate(start, c)
    for c, name, start in (
        (Fraction(1), "касание, симметричный старт", centered("0", "0")),
        (Fraction(1), "касание, смещённый старт", centered("0", "0.03", "0.05", "0.04")),
        (Fraction("1.2"), "узкий старт", centered("0.48", "0.69", "0.02", "0.02")),
        (Fraction("1.2"), "вытянутый старт", centered("0.48", "0.69", "0.02", "0.08")),
        (Fraction("1.2"), "широкий старт", centered("0.48", "0.69", "0.02", "0.20")),
        (Fraction("1.2"), "середина между положительными корнями", centered("0.70", "0.82", "0.30", "0.20")),
        (Fraction("1.2"), "брус вне пересечений", centered("0.45", "0.64", "0.01", "0.01")),
    ):
        yield c, name, start, iterate(start, c)


POINT_POSITIONS = {"mid": "mid", "lo": "inf", "hi": "sup"}


def compare_estimates(runs):
    diagnostic_starts = {
        "касание, симметричный старт", "касание, смещённый старт", "вытянутый старт",
        "широкий старт", "середина между положительными корнями",
    }
    cases = [run for run in runs if run[1].endswith("+") or run[1] in diagnostic_starts]
    c = Fraction("1.2")
    start = centered("0.70", "0.69", "0.25", "0.03")
    cases.append((c, "один корень, вырожденная середина", start, iterate(start, c)))
    for c, label, start, baseline in cases:
        variants = {
            (center, matrix): (baseline if (center, matrix) == ("mid", "mid")
                               else iterate(start, c, center_position=center, matrix_position=matrix))
            for center in POINT_POSITIONS for matrix in POINT_POSITIONS
        }
        yield c, label, start, variants


def interval_text(interval, digits=12):
    scale = 10**digits
    lo, hi = floor(interval.lo * scale), ceil(interval.hi * scale)

    def decimal(n):
        magnitude = abs(n)
        return f"{'-' if n < 0 else ''}{magnitude // scale}.{magnitude % scale:0{digits}d}"

    return f"[{decimal(lo)}, {decimal(hi)}]"


def box_text(box, digits=12):
    return " × ".join(interval_text(i, digits) for i in box) if box is not None else "∅"


def format_results(runs, *, show_points=False):
    title = ("Сравнение центра разложения и точки оценки якобиана: середина, нижний и верхний углы"
             if show_points else "Лабораторная работа №5. Метод Кравчика")
    lines = [title, ""]
    if not show_points:
        lines.extend(["Основной расчёт: x̃ = mid X, Λ = (mid L)⁻¹, L = J(X).", ""])
    for c, label, start, steps in runs:
        lines.append(f"x_c = {float(c):g}, {label}")
        lines.append(f"  X⁽⁰⁾ = {box_text(start)}")
        previous = start
        for k, step in enumerate(steps, 1):
            if show_points:
                center = ", ".join(f"{float(x):.12g}" for x in step.center)
                matrix_point = ", ".join(f"{float(x):.12g}" for x in step.matrix_point)
                lines.append(f"  x̃^({k-1}) = ({center}), Λ^({k-1}) = J(({matrix_point}))⁻¹")
            lines.append(f"  𝒦(X^({k-1}), x̃^({k-1})) = {box_text(step.raw)}")
            lines.append(f"  X^({k}) = {box_text(step.box)}")
            uniqueness = "да" if step.certified else "—"
            lines.append(f"    ρ(|I − Λ^({k-1})L^({k-1})|) = {step.spectral_radius:.8f}, единственность подтверждена: {uniqueness}")
            lines.append("    wid 𝒦 / wid X предыдущего шага по координатам = "
                         + ", ".join(f"{float(a.width / b.width):.8g}" if b.width else "—"
                                     for a, b in zip(step.raw, previous)))
            if step.box is not None:
                widths = ", ".join(f"{float(i.width):.8g}" for i in step.box)
                lines.append(f"    wid X^({k}) = ({widths})")
                lines.append(f"    ‖wid X^({k})‖∞ = {float(max(i.width for i in step.box)):.8g}")
            previous = step.box
        if len(steps) < STEPS and previous is not None:
            determinant = "det J в выбранной точке" if show_points else "det J(mid X)"
            lines.append(f"  Старт следующего шага невозможен: {determinant} = 0.")
        lines.append("")
    return "\n".join(lines)


def plot_experiments(runs, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    blue, ink, grid = "#2a78d6", "#0b0b0b", "#e4e3df"
    box_styles = ("--", "-.", ":", "-")

    def curves(ax, c, center=None, radius=None):
        if center is None:
            theta = np.linspace(0, 2 * np.pi, 1000)
            y = np.linspace(-1.19, 1.19, 600)
        else:
            angle = np.arctan2(center[1], center[0] - c)
            theta = np.linspace(angle - 4 * radius, angle + 4 * radius, 401)
            y = np.linspace(center[1] - radius, center[1] + radius, 401)
        ax.plot(y**2, y, color=blue, lw=1.5, label="$f_1=0$")
        ax.plot(c + np.cos(theta), np.sin(theta), color=blue, lw=1.5, ls="--", label="$f_2=0$")

    def draw_box(ax, box, label, style, *, shade=False, color=ink):
        ax.add_patch(Rectangle(
            tuple(float(i.lo) for i in box), *(float(i.width) for i in box),
            facecolor=to_rgba(blue, 0.12) if shade else "none",
            edgecolor=color, ls=style, lw=1.5, label=label, zorder=2,
        ))

    def draw_step(ax, box, k, *, shade=False, label=True):
        draw_box(ax, box, f"$X^{{({k})}}$" if label else None, box_styles[k], shade=shade)

    def draw_roots(ax, roots, *, size=8):
        ax.plot(*np.array(roots).T, "o", ms=size, color=ink, mec="white", mew=0.15 * size,
                zorder=3, label="Корень")

    def style_axes(ax):
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="$x_1$", ylabel="$x_2$")
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5))
            axis.get_major_formatter().set_useOffset(False)
            axis.get_major_formatter().set_scientific(False)
        ax.legend(loc="best", fontsize=8)

    def zoom(ax, c, box, title):
        x, y = center = tuple(float(i.mid) for i in box)
        radius = 0.66 * max(float(i.width) for i in box)
        curves(ax, c, center, radius)
        ax.set(xlim=(x - 1.4 * radius, x + 1.4 * radius), ylim=(y - radius, y + radius), title=title)

    def draw_iterations(ax, start, steps, *, label=True):
        draw_step(ax, start, 0, label=label)
        for k, step in enumerate(steps, 1):
            draw_step(ax, step.box, k, shade=k == len(steps), label=label)

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(OUTPUT / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    for number, c in enumerate(CASES, 1):
        roots = tuple(analytic_roots(c))
        case_runs = [(label, start, steps) for value, label, start, steps in runs
                     if value == c and (label.endswith(("+", "-")) or label == "касание, смещённый старт")]
        local_runs = [run for run in case_runs if not run[0].endswith("-")]
        n_panels = 1 + len(local_runs)
        nrows = (n_panels + 1) // 2
        fig, axes = plt.subplots(nrows, 2, figsize=(12, 4.25 * nrows))
        ax = axes.flat[0]
        curves(ax, float(c))
        for i, (_, start, steps) in enumerate(case_runs):
            draw_iterations(ax, start, steps, label=i == 0)
        draw_roots(ax, roots, size=4)
        left = min(-0.10, float(c) - 1.13)
        right = max(1.39, float(c) + 1.13)
        pad = (3.2 - (right - left)) / 2
        ax.set(xlim=(left - pad, right + pad), ylim=(-1.16, 1.16),
               title=rf"$x_c={float(c):g}$: все пересечения")
        style_axes(ax)

        for ax, (label, start, steps) in zip(axes.flat[1:], local_runs):
            center = tuple(float(i.mid) for i in start)
            root = min(roots, key=lambda xy: (xy[0] - center[0])**2 + (xy[1] - center[1])**2)
            branch = "Касание" if root == (0, 0) else f"Ветвь {label.rstrip('+')}"
            zoom(ax, float(c), start, branch)
            draw_iterations(ax, start, steps)
            draw_roots(ax, [root], size=3)
            style_axes(ax)
        for ax in axes.flat[n_panels:]:
            ax.set_visible(False)
        save(fig, f"xc_{number}.png")

    c, _, start, steps = next(run for run in runs if run[1] == "вытянутый старт")
    fig, ax = plt.subplots(figsize=(6, 4.25))
    zoom(ax, float(c), start, "Образ Кравчика и брусы итераций")
    draw_box(ax, steps[0].raw, r"$\mathcal{K}(X^{(0)},\tilde{x}^{(0)})$", "-", shade=True, color=blue)
    draw_iterations(ax, start, steps)
    draw_roots(ax, [next(analytic_roots(c))], size=3)
    style_axes(ax)
    save(fig, "expansion.png")

    c, _, start, variants = next(run for run in comparisons if run[0] == Fraction("1.2") and run[1] == "1+")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    root = next(analytic_roots(c))
    selections = (("mid", "mid"), ("mid", "lo"), ("lo", "lo"), ("hi", "hi"))
    for ax, (m, z) in zip(axes.flat, selections):
        inverse = r"(\mathrm{mid}\,L)^{-1}" if z == "mid" else rf"J(\mathrm{{{POINT_POSITIONS[z]}}}\,X)^{{-1}}"
        zoom(ax, float(c), start, rf"$\tilde{{x}}=\mathrm{{{POINT_POSITIONS[m]}}}\,X$, "
                                 rf"$\Lambda={inverse}$")
        steps = variants[m, z]
        draw_iterations(ax, start, steps)
        draw_roots(ax, [root], size=3)
        style_axes(ax)
    save(fig, "corners.png")


if __name__ == "__main__":
    runs = list(experiments())
    comparisons = list(compare_estimates(runs))
    alternative_runs = []
    for c, label, start, variants in comparisons:
        for (m, z), steps in variants.items():
            inverse = "(mid L)⁻¹" if z == "mid" else f"J({POINT_POSITIONS[z]} X)⁻¹"
            alternative_runs.append((c, f"{label}, x̃ = {POINT_POSITIONS[m]} X, Λ = {inverse}", start, steps))
    results = format_results(runs) + "\n" + format_results(alternative_runs, show_points=True)
    (OUTPUT / "results.txt").write_text(results, encoding="utf-8")
    plot_experiments(runs, comparisons)
    print(results)
