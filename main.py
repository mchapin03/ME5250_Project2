import PyQt6
import sympy as sym
import scipy as sp
import numpy as np
import pyqtgraph as pg
import time
from collections import deque

def FK_RRR(origin, t1, t2, t3, l1, l2, l3):
    # Returns joint and tip positions as (x,y) pairs
    s = lambda x: np.sin(x)
    c = lambda x: np.cos(x)
    arr = lambda x: np.array(x)

    j1 = origin + arr([l1 * c(t1), l1 * s(t1)])
    j2 = j1 +  arr([l2 * c(t1 + t2), l2 * s(t1 + t2)])
    tip = j2 + arr([l3 * c(t1 + t2 + t3), l3 * s(t1 + t2 + t3)])

    return j1, j2, tip

def lerp(start, end, t):
    return start + (end - start)*t

if __name__ == "__main__":
    # Setup Conditions
    origin = np.array((0, 0))
    lengths = np.array((1, 1, 1))
    thetas = np.deg2rad((45, 45, 45))
    padding = 0.5
    window = 2
    update_rate = int((1 / 120) * 1000)
    max_reach = sum(lengths)
    min_reach = max(0, 2*max(lengths)-max_reach)

    # Define plots
    win = pg.GraphicsLayoutWidget(show=True)
    p1 = win.addPlot(row=0, col=0, rowspan=3)
    p2 = win.addPlot(row=0, col=1)
    p3 = win.addPlot(row=1, col=1)
    p4 = win.addPlot(row=2, col=1)
    p1.setRange(xRange=(-(max_reach+padding)+origin[0], (max_reach+padding)+origin[0]),
                  yRange=(-(max_reach+padding)+origin[1], (max_reach+padding)+origin[1]))
    p2.setRange(yRange=(0,360))
    p3.setRange(yRange=(0,360))
    p4.setRange(yRange=(0,360))

    # Reachable Area
    # qt is stupid and draws from the bottom left corner (xbl, ybl, xrad, yrad)
    r_max = PyQt6.QtWidgets.QGraphicsEllipseItem(-max_reach+origin[0],-max_reach+origin[1], max_reach*2, max_reach*2)
    r_max.setPen(pg.mkPen((0, 0, 0, 100)))
    r_max.setBrush(pg.mkBrush((100, 180, 255, 84)))
    p1.addItem(r_max)

    # Inner Unreachable Area
    r_min = PyQt6.QtWidgets.QGraphicsEllipseItem(-min_reach+origin[0], -min_reach+origin[1], min_reach * 2,min_reach * 2)
    r_min.setPen(pg.mkPen((0, 0, 0, 100)))
    r_min.setBrush(pg.mkBrush((255, 40, 40, 84)))
    p1.addItem(r_min)

    # RRR arm
    arm1 = p1.plot([1],[2], pen=pg.mkPen("#4f9df7", width=2), symbol='o', symbolBrush="#4f9df7", symbolPen="#203d5e")
    arm2 = p1.plot([1],[2], pen=pg.mkPen("#f79b4f", width=2), symbol='o', symbolBrush="#f79b4f", symbolPen="#704624")
    arm3 = p1.plot([1],[2], pen=pg.mkPen("#f74f4f", width=2), symbol='o', symbolBrush="#f74f4f", symbolPen="#701e1e")
    ti = time.perf_counter()

    # plot thetas
    dot_t1 = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
    dot_t2 = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
    dot_t3 = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

    trace_t1 = p2.plot(pen=pg.mkPen("#4f9df7", width=1), skipFiniteCheck=True)
    trace_t2 = p3.plot(pen=pg.mkPen("#f79b4f", width=1), skipFiniteCheck=True)
    trace_t3 = p4.plot(pen=pg.mkPen("#f74f4f", width=1), skipFiniteCheck=True)

    num_of_steps = 512
    steps = np.linspace(0,2*np.pi,num_of_steps)

    idx = 0
    counter = 0
    t_hist, t1_hist, t2_hist, t3_hist = [], [], [], []
    elapsed = 0
    t_prev = 0
    t_init = 0
    init = True
    def update():
        global idx
        global thetas
        global counter
        global window
        global elapsed
        global t_prev
        global t_init
        global init

        if (init):
            init = False
            t_init = time.perf_counter()
        # Animation timing
        dt = time.perf_counter() - t_prev
        elapsed = time.perf_counter() - t_init
        t_prev = time.perf_counter()
        thetas = (elapsed, elapsed, elapsed)
        thetas_deg = np.rad2deg(thetas)

        # Update values
        positions = FK_RRR(origin, *thetas, *lengths)

        t_hist.append(elapsed)
        t1_hist.append(thetas_deg[0] % 360)
        t2_hist.append(thetas_deg[1] % 360)
        t3_hist.append(thetas_deg[2] % 360)

        # update plot
        arm1.setData(*zip(origin,positions[0]))
        arm2.setData(*zip(positions[0], positions[1]))
        arm3.setData(*zip(positions[1], positions[2]))

        trace_t1.setData(t_hist, t1_hist, skipFiniteCheck=True)
        trace_t2.setData(t_hist, t2_hist, skipFiniteCheck=True)
        trace_t3.setData(t_hist, t3_hist, skipFiniteCheck=True)

        dot_t1.setData([elapsed], [thetas_deg[0] % 360])
        dot_t2.setData([elapsed], [thetas_deg[1] % 360])
        dot_t3.setData([elapsed], [thetas_deg[2] % 360])

        p2.setXRange(elapsed - window, elapsed, padding=0.2)
        p3.setXRange(elapsed - window, elapsed, padding=0.2)
        p4.setXRange(elapsed - window, elapsed, padding=0.2)

    timer = pg.QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(update_rate)
    p1.setAspectLocked(True)
    pg.exec()