from pickle import LONG1

import PyQt6
import sympy as sym
import scipy as sp
import numpy as np
import pyqtgraph as pg
import time
import random
from collections import deque
np.set_printoptions(precision=3, suppress=True)

def wrap(theta):
    #returns a value between [-pi,pi)
    return (theta + np.pi) % (2 * np.pi) - np.pi

def FK_RRR(origin, t1, t2, t3, l1, l2, l3):
    # Returns joint and tip positions as (x,y) pairs
    s = np.sin
    c = np.cos
    arr = lambda x: np.array(x)

    j1 = origin + arr([l1 * c(t1), l1 * s(t1)])
    j2 = j1 +  arr([l2 * c(t1 + t2), l2 * s(t1 + t2)])
    tip = j2 + arr([l3 * c(t1 + t2 + t3), l3 * s(t1 + t2 + t3)])

    return j1, j2, tip

def circ_random_setpoint(r_min, r_max):
    #returns an (x,y) par randomly distributed in the annulus of min reach and max reach
    angle = random.uniform(0, 2*np.pi)
    magnitude = random.uniform(r_min, r_max)
    setpoint = (magnitude * np.cos(angle), magnitude * np.sin(angle))
    return setpoint

def tip_jacobian(thetas, lengths):
    # returns the tip jacobian
    s = lambda x: np.sin(x)
    c = lambda x: np.cos(x)
    l1,l2,l3 = lengths
    t1,t2,t3 = thetas
    jacobian = np.array([[-(l1*s(t1)+l2*s(t1+t2)+l3*s(t1+t2+t3)), -(l2*s(t1+t2)+l3*s(t1+t2+t3)), -l3*s(t1+t2+t3)],
                          [l1*c(t1)+l2*c(t1+t2)+l3*c(t1+t2+t3)   , l2*c(t1+t2)+l3*c(t1+t2+t3)  , l3*c(t1+t2+t3)],])
    return jacobian

def mass_matrix(thetas, lengths, masses):
    l1, l2, l3 = lengths
    t1, t2, t3 = thetas
    m1, m2, m3 = masses
    s, c = np.sin, np.cos
    J1 = np.array([[-l1*s(t1), 0, 0],
                   [ l1*c(t1), 0, 0]])
    J2 = np.array([[-l1*s(t1) - l2*s(t1+t2), -l2*s(t1+t2), 0],
                   [ l1*c(t1) + l2*c(t1+t2),  l2*c(t1+t2), 0]])
    J3 = tip_jacobian(thetas, lengths)
    return m1*J1.T@J1 + m2*J2.T@J2 + m3*J3.T@J3

def IK_newton(setpoint, guess, lengths, damp_ratio,max_iters):
    # returns the newton's method IK solution as an (x,y) pair
    l1, l2, l3 = lengths
    t1,t2,t3 = guess
    epsilon = 1e-5
    for i in range(max_iters):
        err = setpoint - FK_RRR((0,0), t1, t2, t3, l1, l2, l3)[2]
        if np.linalg.norm(err) < epsilon:
            print(f"Newton - Converged in {i} iterations")
            return wrap(np.array([t1, t2, t3]))
        delta_theta = np.linalg.pinv(tip_jacobian((t1,t2,t3),(l1,l2,l3))) @ err
        t1, t2, t3 = (t1,t2,t3) + damp_ratio*delta_theta
    print(f"Newton - Max iterations reached")
    return wrap(np.array([t1, t2, t3]))

def IK_FD(setpoint, guess, lengths, masses, max_terations):
    thetas = np.array(guess)
    err_prev = 0;
    dt = 1
    Kp = 4 * np.eye(2)
    Kd = 0.1 * np.eye(2)
    epsilon = 1e-5
    for i in range(max_terations):
        err = np.array(setpoint) - np.array(FK_RRR((0,0),*thetas, *lengths)[2])
        if np.linalg.norm(err) < epsilon:
            print(f"FD - Converged in {i} iterations")
            return wrap(thetas)
        err_dot = (err - err_prev) / dt
        f = Kp @ err + Kd @ err_dot
        J = tip_jacobian(thetas, lengths)
        H = mass_matrix(thetas, lengths, masses)
        t_ddot = np.linalg.solve(H, J.T @ f)
        t_dot = 0.5 * t_ddot * dt
        thetas = thetas + 0.5 * t_dot * dt
        err_prev = err
    print(f"FD - Max iterations reached")
    return wrap(thetas)
# the analytic solution will always have t3 = 0
def IK_analytic(setpoint, len, up):
    x, y = setpoint
    l1,l2,l3 = len
    D = (x**2+y**2-l1**2-(l2+l3)**2) / (2*l1*(l2+l3))

    t2_up = np.atan2(np.sqrt(1-D**2),D)
    t2_down = np.atan2(-np.sqrt(1-D**2),D)

    a_up = l1+(l2+l3)*np.cos(t2_up)
    b_up = (l2 + l3) * np.sin(t2_up)
    a_down = l1 + (l2 + l3) * np.cos(t2_down)
    b_down = (l2 + l3) * np.sin(t2_down)

    t1_up = np.atan2(a_up * y - b_up * x, a_up * x + b_up * y)
    t1_down = np.atan2(a_down * y - b_down * x, a_down * x + b_down * y)
    if up:
        return (t1_up, t2_up, 0)
    else:
        return (t1_down, t2_down, 0)

if __name__ == "__main__":
    # Setup Conditions
    origin = np.array([0, 0])
    lengths = np.array([4, 2, 1])
    thetas_current = np.deg2rad([45, 45, 45])
    masses = np.array([0.01,0.1,1])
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
    r_max.setBrush(pg.mkBrush((168, 197, 255, 84)))
    p1.addItem(r_max)

    # Inner Unreachable Area
    r_min = PyQt6.QtWidgets.QGraphicsEllipseItem(-min_reach+origin[0], -min_reach+origin[1], min_reach * 2,min_reach * 2)
    r_min.setPen(pg.mkPen((0, 0, 0, 100)))
    r_min.setBrush(pg.mkBrush((255, 40, 40, 84)))
    p1.addItem(r_min)

    # Arm 1 Reach
    reach1 = PyQt6.QtWidgets.QGraphicsEllipseItem(0, 0, 0,0)
    reach1.setPen(pg.mkPen((0, 0, 0, 100)))
    reach1.setBrush(pg.mkBrush((168, 216, 255, 84)))
    p1.addItem(reach1)

    # Arm 2 Reach
    reach2 = PyQt6.QtWidgets.QGraphicsEllipseItem(0, 0, 0, 0)
    reach2.setPen(pg.mkPen((0, 0, 0, 100)))
    reach2.setBrush(pg.mkBrush((255, 218, 173, 84)))
    p1.addItem(reach2)

    # Arm 3 Reach
    reach3 = PyQt6.QtWidgets.QGraphicsEllipseItem(0, 0, 0, 0)
    reach3.setPen(pg.mkPen((0, 0, 0, 100)))
    reach3.setBrush(pg.mkBrush((173, 255, 187, 84)))
    p1.addItem(reach3)

    # Plot RRR arm
    arm1 = p1.plot([1],[2], pen=pg.mkPen("#4f9df7", width=3), symbol='o', symbolBrush="#4f9df7", symbolPen="#203d5e")
    arm2 = p1.plot([1],[2], pen=pg.mkPen("#f79b4f", width=3), symbol='o', symbolBrush="#f79b4f", symbolPen="#704624")
    arm3 = p1.plot([1],[2], pen=pg.mkPen("#4ff76b", width=3), symbol='o', symbolBrush="#4ff76b", symbolPen="#15471e")
    ti = time.perf_counter()

    # plot thetas
    dot_t1 = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
    dot_t2 = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
    dot_t3 = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

    trace_t1 = p2.plot(pen=pg.mkPen("#4f9df7", width=1), skipFiniteCheck=True)
    trace_t2 = p3.plot(pen=pg.mkPen("#f79b4f", width=1), skipFiniteCheck=True)
    trace_t3 = p4.plot(pen=pg.mkPen("#4ff76b", width=1), skipFiniteCheck=True)

    # Draw Setpoint
    s = p1.plot([1],[2], pen=None, symbol="o", symbolSize=9, symbolBrush="#c92629", symbolPen=None)

    num_of_steps = 512
    steps = np.linspace(0,2*np.pi,num_of_steps)

    idx = 0
    counter = 0
    t_hist, t1_hist, t2_hist, t3_hist = [], [], [], []
    current_time = 0
    t_prev = 0
    t_init = 0
    init = True
    setpoint = []
    nextTrigger = 0
    destination_time = 0
    start_time = 0
    t1_old, t2_old, t3_old = 0,0,0
    t1_new, t2_new, t3_new = 0,0,0
    def update():
        global idx
        global thetas_current
        global counter
        global window
        global current_time
        global t_prev
        global t_init
        global init
        global setpoint
        global nextTrigger
        global destination_time
        global t1_old, t2_old, t3_old
        global t1_new, t2_new, t3_new
        global start_time
        if (init):
            init = False
            t_init = time.perf_counter()

        # Animation timing
        dt = time.perf_counter() - t_prev
        current_time = time.perf_counter() - t_init
        t_prev = time.perf_counter()

        thetas_deg = np.rad2deg(thetas_current)

        if (current_time >= nextTrigger):
            nextTrigger = current_time + 2
            destination_time = current_time + 1
            start_time = current_time
            # print(f"Current time: {current_time}, Next setpoint at {nextTrigger}, Animation finished at {destination_time}")
            setpoint = circ_random_setpoint(min_reach, max_reach)
            print(f"New Setpoint: ({setpoint})")
            s.setData(np.array([setpoint]))
            t1_old, t2_old, t3_old = thetas_current
            # randomly select between 'elbow up' and 'elbow down'
            if random.uniform(0,1) > 0.5:
                a = t1_new, t2_new, t3_new = IK_analytic(setpoint, lengths, True)
            else:
                a = t1_new, t2_new, t3_new = IK_analytic(setpoint, lengths, False)
            b = IK_newton(setpoint, thetas_current,lengths, 0.80,100)
            c = IK_FD(setpoint, thetas_current,lengths, masses, 100)
            t1_new, t2_new, t3_new = c

            print(f"Analytical IK: {a}")
            print(f"Newton-Method IK: {b}")
            print()

        time_fraction = np.clip((current_time - start_time) / (destination_time - start_time), 0, 1)
        tau = time_fraction
        eased_time_fraction = tau**3 * (10 - 15*tau +6*tau**2)
        d1 = wrap(t1_new - t1_old)
        d2 = wrap(t2_new - t2_old)
        d3 = wrap(t3_new - t3_old)
        thetas_current[0] = t1_old + d1 * eased_time_fraction
        thetas_current[1] = t2_old + d2 * eased_time_fraction
        thetas_current[2] = t3_old + d3 * eased_time_fraction

        # Update values
        positions = FK_RRR(origin, *thetas_current, *lengths)

        t_hist.append(current_time)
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

        dot_t1.setData([current_time], [thetas_deg[0] % 360])
        dot_t2.setData([current_time], [thetas_deg[1] % 360])
        dot_t3.setData([current_time], [thetas_deg[2] % 360])

        p2.setXRange(current_time - window, current_time, padding=0.2)
        p3.setXRange(current_time - window, current_time, padding=0.2)
        p4.setXRange(current_time - window, current_time, padding=0.2)

        reach1.setRect(-lengths[0], -lengths[0], 2*lengths[0], 2*lengths[0])
        reach2.setRect(positions[0][0] - lengths[1], positions[0][1] - lengths[1], 2 * lengths[1], 2 * lengths[1])
        reach3.setRect(positions[1][0] - lengths[2], positions[1][1] - lengths[2], 2 * lengths[2], 2 * lengths[2])

    timer = pg.QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(update_rate)
    p1.setAspectLocked(True)
    pg.exec()