import colorsys

import PyQt6
import numpy as np
import pyqtgraph as pg
import time
import random
import argparse
from collections import deque
np.set_printoptions(precision=3, suppress=True)
pg.setConfigOptions(antialias=True)
class GraphObject:
    def __init__(self, HSV: list):
        hist_len = int(1.1 * window * 1000 / update_rate)
        self.th1_hist = deque(maxlen=hist_len)
        self.th2_hist = deque(maxlen=hist_len)
        self.th3_hist = deque(maxlen=hist_len)
        self.th_start = np.random.uniform(0, 2*np.pi,3)
        self.th_end = np.random.uniform(0, 2*np.pi,3)
        self.th_curr = np.random.uniform(0, 2*np.pi,3)
        #HSV must be sent as: hue (0,360), sat (0,1), val (0,1), alpha (0,1)
        self.C1 = pg.hsvColor(HSV[0] / 360.0,         HSV[1], HSV[2] - 0.5, HSV[3])
        self.C2 = pg.hsvColor(HSV[0] / 360.0,         HSV[1],       HSV[2], HSV[3])
        self.C3 = pg.hsvColor(HSV[0] / 360.0,   HSV[1] - 0.3,       HSV[2], HSV[3])

        # Make a plot for 3R arm
        self.link1 = p1.plot([1], [2], symbol='o',
                             pen=pg.mkPen(self.C1, width=3), symbolBrush=pg.mkBrush(self.C1),
                             symbolPen=pg.mkPen(self.C1))
        self.link2 = p1.plot([1], [2],
                             pen=pg.mkPen(self.C2, width=3), symbolBrush=pg.mkBrush(self.C2),
                             symbolPen=pg.mkPen(self.C2))
        self.link3 = p1.plot([1], [2],
                             pen=pg.mkPen(self.C3, width=3), symbolBrush=pg.mkBrush(self.C3),
                             symbolPen=pg.mkPen(self.C3))
        # Make a plot for each theta
        self.dot_t1 = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush=pg.mkBrush(self.C1), symbolPen=None)
        self.dot_t2 = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush=pg.mkBrush(self.C2), symbolPen=None)
        self.dot_t3 = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush=pg.mkBrush(self.C3), symbolPen=None)
        self.trace_t1 = p2.plot(pen=pg.mkPen(self.C1, width=2), skipFiniteCheck=True)
        self.trace_t2 = p3.plot(pen=pg.mkPen(self.C2, width=2), skipFiniteCheck=True)
        self.trace_t3 = p4.plot(pen=pg.mkPen(self.C3, width=2), skipFiniteCheck=True)
        print(f"setup plot")

    def update_values(self, t_hist: np.ndarray, t_now: np.float64, pos: np.ndarray, thetas: np.ndarray):
        # Update link positions
        origin = (0,0)
        thetas = np.rad2deg(thetas) % 360 # wraps to [0,360)

        self.th1_hist.append(thetas[0])
        self.th2_hist.append(thetas[1])
        self.th3_hist.append(thetas[2])

        self.link1.setData(*zip(origin, pos[0]))
        self.link2.setData(*zip(pos[0], pos[1]))
        self.link3.setData(*zip(pos[1], pos[2]))

        self.trace_t1.setData(t_hist, self.th1_hist, skipFiniteCheck=True)
        self.trace_t2.setData(t_hist, self.th2_hist, skipFiniteCheck=True)
        self.trace_t3.setData(t_hist, self.th3_hist, skipFiniteCheck=True)

        self.dot_t1.setData([t_now], [thetas[0] % 360])
        self.dot_t2.setData([t_now], [thetas[1] % 360])
        self.dot_t3.setData([t_now], [thetas[2] % 360])

    def get_plot(self):
        return self.link2
    def get_start(self):
        return self.th_start
    def get_end(self):
        return self.th_end
    def get_curr(self):
        return self.th_curr
    def set_start(self, val: np.ndarray):
        self.th_start = val
    def set_end(self, val: np.ndarray):
        self.th_end = val
    def set_curr(self, val: np.ndarray):
        self.th_curr = val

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
    return np.array(setpoint)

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
    # returns angles t1, t2, t3 to reach the setpoint (x,y)
    ti = time.perf_counter()
    l1, l2, l3 = lengths
    t1,t2,t3 = guess
    epsilon = 1e-5
    for i in range(max_iters):
        err = setpoint - FK_RRR((0,0), t1, t2, t3, l1, l2, l3)[2]
        if np.linalg.norm(err) < epsilon:
            tf = time.perf_counter()
            print(f"Newton - Converged in {i} iterations, {(tf-ti)*1000:.3f} ms.")
            return wrap(np.array([t1, t2, t3]))
        delta_theta = np.linalg.pinv(tip_jacobian((t1,t2,t3),(l1,l2,l3))) @ err
        t1, t2, t3 = (t1,t2,t3) + damp_ratio*delta_theta
    print(f"Newton - Max iterations reached")
    return wrap(np.array([t1, t2, t3]))

def square_points(x, y, L, N):
    # Returns N points evenly distributed on a square with side length L and center (x,y)
    t = np.arange(N) * 4 / N
    side, f = np.divmod(t, 1)
    side = side.astype(int)
    h = L / 2
    c = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])   # corners, CCW
    pts = c[side] + f[:, None] * (c[(side + 1) % 4] - c[side])
    return pts + [x, y]

def IK_FD(setpoint, guess, lengths, masses, max_terations):
    ti = time.perf_counter()
    thetas = np.array(guess)
    err_prev = 0;
    dt = 1
    Kp = 4 * np.eye(2)
    Kd = 0.1 * np.eye(2)
    epsilon = 1e-5
    for i in range(max_terations):
        err = np.array(setpoint) - np.array(FK_RRR((0,0),*thetas, *lengths)[2])
        if np.linalg.norm(err) < epsilon:
            tf = time.perf_counter()
            print(f"FD - Converged in {i} iterations, {(tf-ti)*1000:.3f} ms.")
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

def IK_Jac_Transpose(setpoint, guess, lengths, max_iters):
    ti = time.perf_counter()
    l1, l2, l3 = lengths
    t1,t2,t3 = guess
    epsilon = 1e-5
    for i in range(max_iters):
        err = setpoint - FK_RRR((0,0), t1, t2, t3, l1, l2, l3)[2]
        if np.linalg.norm(err) < epsilon:
            tf = time.perf_counter()
            print(f"Jac_Transpose - Converged in {i} iterations, {(tf-ti)*1000:.3f} ms.")
            return wrap(np.array([t1, t2, t3]))
        J = tip_jacobian((t1,t2,t3),(l1,l2,l3))
        g = J.T @ err
        JJTe = J @ g
        alpha = (err @ JJTe) / (JJTe @ JJTe + 1e-12)
        (t1,t2,t3) = (t1,t2,t3) + alpha * g
    print(f"Jac_Transpose - Max iterations reached")
    return wrap(np.array([t1, t2, t3]))

def IK_analytic(setpoint, len, up):
    ti = time.perf_counter()
    x, y = setpoint
    phi = np.arctan2(y, x)
    l1, l2, l3 = len
    xw = x - l3 * np.cos(phi)
    yw = y - l3 * np.sin(phi)

    D = (xw**2 + yw**2 - l1**2 - l2**2) / (2 * l1 * l2)
    if abs(D) > 1.0:
        D = np.clip(D, -1.0, 1.0)  # prevent sqrt(negative)
    t2_up = np.atan2(np.sqrt(1 - D**2), D)
    t2_down = np.atan2(-np.sqrt(1 - D**2), D)

    a_up = l1 + l2 * np.cos(t2_up)
    b_up = l2 * np.sin(t2_up)
    a_down = l1 + l2 * np.cos(t2_down)
    b_down = l2 * np.sin(t2_down)

    t1_up = np.atan2(a_up * yw - b_up * xw, a_up * xw + b_up * yw)
    t1_down = np.atan2(a_down * yw - b_down * xw, a_down * xw + b_down * yw)

    t3_up = phi - t1_up - t2_up
    t3_up = np.atan2(np.sin(t3_up), np.cos(t3_up))
    t3_down = phi - t1_down - t2_down
    t3_down = np.atan2(np.sin(t3_down), np.cos(t3_down))

    tf = time.perf_counter()
    print(f"Analytic - Computed in {(tf-ti)*1000:.3f} ms.")
    if up:
        return np.array((t1_up, t2_up, t3_up))
    else:
        return np.array((t1_down, t2_down, t3_down))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RRR arm kinematics demo")
    parser.add_argument("--mode", choices=["FK", "IK_random", "IK_path", "IK_drag"], default="IK_random",
                        help="which demo to run")
    args = parser.parse_args()
    FK = args.mode == "FK"
    IK_random = args.mode == "IK_random"
    IK_path = args.mode == "IK_path"
    IK_drag = args.mode == "IK_drag"

    # Setup Conditions
    origin = np.array([0, 0])
    lengths = np.array([4,2,1])
    masses = np.array([0.001,0.001,1])
    padding = 0.5
    window = 2
    update_rate = int((1 / 250) * 1000)
    max_reach = sum(lengths)
    min_reach = max(0, 2*max(lengths)-max_reach)
    num_points = 64
    setpoints_array = square_points(0,0,sum(lengths),num_points)
    # Define plots
    win = pg.GraphicsLayoutWidget(show=True,size=(1600, 900))
    if FK:
        print("FK Demo")
        win.setWindowTitle("FK Demo")
    if IK_random:
        print("IK Random Setpoint Demo")
        win.setWindowTitle("IK Random Setpoint Demo")
    if IK_path:
        print("IK Path following Demo")
        win.setWindowTitle("IK Path following Demo")
    p1 = win.addPlot(row=0, col=0, rowspan=3)
    p2 = win.addPlot(row=0, col=1)
    p3 = win.addPlot(row=1, col=1)
    p4 = win.addPlot(row=2, col=1)
    p1.setRange(xRange=(-(max_reach+padding)+origin[0], (max_reach+padding)+origin[0]),
                  yRange=(-(max_reach+padding)+origin[1], (max_reach+padding)+origin[1]))
    p2.setRange(yRange=(0,360))
    p3.setRange(yRange=(0,360))
    p4.setRange(yRange=(0,360))

    def create_circle(center, rad, col_edge, col_in):
        # qt is stupid and draws from the bottom left corner (xbl, ybl, xrad, yrad)
        x, y = center
        circle = PyQt6.QtWidgets.QGraphicsEllipseItem(x-rad,y-rad,rad*2,rad*2)
        circle.setPen(pg.mkPen(col_edge))
        circle.setBrush(pg.mkBrush(col_in))
        return circle

    # Reachable Area
    p1.addItem(create_circle(origin, max_reach,[168, 197, 255, 100],[168, 197, 255, 50]))

    # Inner Unreachable Area
    p1.addItem(create_circle(origin, min_reach,[100,0,0,100],[255, 40, 40, 50]))

    if FK:
        # Visualize each arms 'reach'
        reach1 = create_circle(origin,0,[0, 0, 0, 100],[168, 216, 255, 84])
        reach2 = create_circle(origin,0,[0, 0, 0, 100],[255, 218, 173, 84])
        reach3 = create_circle(origin,0,[0, 0, 0, 100],[173, 255, 187, 84])
        for circle in (reach1,reach2,reach3):
            p1.addItem(circle)
        forward = GraphObject([0,0.667,1,1])

    if IK_random or IK_path:
        analytic_alg = GraphObject([200,0.667,1,1])
        newton_alg = GraphObject([30, 0.667, 1, 1])
        FD_alg = GraphObject([0, 0.667, 1, 1])
        JT_alg = GraphObject([138, 0.667, 1, 1])
        # Color key
        legend = p1.addLegend(offset=(10, 10))
        legend.addItem(analytic_alg.get_plot(), "Analytic")
        legend.addItem(newton_alg.get_plot(), "Newton")
        legend.addItem(FD_alg.get_plot(), "Forward Dynamics")
        legend.addItem(JT_alg.get_plot(), "Jacobian Transpose")

        # Draw Setpoint
        s = p1.plot([1],[2], pen=None, symbol="o", symbolSize=9, symbolBrush="#c92629", symbolPen=None)
    if IK_drag:
        analytic_alg = GraphObject([200, 0.667, 1, 1])
        newton_alg = GraphObject([30, 0.667, 1, 1])
        FD_alg = GraphObject([0, 0.667, 1, 1])
        JT_alg = GraphObject([138, 0.667, 1, 1])
        # Color key
        legend = p1.addLegend(offset=(10, 10))
        legend.addItem(analytic_alg.get_plot(), "Analytic")
        legend.addItem(newton_alg.get_plot(), "Newton")
        legend.addItem(FD_alg.get_plot(), "Forward Dynamics")
        legend.addItem(JT_alg.get_plot(), "Jacobian Transpose")

        # Draw Setpoint
        s = pg.TargetItem(pos=(1.0, 1.0), size=9, movable=True)
        p1.addItem(s)

    thetas_fk = []
    hist_len = int(1.1 * window * 1000 / update_rate)
    t_hist = deque(maxlen=hist_len)


    t_now = 0
    t_prev = 0
    t_init = 0
    init = True
    setpoint = []
    nextTrigger = 0
    destination_time = 0
    start_time = 0
    idx = 0


    # def on_move():
    #     nextTrigger = True
    def on_move(t):
        p = t.pos()
        print(p.x(), p.y())
        nextTrigger = True
    def update():

        global idx
        global window
        global t_now
        global t_prev
        global t_init
        global init
        global setpoint
        global nextTrigger
        global destination_time
        global start_time
        if (init):
            init = False
            t_init = time.perf_counter()

        # Animation timing
        dt = time.perf_counter() - t_prev
        t_now = time.perf_counter() - t_init
        t_prev = time.perf_counter()

        if FK:
            t_hist.append(t_now)
            thetas_fk = np.array((t_now*3,t_now*2,t_now))
            forward.set_curr(FK_RRR(origin, *thetas_fk, *lengths))
            reach1.setRect(-lengths[0], -lengths[0], 2 * lengths[0], 2 * lengths[0])
            reach2.setRect(forward.get_curr()[0][0] - lengths[1], forward.get_curr()[0][1] - lengths[1], 2 * lengths[1], 2 * lengths[1])
            reach3.setRect(forward.get_curr[1][0] - lengths[2], forward.get_curr()[1][1] - lengths[2], 2 * lengths[2], 2 * lengths[2])
            positions_analytic = FK_RRR(origin, *analytic_alg.get_curr(), *lengths)
            analytic_alg.update_values(t_hist, t_now, positions_analytic, analytic_alg.get_curr())
        else:
            if t_now >= nextTrigger:
                if IK_random:
                    nextTrigger = t_now + 2
                    destination_time = t_now + 1
                    start_time = t_now
                    # print(f"Current time: {current_time}, Next setpoint at {nextTrigger}, Animation finished at {destination_time}")
                    setpoint = circ_random_setpoint(min_reach, max_reach)
                if IK_path:
                    nextTrigger = t_now + 0.1
                    destination_time = nextTrigger
                    start_time = t_now
                    # print(f"Current time: {current_time}, Next setpoint at {nextTrigger}, Animation finished at {destination_time}")
                    setpoint = setpoints_array[idx%num_points]
                    idx += 1
                if IK_drag:
                    nextTrigger = t_now + 0.1
                    destination_time = nextTrigger
                    start_time = t_now
                    # print(f"Current time: {current_time}, Next setpoint at {nextTrigger}, Animation finished at {destination_time}")
                    setpoint = s.pos()

                print(f"New Setpoint: ({setpoint})")
                if not IK_drag:
                    s.setData(np.array([setpoint]))
                FD_alg.set_start(FD_alg.get_curr())
                newton_alg.set_start(newton_alg.get_curr())
                JT_alg.set_start(JT_alg.get_curr())
                analytic_alg.set_start(analytic_alg.get_curr())
                # randomly select between 'elbow up' and 'elbow down'
                if IK_random and random.uniform(0,1) > 0.5:
                    a = IK_analytic(setpoint, lengths, True)
                else:
                    a = IK_analytic(setpoint, lengths, False)
                b = IK_newton(setpoint, newton_alg.get_curr(), lengths, 0.80, 400)
                c = IK_FD(setpoint, FD_alg.get_curr(), lengths, masses, 400)
                d = IK_Jac_Transpose(setpoint, JT_alg.get_curr(), lengths, 400)

                analytic_alg.set_end(a)
                newton_alg.set_end(b)
                FD_alg.set_end(c)
                JT_alg.set_end(d)

                print(f"Analytical IK: {a}")
                print(f"Newton-Method IK: {b}")
                print(f"Forward Dynamics IK: {c}")
                print(f"Jacobian Transpose IK: {d}\n")

            # Interpolate thetas between setpoints
            time_fraction = np.clip((t_now - start_time) / (destination_time - start_time), 0, 1)
            if IK_path or IK_drag:
                eased_time_fraction = time_fraction
            if IK_random:
                tau = time_fraction
                eased_time_fraction = 126*tau**5 - 420*tau**6 + 540*tau**7 - 315*tau**8 + 70*tau**9

            def blend(start, end, alpha):
                delta = wrap(end-start)
                return start + delta * alpha

            # Update array values
            t_hist.append(t_now)
            for plots in (FD_alg, newton_alg, JT_alg, analytic_alg):
                plots.set_curr(blend(plots.get_start(), plots.get_end(), eased_time_fraction))
                pos = FK_RRR(origin, *plots.get_curr(), *lengths)
                plots.update_values(t_hist, t_now, pos, plots.get_curr())

        #scroll the angle vs time plots
        for plot in (p2,p3,p4):
            plot.setXRange(t_now - window, t_now, padding=0.2)

    timer = pg.QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(update_rate)
    # if IK_drag:
    #    s.sigPositionChanged.connect(on_move)
    p1.setAspectLocked(True)
    pg.exec()