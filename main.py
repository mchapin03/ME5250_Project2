import PyQt6
import numpy as np
import pyqtgraph as pg
import time
import random
import argparse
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
    # returns the newton's method IK solution as an (x,y) pair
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

# the analytic solution will always have t3 = 0
def IK_analytic(setpoint, len, up):
    ti = time.perf_counter()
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
    tf = time.perf_counter()
    print(f"Analytic - Computed in {(tf-ti)*1000:.3f} ms.")
    if up:
        return np.array((t1_up, t2_up, 0))
    else:
        return np.array((t1_down, t2_down, 0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RRR arm kinematics demo")
    parser.add_argument("--mode", choices=["FK", "IK_random", "IK_path"], default="IK_random",
                        help="which demo to run")
    args = parser.parse_args()
    FK = args.mode == "FK"
    IK_random = args.mode == "IK_random"
    IK_path = args.mode == "IK_path"


    # Setup Conditions
    origin = np.array([0, 0])
    lengths = np.array([3, 2, 1])
    thetas_current_fd = np.deg2rad([45, 45, 45])
    thetas_current_newton = np.deg2rad([45, 45, 45])
    thetas_current_jt = np.deg2rad([45, 45, 45])
    thetas_current_analytic = np.deg2rad([45, 45, 45])
    masses = np.array([0.001,0.001,1])
    padding = 0.5
    window = 2
    update_rate = int((1 / 120) * 1000)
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

    if FK:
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

        arm1_fk = p1.plot([1], [2], pen=pg.mkPen("#4f9df7", width=3), symbol='o', symbolBrush="#4f9df7", symbolPen="#203d5e")
        arm2_fk= p1.plot([1], [2], pen=pg.mkPen("#f79b4f", width=3), symbol='o', symbolBrush="#f79b4f", symbolPen="#704624")
        arm3_fk = p1.plot([1], [2], pen=pg.mkPen("#4ff76b", width=3), symbol='o', symbolBrush="#4ff76b", symbolPen="#15471e")
        dot_t1_fk = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t2_fk = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t3_fk = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        trace_t1_fk = p2.plot(pen=pg.mkPen("#4f9df7", width=1), skipFiniteCheck=True)
        trace_t2_fk = p3.plot(pen=pg.mkPen("#f79b4f", width=1), skipFiniteCheck=True)
        trace_t3_fk = p4.plot(pen=pg.mkPen("#4ff76b", width=1), skipFiniteCheck=True)

    if IK_random or IK_path:
        # Plot Analytic RRR arm
        arm1_analytic = p1.plot([1], [2], pen=pg.mkPen("#294f77", width=3), symbol='o', symbolBrush="#294f77", symbolPen="#14273b")
        arm2_analytic = p1.plot([1], [2], pen=pg.mkPen("#4284ca", width=3), symbol='o', symbolBrush="#4284ca", symbolPen="#214265")
        arm3_analytic = p1.plot([1], [2], pen=pg.mkPen("#7ebeff", width=3), symbol='o', symbolBrush="#7ebeff", symbolPen="#3f5f7f")

        # Plot FD RRR arm
        arm1_fd = p1.plot([1], [2], pen=pg.mkPen("#297732", width=3), symbol='o', symbolBrush="#297732", symbolPen="#143b19")
        arm2_fd = p1.plot([1], [2], pen=pg.mkPen("#42ca4f", width=3), symbol='o', symbolBrush="#42ca4f", symbolPen="#216527")
        arm3_fd = p1.plot([1], [2], pen=pg.mkPen("#7fff8c", width=3), symbol='o', symbolBrush="#7fff8c", symbolPen="#3f7f46")

        # Plot Newton RRR arm
        arm1_newton = p1.plot([1],[2], pen=pg.mkPen("#775229", width=3), symbol='o', symbolBrush="#775229", symbolPen="#3b2914")
        arm2_newton = p1.plot([1],[2], pen=pg.mkPen("#ca8742", width=3), symbol='o', symbolBrush="#ca8742", symbolPen="#654321")
        arm3_newton = p1.plot([1],[2], pen=pg.mkPen("#ffcc84", width=3), symbol='o', symbolBrush="#ffcc84", symbolPen="#7f6642")

        # Plot Jacobian Transpose RRR arm
        arm1_jt = p1.plot([1],[2], pen=pg.mkPen("#773f29", width=3), symbol='o', symbolBrush="#773f29", symbolPen="#3b1f14")
        arm2_jt = p1.plot([1],[2], pen=pg.mkPen("#ca6542", width=3), symbol='o', symbolBrush="#ca6542", symbolPen="#653221")
        arm3_jt = p1.plot([1],[2], pen=pg.mkPen("#ffaa85", width=3), symbol='o', symbolBrush="#ffaa85", symbolPen="#7f5542")

        # Color key
        legend = p1.addLegend(offset=(10, 10))
        legend.addItem(arm2_analytic, "Analytic")
        legend.addItem(arm2_newton, "Newton")
        legend.addItem(arm2_fd, "Forward Dynamics")
        legend.addItem(arm2_jt, "Jacobian Transpose")

        # plot Analytic thetas
        dot_t1_analytic = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t2_analytic = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t3_analytic = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

        trace_t1_analytic = p2.plot(pen=pg.mkPen("#294f77", width=1), skipFiniteCheck=True)
        trace_t2_analytic = p3.plot(pen=pg.mkPen("#4284ca", width=1), skipFiniteCheck=True)
        trace_t3_analytic = p4.plot(pen=pg.mkPen("#7ebeff", width=1), skipFiniteCheck=True)

        # plot FD thetas
        dot_t1_fd = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t2_fd = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t3_fd = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

        trace_t1_fd = p2.plot(pen=pg.mkPen("#297732", width=1), skipFiniteCheck=True)
        trace_t2_fd = p3.plot(pen=pg.mkPen("#42ca4f", width=1), skipFiniteCheck=True)
        trace_t3_fd = p4.plot(pen=pg.mkPen("#7fff8c", width=1), skipFiniteCheck=True)

        # plot Newton thetas
        dot_t1_newton = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t2_newton = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t3_newton = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

        trace_t1_newton = p2.plot(pen=pg.mkPen("#775229", width=1), skipFiniteCheck=True)
        trace_t2_newton = p3.plot(pen=pg.mkPen("#ca8742", width=1), skipFiniteCheck=True)
        trace_t3_newton = p4.plot(pen=pg.mkPen("#ffcc84", width=1), skipFiniteCheck=True)

        # plot Jacobian Transpose thetas
        dot_t1_jt = p2.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t2_jt = p3.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)
        dot_t3_jt = p4.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#ffffff", symbolPen=None)

        trace_t1_jt = p2.plot(pen=pg.mkPen("#773f29", width=1), skipFiniteCheck=True)
        trace_t2_jt = p3.plot(pen=pg.mkPen("#ca6542", width=1), skipFiniteCheck=True)
        trace_t3_jt = p4.plot(pen=pg.mkPen("#ffaa85", width=1), skipFiniteCheck=True)

        # Draw Setpoint
        s = p1.plot([1],[2], pen=None, symbol="o", symbolSize=9, symbolBrush="#c92629", symbolPen=None)


    thetas_fk = []
    t_hist, t1_hist_fd, t2_hist_fd, t3_hist_fd = [], [], [], []
    t1_hist_newton, t2_hist_newton, t3_hist_newton = [], [], []
    t1_hist_jt, t2_hist_jt, t3_hist_jt = [], [], []
    t1_hist_analytic, t2_hist_analytic, t3_hist_analytic = [], [], []
    t1_old_newton, t2_old_newton, t3_old_newton = 0,0,0
    t1_new_newton, t2_new_newton, t3_new_newton = 0,0,0
    t1_old_jt, t2_old_jt, t3_old_jt = 0,0,0
    t1_new_jt, t2_new_jt, t3_new_jt = 0,0,0
    t1_old_analytic, t2_old_analytic, t3_old_analytic = 0,0,0
    t1_new_analytic, t2_new_analytic, t3_new_analytic = 0,0,0
    t1_old_fd, t2_old_fd, t3_old_fd = 0,0,0
    t1_new_fd, t2_new_fd, t3_new_fd = 0,0,0
    t1_hist_fk = []
    t2_hist_fk = []
    t3_hist_fk = []
    t_now = 0
    t_prev = 0
    t_init = 0
    init = True
    setpoint = []
    nextTrigger = 0
    destination_time = 0
    start_time = 0
    idx = 0
    def update():
        global idx
        global thetas_current_fd
        global counter
        global window
        global t_now
        global t_prev
        global t_init
        global init
        global setpoint
        global nextTrigger
        global destination_time
        global t1_old_fd, t2_old_fd, t3_old_fd
        global t1_new_fd, t2_new_fd, t3_new_fd
        global start_time
        global thetas_fk
        global thetas_current_newton
        global thetas_current_jt
        global t1_old_newton, t2_old_newton, t3_old_newton
        global t1_new_newton, t2_new_newton, t3_new_newton
        global t1_old_jt, t2_old_jt, t3_old_jt
        global t1_new_jt, t2_new_jt, t3_new_jt
        global thetas_current_analytic
        global t1_old_analytic, t2_old_analytic, t3_old_analytic
        global t1_new_analytic, t2_new_analytic, t3_new_analytic
        if (init):
            init = False
            t_init = time.perf_counter()

        # Animation timing
        dt = time.perf_counter() - t_prev
        t_now = time.perf_counter() - t_init
        t_prev = time.perf_counter()

        thetas_deg_fd = np.rad2deg(thetas_current_fd)
        thetas_deg_newton = np.rad2deg(thetas_current_newton)
        thetas_deg_jt = np.rad2deg(thetas_current_jt)
        thetas_deg_analytic = np.rad2deg(thetas_current_analytic)

        if FK:
            t_hist.append(t_now)
            thetas_fk = np.array((t_now*3,t_now*2,t_now))
            thetas_deg_fk = np.rad2deg(thetas_fk)
            positions_fk = FK_RRR(origin, *thetas_fk, *lengths)
            t1_hist_fk.append(thetas_deg_fk[0] % 360)
            t2_hist_fk.append(thetas_deg_fk[1] % 360)
            t3_hist_fk.append(thetas_deg_fk[2] % 360)
            reach1.setRect(-lengths[0], -lengths[0], 2 * lengths[0], 2 * lengths[0])
            reach2.setRect(positions_fk[0][0] - lengths[1], positions_fk[0][1] - lengths[1], 2 * lengths[1], 2 * lengths[1])
            reach3.setRect(positions_fk[1][0] - lengths[2], positions_fk[1][1] - lengths[2], 2 * lengths[2], 2 * lengths[2])
            arm1_fk.setData(*zip(origin, positions_fk[0]))
            arm2_fk.setData(*zip(positions_fk[0], positions_fk[1]))
            arm3_fk.setData(*zip(positions_fk[1], positions_fk[2]))
            trace_t1_fk.setData(t_hist, t1_hist_fk, skipFiniteCheck=True)
            trace_t2_fk.setData(t_hist, t2_hist_fk, skipFiniteCheck=True)
            trace_t3_fk.setData(t_hist, t3_hist_fk, skipFiniteCheck=True)
            dot_t1_fk.setData([t_now], [thetas_deg_fk[0] % 360])
            dot_t2_fk.setData([t_now], [thetas_deg_fk[1] % 360])
            dot_t3_fk.setData([t_now], [thetas_deg_fk[2] % 360])
        if IK_random or IK_path:
            if (t_now >= nextTrigger):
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
                print(f"New Setpoint: ({setpoint})")
                s.setData(np.array([setpoint]))
                t1_old_fd, t2_old_fd, t3_old_fd = thetas_current_fd
                t1_old_newton, t2_old_newton, t3_old_newton = thetas_current_newton
                t1_old_jt, t2_old_jt, t3_old_jt = thetas_current_jt
                t1_old_analytic, t2_old_analytic, t3_old_analytic = thetas_current_analytic
                # randomly select between 'elbow up' and 'elbow down'
                if IK_random and random.uniform(0,1) > 0.5:
                    a = t1_new_fd, t2_new_fd, t3_new_fd = IK_analytic(setpoint, lengths, True)
                else:
                    a = t1_new_fd, t2_new_fd, t3_new_fd = IK_analytic(setpoint, lengths, False)
                b = IK_newton(setpoint, thetas_current_newton, lengths, 0.80, 400)
                c = IK_FD(setpoint, thetas_current_fd, lengths, masses, 400)
                d = IK_Jac_Transpose(setpoint, thetas_current_jt, lengths, 400)
                t1_new_fd, t2_new_fd, t3_new_fd = c
                t1_new_newton, t2_new_newton, t3_new_newton = b
                t1_new_jt, t2_new_jt, t3_new_jt = d
                t1_new_analytic, t2_new_analytic, t3_new_analytic = a
                print(f"Analytical IK: {a}")
                print(f"Newton-Method IK: {b}")
                print(f"Forward Dynamics IK: {c}")
                print(f"Jacobian Transpose IK: {d}")
                print()

            # Ease thetas between setpoints

            time_fraction = np.clip((t_now - start_time) / (destination_time - start_time), 0, 1)
            if IK_path:
                eased_time_fraction = time_fraction
            if IK_random:
                tau = time_fraction
                eased_time_fraction = tau**3 * (10 - 15*tau +6*tau**2)
            d1_fd = wrap(t1_new_fd - t1_old_fd)
            d2_fd = wrap(t2_new_fd - t2_old_fd)
            d3_fd = wrap(t3_new_fd - t3_old_fd)
            thetas_current_fd[0] = t1_old_fd + d1_fd * eased_time_fraction
            thetas_current_fd[1] = t2_old_fd + d2_fd * eased_time_fraction
            thetas_current_fd[2] = t3_old_fd + d3_fd * eased_time_fraction

            d1_newton = wrap(t1_new_newton - t1_old_newton)
            d2_newton = wrap(t2_new_newton - t2_old_newton)
            d3_newton = wrap(t3_new_newton - t3_old_newton)
            thetas_current_newton[0] = t1_old_newton + d1_newton * eased_time_fraction
            thetas_current_newton[1] = t2_old_newton + d2_newton * eased_time_fraction
            thetas_current_newton[2] = t3_old_newton + d3_newton * eased_time_fraction

            d1_jt = wrap(t1_new_jt - t1_old_jt)
            d2_jt = wrap(t2_new_jt - t2_old_jt)
            d3_jt = wrap(t3_new_jt - t3_old_jt)
            thetas_current_jt[0] = t1_old_jt + d1_jt * eased_time_fraction
            thetas_current_jt[1] = t2_old_jt + d2_jt * eased_time_fraction
            thetas_current_jt[2] = t3_old_jt + d3_jt * eased_time_fraction

            d1_analytic = wrap(t1_new_analytic - t1_old_analytic)
            d2_analytic = wrap(t2_new_analytic - t2_old_analytic)
            d3_analytic = wrap(t3_new_analytic - t3_old_analytic)
            thetas_current_analytic[0] = t1_old_analytic + d1_analytic * eased_time_fraction
            thetas_current_analytic[1] = t2_old_analytic + d2_analytic * eased_time_fraction
            thetas_current_analytic[2] = t3_old_analytic + d3_analytic * eased_time_fraction

            # Update array values
            t_hist.append(t_now)

            positions_fd = FK_RRR(origin, *thetas_current_fd, *lengths)
            positions_newton = FK_RRR(origin, *thetas_current_newton, *lengths)
            positions_jt = FK_RRR(origin, *thetas_current_jt, *lengths)
            positions_analytic = FK_RRR(origin, *thetas_current_analytic, *lengths)

            t1_hist_fd.append(thetas_deg_fd[0] % 360)
            t2_hist_fd.append(thetas_deg_fd[1] % 360)
            t3_hist_fd.append(thetas_deg_fd[2] % 360)
            t1_hist_newton.append(thetas_deg_newton[0] % 360)
            t2_hist_newton.append(thetas_deg_newton[1] % 360)
            t3_hist_newton.append(thetas_deg_newton[2] % 360)
            t1_hist_jt.append(thetas_deg_jt[0] % 360)
            t2_hist_jt.append(thetas_deg_jt[1] % 360)
            t3_hist_jt.append(thetas_deg_jt[2] % 360)
            t1_hist_analytic.append(thetas_deg_analytic[0] % 360)
            t2_hist_analytic.append(thetas_deg_analytic[1] % 360)
            t3_hist_analytic.append(thetas_deg_analytic[2] % 360)

            # update plot
            arm1_fd.setData(*zip(origin, positions_fd[0]))
            arm2_fd.setData(*zip(positions_fd[0], positions_fd[1]))
            arm3_fd.setData(*zip(positions_fd[1], positions_fd[2]))
            arm1_newton.setData(*zip(origin,positions_newton[0]))
            arm2_newton.setData(*zip(positions_newton[0], positions_newton[1]))
            arm3_newton.setData(*zip(positions_newton[1], positions_newton[2]))
            arm1_jt.setData(*zip(origin,positions_jt[0]))
            arm2_jt.setData(*zip(positions_jt[0], positions_jt[1]))
            arm3_jt.setData(*zip(positions_jt[1], positions_jt[2]))
            arm1_analytic.setData(*zip(origin, positions_analytic[0]))
            arm2_analytic.setData(*zip(positions_analytic[0], positions_analytic[1]))
            arm3_analytic.setData(*zip(positions_analytic[1], positions_analytic[2]))
            trace_t1_fd.setData(t_hist, t1_hist_fd, skipFiniteCheck=True)
            trace_t2_fd.setData(t_hist, t2_hist_fd, skipFiniteCheck=True)
            trace_t3_fd.setData(t_hist, t3_hist_fd, skipFiniteCheck=True)
            trace_t1_newton.setData(t_hist, t1_hist_newton, skipFiniteCheck=True)
            trace_t2_newton.setData(t_hist, t2_hist_newton, skipFiniteCheck=True)
            trace_t3_newton.setData(t_hist, t3_hist_newton, skipFiniteCheck=True)
            trace_t1_jt.setData(t_hist, t1_hist_jt, skipFiniteCheck=True)
            trace_t2_jt.setData(t_hist, t2_hist_jt, skipFiniteCheck=True)
            trace_t3_jt.setData(t_hist, t3_hist_jt, skipFiniteCheck=True)
            trace_t1_analytic.setData(t_hist, t1_hist_analytic, skipFiniteCheck=True)
            trace_t2_analytic.setData(t_hist, t2_hist_analytic, skipFiniteCheck=True)
            trace_t3_analytic.setData(t_hist, t3_hist_analytic, skipFiniteCheck=True)
            dot_t1_fd.setData([t_now], [thetas_deg_fd[0] % 360])
            dot_t2_fd.setData([t_now], [thetas_deg_fd[1] % 360])
            dot_t3_fd.setData([t_now], [thetas_deg_fd[2] % 360])
            dot_t1_newton.setData([t_now], [thetas_deg_newton[0] % 360])
            dot_t2_newton.setData([t_now], [thetas_deg_newton[1] % 360])
            dot_t3_newton.setData([t_now], [thetas_deg_newton[2] % 360])
            dot_t1_jt.setData([t_now], [thetas_deg_jt[0] % 360])
            dot_t2_jt.setData([t_now], [thetas_deg_jt[1] % 360])
            dot_t3_jt.setData([t_now], [thetas_deg_jt[2] % 360])
            dot_t1_analytic.setData([t_now], [thetas_deg_analytic[0] % 360])
            dot_t2_analytic.setData([t_now], [thetas_deg_analytic[1] % 360])
            dot_t3_analytic.setData([t_now], [thetas_deg_analytic[2] % 360])

        p2.setXRange(t_now - window, t_now, padding=0.2)
        p3.setXRange(t_now - window, t_now, padding=0.2)
        p4.setXRange(t_now - window, t_now, padding=0.2)

    timer = pg.QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(update_rate)
    p1.setAspectLocked(True)
    pg.exec()