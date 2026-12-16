"""All tunable parameters in one place."""
import numpy as np

#simulation
PHYSICS_HZ = 240
CONTROL_HZ = 30 # controller / EKF rate
LIDAR_EVERY = 6   # lidar every N control ticks 5 Hz
WHEEL_RADIUS = 0.05 # m nominal used by the estimator
WHEEL_BASE = 0.26 # m idstance between wheels
ROBOT_RADIUS = 0.19  # m bounding circle of the chassis
MAX_WHEEL_TORQUE = 1.5 # N m

#sensors noise is Gaussian
LIDAR_BEAMS = 360
LIDAR_MAX_RANGE = 6.0 # m
LIDAR_SIGMA = 0.02  # m
LIDAR_HEIGHT = 0.20   # m above ground
ENC_SIGMA_REL = 0.03 # noise as a fraction of each wheel increment
ENC_SIGMA_ABS = 5e-4  # rad dditive per reading
GYRO_SIGMA = 0.01 # rad/s
GYRO_BIAS = 0.004 # rad/s constant bias (unknown to the filter)
#motion limits
V_MAX = 0.40  # m/s
W_MAX = 1.5  # rad/s
A_MAX = 0.8 # m/s^2
ALPHA_MAX = 4.0 # rad/s^2

# occupancy grid
GRID_RES = 0.05  # m / cell
GRID_HALF_SIZE = 14.0  # SLAM grid spans +-this around the start pose
L_OCC, L_FREE, L_CLAMP = 0.85, -0.40, 5.0
L_OCC_THRESH, L_FREE_THRESH = 0.5, -0.2
INFLATION = 0.30  # m, obstacle inflation used by every planner
UNKNOWN_MARGIN = 0.20  # m, keep-out distance from unexplored cells
SAFETY_FRONT = 0.26 # m, no forward motion if a beam within +-25 deg is closer
SAFETY_SIDE = 0.22 # m, any beam in the front halfplane is closer
SAFETY_ESCAPE = 0.21 # m, anything closer than this: back straight away from it

#GraphSLAM
KF_DIST = 0.35 # new keyframe after this much translation (m)
KF_ANGLE = 0.40  #or rotation rad
ICP_SIGMA = 0.05 # effective point noise for ICP information
ICP_MIN_FITNESS = 0.55 # sequential scan match acceptance
LC_MIN_INDEX_GAP = 25 # loop closure: ignore the most recent keyframes
LC_SEARCH_RADIUS = 1.2 # m, candidate keyframes within this distance
LC_MIN_FITNESS = 0.70  # scan match score gate
LC_MAX_RMSE = 0.05 # m, residual gate
LC_MAX_CORRECTION = (0.8, 0.5)  # pose distance gate: (m, rad) from prediction
ODOM_SIGMA = (0.03, 0.03, 0.03)   # base odometry edge sigma (x, y, theta)
ODOM_SIGMA_REL = 0.10     # extra sigma per metre / radian travelled

# exploration
FRONTIER_MIN_CELLS = 8
EXPLORE_MAX_TIME = 1500.0     # s of simulated time
EXPLORE_RRT_ITERS = 8000    # cap; planning stops EXPLORE_RRT_REFINE its after 1st solution
EXPLORE_RRT_REFINE = 600

# RRT*
RRT_ITERS = 5000
RRT_STEP = 0.5
RRT_RADIUS = 1.0
RRT_GOAL_BIAS = 0.05

#pure pursuit algo
LOOKAHEAD = 0.35
GOAL_TOL = 0.06

#particle filter
PF_PARTICLES = 400
PF_BEAMS = 60
PF_SIGMA = 0.10 # likelihood field sigma (m)
LIDAR_ANGLES = np.linspace(-np.pi, np.pi, LIDAR_BEAMS, endpoint=False)
