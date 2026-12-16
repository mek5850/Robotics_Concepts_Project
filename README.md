# ME 556 Final Project: Robot Explores a Maze, Maps It, Then Drives Around

This is my final project for ME 556. A small two-wheeled robot with a lidar gets dropped
into a maze it has never seen. It drives around on its own until it has mapped the whole
thing, then uses that map to plan routes and drive to 5 goal spots.

The robot never gets told where it actually is or what the real maze looks like. It has
to figure that out from its own noisy sensors. The real positions are only used at the
end to grade how well it did.

## How to run it

You need Python 3.10, 3.11 or 3.12.

```bash
pip install -r requirements.txt
python run_project.py --world 1
```

That runs the first maze and takes about a minute. Some other ways to run it:

```bash
python run_project.py --world 2                    # the second, bigger maze
python run_project.py --world 1 --gui --realtime   # watch the robot in a 3D window
```

If installing pybullet fails, try conda instead:
`conda install -c conda-forge pybullet numpy scipy matplotlib`

When it finishes it prints whether it passed my 3 goals, and saves some plots in
`results/world1/` (or `world2`):

- `map_and_trajectory.png`: the map the robot built, plus where it really went vs where it thought it went
- `trajectory_error.png`: how far off the robot's position guess was over time
- `paths.png`: the routes it planned and drove
- `metrics.json`: all the numbers

## How it works (in order)

1. **Explore.** The robot looks for "frontiers" (edges between the explored and unexplored parts of the map) and drives to the closest one. It repeats this until nothing is left to explore.
2. **Keep track of where it is.** An EKF combines the wheel encoders and the gyro to estimate how far the robot has moved.
3. **Build the map (GraphSLAM).** Every so often the robot saves a lidar scan and its position. It lines up scans with each other to correct the position guesses. When it comes back to a place it's already been (a "loop closure"), it uses that to fix the error that built up along the way.
4. **Plan routes.** RRT* finds a path to each goal on the robot's own map. I compare it against A* run on the real map to see how good the paths are.
5. **Drive.** A particle filter figures out where the robot is on the finished map, and a pure pursuit controller steers it along the path.

## Which file does what

| File | What it does |
|---|---|
| `run_project.py` | The main script. Runs everything above in order |
| `autonav/world.py` | Makes the two mazes |
| `autonav/simulator.py` | The PyBullet simulation, plus fake noisy sensors |
| `assets/diffbot.urdf` | The robot model |
| `autonav/ekf.py` | EKF (wheels + gyro) |
| `autonav/icp.py` | Lines up two lidar scans |
| `autonav/graph_slam.py`, `autonav/pose_graph.py` | GraphSLAM |
| `autonav/occupancy_grid.py` | The map |
| `autonav/frontier.py` | Picks where to explore next |
| `autonav/rrt_star.py` | RRT* planner |
| `autonav/astar.py` | A* (used only to compare) |
| `autonav/particle_filter.py` | Particle filter |
| `autonav/pure_pursuit.py` | Path following |
| `autonav/plotting.py` | Makes the plots |
| `autonav/config.py` | All the settings in one place |
| `make_video.py` | Records a demo video |

## Results

It passed all 3 goals on both mazes:

| Goal | World 1 | World 2 |
|---|---|---|
| Position error under 0.15 m | 0.034 m | 0.014 m |
| RRT* paths within 10% of A* | yes (worst +0.5%) | yes (worst -2.8%) |
| Reach each goal within 0.2 m, no crashes | yes (worst 0.08 m, 0 crashes) | yes (worst 0.05 m, 0 crashes) |

RRT* sometimes comes out *shorter* than A*. That's because A* can only move in 8
directions on the grid, so its paths zig-zag a little, while RRT* paths get straightened out.

## Making the video

```bash
python make_video.py --world 1
```

This saves `results/world1/demo.mp4`. It takes 5 to 8 minutes. (It needs the `imageio-ffmpeg` package, which is in `requirements.txt`.)
