"""Per-tick simulated positions for closed-loop LIBERO episodes.

The round-1/2 archives kept timings and counts only, so trajectory-level questions
(goal distance, recovery after a disturbance) were not answerable. These helpers
describe and read the raw positions once per control tick: end effector, every
free task object, and every container-like body. Values come from MuJoCo directly,
so the layout does not depend on which keys the LIBERO observation exposes.
"""

CONTAINER_WORDS = ('basket', 'plate', 'caddy', 'tray', 'bin', 'drawer', 'rack')
EE_SITES = ('gripper0_grip_site', 'gripper0_ee_ft_frame', 'gripper0_eef')


def position_layout(env):
    """Names and addresses of the positions logged after every control tick."""
    model = env.env.sim.model
    objects = []
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) != 0:
            continue  # free-floating task objects, not arm joints
        name = model.joint_id2name(joint) or f'joint{joint}'
        if 'robot' in name.lower():
            continue
        objects.append([name, int(model.jnt_qposadr[joint])])
    goals = []
    for body in range(model.nbody):
        name = model.body_id2name(body) or ''
        if any(word in name.lower() for word in CONTAINER_WORDS):
            goals.append([name, int(body)])
    ee_site, ee_name = None, None
    for candidate in EE_SITES:
        try:
            index = int(model.site_name2id(candidate))
        except Exception:
            index = -1
        if index >= 0:
            ee_site, ee_name = index, candidate
            break
    columns = ['tick', 'ee_x', 'ee_y', 'ee_z']
    columns += [f'{name}_{axis}' for name, _ in objects for axis in 'xyz']
    columns += [f'{name}_{axis}' for name, _ in goals for axis in 'xyz']
    return {'objects': objects, 'goals': goals, 'ee_site': ee_site,
            'ee_site_name': ee_name, 'columns': columns}


def read_positions(env, layout, tick):
    """One flat row: tick, end effector, then every object and goal position."""
    data = env.env.sim.data
    site = layout['ee_site']
    ee = data.site_xpos[site] if site is not None else (float('nan'),) * 3
    values = [float(v) for v in ee]
    for _, address in layout['objects']:
        values += [float(data.qpos[address + i]) for i in range(3)]
    for _, body in layout['goals']:
        goal = data.xpos[body]
        values += [float(goal[i]) for i in range(3)]
    return [tick] + [round(v, 5) for v in values]
