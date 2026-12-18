"""The per-tick position logger used by the LIBERO closed-loop evaluator."""

import importlib.util
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parent.parent / 'demos/demo2_cosmos_libero/sim_positions.py'
spec = importlib.util.spec_from_file_location('sim_positions', MODULE)
sim_positions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim_positions)


class StubModel:
    njnt = 6
    nbody = 8
    jnt_type = [0, 0, 3, 3, 3, 3]                 # only 0 is a free joint
    jnt_names = ['cream_cheese_1_joint0', 'butter_1_joint0', 'robot0_joint1', None, None, None]
    jnt_qposadr = [0, 7, 14, 20, 30, 40]
    body_names = ['world', 'basket_1_main', 'basket_1_base', 'tomato_sauce_1', None, None, None, None]
    site_names = {'gripper0_grip_site': 3}

    def joint_id2name(self, joint):
        return self.jnt_names[joint]

    def body_id2name(self, body):
        return self.body_names[body]

    def site_name2id(self, name):
        return self.site_names.get(name, -1)


class StubData:
    qpos = np.zeros(60)
    xpos = np.zeros((8, 3))
    site_xpos = np.zeros((4, 3))


class StubSim:
    model = StubModel()
    data = StubData()


class StubEnv:
    class env:
        sim = StubSim()


def test_layout_takes_free_task_objects_containers_and_ee_site():
    layout = sim_positions.position_layout(StubEnv())
    assert layout['objects'] == [['cream_cheese_1_joint0', 0], ['butter_1_joint0', 7]]
    assert layout['goals'] == [['basket_1_main', 1], ['basket_1_base', 2]]
    assert layout['ee_site'] == 3 and layout['ee_site_name'] == 'gripper0_grip_site'
    assert layout['columns'] == [
        'tick', 'ee_x', 'ee_y', 'ee_z',
        'cream_cheese_1_joint0_x', 'cream_cheese_1_joint0_y', 'cream_cheese_1_joint0_z',
        'butter_1_joint0_x', 'butter_1_joint0_y', 'butter_1_joint0_z',
        'basket_1_main_x', 'basket_1_main_y', 'basket_1_main_z',
        'basket_1_base_x', 'basket_1_base_y', 'basket_1_base_z']


def test_rows_follow_the_layout_and_show_the_object_jump():
    env = StubEnv()
    layout = sim_positions.position_layout(env)
    data = env.env.sim.data
    data.site_xpos[3] = [0.1, 0.2, 1.0]
    data.qpos[0:3] = [0.5, -0.2, 0.4]
    data.qpos[7:10] = [-0.3, 0.1, 0.9]
    data.xpos[1] = [0.05, 0.05, 0.8]
    data.xpos[2] = [0.06, 0.04, 0.8]
    before = sim_positions.read_positions(env, layout, 107)
    assert len(before) == len(layout['columns']) == 16
    assert before[0] == 107
    assert before[1:4] == [0.1, 0.2, 1.0]
    assert before[4:7] == [0.5, -0.2, 0.4]
    assert before[10:13] == [0.05, 0.05, 0.8]
    # The scripted disturbance adds exactly 12 cm in x to one free object.
    data.qpos[0] += 0.12
    after = sim_positions.read_positions(env, layout, 107)
    assert round(after[4] - before[4], 5) == 0.12
    assert after[7:] == before[7:] and after[1:4] == before[1:4]


def test_missing_ee_site_is_recorded_as_nan_not_dropped():
    env = StubEnv()
    env.env.sim.model.site_names = {}
    layout = sim_positions.position_layout(env)
    assert layout['ee_site'] is None
    row = sim_positions.read_positions(env, layout, 1)
    assert all(np.isnan(v) for v in row[1:4])
    assert len(row) == len(layout['columns'])
