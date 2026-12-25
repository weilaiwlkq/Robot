"""Physical task and morphology metrics, aggregated across sampler processes."""
import numpy as np
from design_opt.utils.logger import LoggerRLV1
from khrylib.utils.stats_logger import StatsLogger


class SpeedLogger(LoggerRLV1):
    extra = ['velocity', 'speed_abs_error', 'speed_relative_error', 'tracking_reward',
             'control_cost', 'within_20pct', 'full_horizon', 'body_nodes', 'hinges',
             'mean_radius', 'mean_link_length', 'mean_gear', 'design_complete']

    def __init__(self, init_stats_logger=True, use_c_reward=False):
        super().__init__(init_stats_logger, use_c_reward)
        self.stats_names += self.extra
        if init_stats_logger:
            self.stats_loggers.update({k: StatsLogger() for k in self.extra})

    def start_episode(self, env):
        super().start_episode(env)
        self.last_info = {}
        self.had_execution = False

    def step(self, env, reward, c_reward, c_info, info):
        super().step(env, reward, c_reward, c_info, info)
        self.last_info = info
        if 'velocity' in info:
            self.had_execution = True
            for k in ['velocity', 'speed_abs_error', 'tracking_reward', 'control_cost']:
                self.stats_loggers[k].log(info[k])
            relative = info['speed_abs_error'] / env.cfg.reward_specs['target_speed']
            self.stats_loggers['speed_relative_error'].log(relative)
            self.stats_loggers['within_20pct'].log(float(relative <= 0.2))

    def end_episode(self, env):
        super().end_episode(env)
        self.stats_loggers['full_horizon'].log(float(self.last_info.get('full_horizon', False)))
        self.stats_loggers['design_complete'].log(float(self.had_execution))
        bodies = env.robot.bodies
        self.stats_loggers['body_nodes'].log(len(bodies))
        self.stats_loggers['hinges'].log(sum(j.type == 'hinge' for b in bodies for j in b.joints))
        # Read physical values from the compiled XML, never normalized policy coordinates.
        from lxml import etree
        root = etree.fromstring(env.cur_xml_str.encode())
        radii, lengths = [], []
        for g in root.findall('.//worldbody//geom'):
            if g.get('type') == 'capsule':
                radii.append(float(g.get('size').split()[0]))
                points = np.fromstring(g.get('fromto', ''), sep=' ')
                if len(points) == 6:
                    lengths.append(float(np.linalg.norm(points[3:] - points[:3])))
        gears = [float(m.get('gear', '1').split()[0]) for m in root.findall('./actuator/motor')]
        for key, values in [('mean_radius', radii), ('mean_link_length', lengths), ('mean_gear', gears)]:
            if values:
                self.stats_loggers[key].log(float(np.mean(values)))

    @classmethod
    def merge(cls, logger_list, **kwargs):
        logger = super().merge(logger_list, **kwargs)
        logger.physical_metrics = {k: logger.stats_loggers[k].avg() for k in cls.extra}
        return logger
