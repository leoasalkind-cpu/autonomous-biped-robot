import json, numpy as np
L = "/home/leo/bluebot_walk_v13_ism330/logs/"
BASE = {"V13clr 12-04 03:11 OK": "ppo_floor_v13_cl_clr_3500k_20261204_031150.json",
        "V13str 12-04 02:53 OK": "ppo_floor_v13_cl_str_4000k_20261204_025305.json",
        "V13str 12-05 15:49 OK": "ppo_floor_v13_cl_str_4000k_20261205_154930.json",
        "t17p50 12-06 17:52 OK": "ppo_floor_v19_sess_t17p50_20261206_175234.json"}
DEC8 = {"t17p50 16:03:57": "ppo_floor_v19_sess_t17p50_20261208_160357.json",
        "t17p50 16:04:48": "ppo_floor_v19_sess_t17p50_20261208_160448.json",
        "t17p50 16:05:29": "ppo_floor_v19_sess_t17p50_20261208_160529.json",
        "t17p50 16:08:11": "ppo_floor_v19_sess_t17p50_20261208_160811.json",
        "t17p50 16:19:43": "ppo_floor_v19_sess_t17p50_20261208_161943.json",
        "t17p50 16:20:51": "ppo_floor_v19_sess_t17p50_20261208_162051.json",
        "t17p50 17:16:08": "ppo_floor_v19_sess_t17p50_20261208_171608.json",
        "wp1000k 17:24:00": "ppo_floor_v19_sess_wp1000k_20261208_172400.json",
        "wp1000k 17:24:49": "ppo_floor_v19_sess_wp1000k_20261208_172449.json",
        "V13str 17:30:10": "ppo_floor_v13_cl_str_4000k_20261208_173010.json"}
J = ["L roll ID8", "L pitch ID7", "L knee ID6", "L ankle ID5", "R roll ID4", "R pitch ID3", "R knee ID2", "R ankle ID1"]
def load(fn):
    d = json.load(open(L + fn)); T = d["ticks"]
    a = lambda k: np.array([x[k] for x in T], float)
    s = dict(d=d, T=T, t=a("t"), yaw=np.degrees(np.unwrap(a("yaw"))), gyro=a("gyro"), pitch=a("pitch_deg"), roll=a("roll_deg"),
             q_cmd=np.degrees(a("q_cmd")), q_meas=np.degrees(a("q_meas")), q_ref=np.degrees(a("q_ref")), phase=a("phase"),
             age=a("age_ms"), mps=a("cmd_mps"), vin=np.array([x.get("vin_v") or [np.nan]*8 for x in T], float))
    s["head"] = s["yaw"] - s["yaw"][0]
    return s
