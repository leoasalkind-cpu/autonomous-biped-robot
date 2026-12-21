# Model tree by era (diagrams)

One diagram per era. Grey nodes are parents from an earlier era; solid arrows = trained from that checkpoint; dotted arrows = also composed with a frozen part / second parent; dashed thick arrows = new start (random weights) after that model. ★ best / promoted / recommended, ◆ ran on the real robot. Full text tree: [TREE.md](TREE.md).

## Era 1 (11-19 → 11-23): first walkers, residual over a stepping reference, frozen-base composites

```mermaid
flowchart LR
  n_V1["V1 ·<br/>11-19"]
  n_V2["V2 ·<br/>11-19"]
  n_GoalV1["GoalV1 ·<br/>11-20"]
  n_V2_R5M["V2-R5M ◆·<br/>11-20"]
  n_V2_SC["V2-SC ◆<br/>11-20"]
  n_GoalV2["GoalV2 ★◆<br/>11-20"]:::best
  n_GoalV3["GoalV3 ·<br/>11-20"]
  n_GaitFT["GaitFT ·<br/>11-21"]
  n_GoalSU["GoalSU ·<br/>11-21"]
  n_GoalV3_1["GoalV3.1 ·<br/>11-21"]
  n_GoalV4["GoalV4 ·<br/>11-21"]
  n_JI["JI ·<br/>11-21"]
  n_Juan500K["Juan500K ·<br/>11-21"]
  n_SS10M["SS10M ·<br/>11-21"]
  n_V05_B["V05-B ·<br/>11-22"]
  n_V03["V03 ·<br/>11-22"]
  n_V04_A["V04-A ★<br/>11-22"]:::best
  n_V04_B["V04-B ·<br/>11-22"]
  n_V05_A["V05-A ★<br/>11-22"]:::best
  n_V06_A["V06-A ·<br/>11-22"]
  n_V06_A2["V06-A2 ★◆<br/>11-22"]:::best
  n_V06_B2["V06-B2 ·<br/>11-22"]
  n_V06_B3_A["V06-B3-A ★<br/>11-23"]:::best
  n_V06_B3_B["V06-B3-B ·<br/>11-23"]
  n_V06_B3_C["V06-B3-C ·<br/>11-23"]
  n_V06_C["V06-C ·<br/>11-23"]
  n_V1 ==>|new start| n_V2
  n_V2_R5M --> n_GoalV1
  n_V2_SC --> n_V2_R5M
  n_V2 --> n_V2_SC
  n_GoalV1 --> n_GoalV2
  n_GoalV2 --> n_GoalV3
  n_GoalV2 --> n_GaitFT
  n_GoalV2 --> n_GoalSU
  n_GoalV2 --> n_GoalV3_1
  n_GoalV2 --> n_GoalV4
  n_GoalV2 --> n_JI
  n_JI --> n_Juan500K
  n_Juan500K --> n_SS10M
  n_V04_A --> n_V05_B
  n_Juan500K --> n_V03
  n_GoalV2 -.-> n_V03
  n_GoalV2 --> n_V04_A
  n_Juan500K --> n_V04_B
  n_V04_A --> n_V05_A
  n_V05_A --> n_V06_A
  n_V06_A --> n_V06_A2
  n_V05_A -.-> n_V06_A2
  n_V06_A2 --> n_V06_B2
  n_V06_B2 --> n_V06_B3_A
  n_V06_A2 --> n_V06_B3_B
  n_V06_B2 --> n_V06_B3_C
  n_V06_B3_A --> n_V06_C
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 2 (11-25 → 11-28): stop and turn skills on a frozen V06-B3-A walker

```mermaid
flowchart LR
  n_V06_B3_A["V06-B3-A ★<br/>11-23"]:::ext
  n_SAS_V1["SAS-V1 ·<br/>11-27"]
  n_TIP_A1["TIP-A1 ★<br/>11-27"]:::best
  n_TC_B1["TC-B1 ·<br/>11-27"]
  n_TC_C1["TC-C1 ·<br/>11-27"]
  n_TC_A2["TC-A2 ·<br/>11-28"]
  n_TC_B2["TC-B2 ·<br/>11-28"]
  n_TC_C2["TC-C2 ★<br/>11-28"]:::best
  n_T90_P90["T90-P90 ·<br/>11-28"]
  n_T90_C90["T90-C90 ·<br/>11-28"]
  n_T91_C91["T91-C91 ·<br/>11-28"]
  n_V06_B3_A --> n_SAS_V1
  n_V06_B3_A --> n_TIP_A1
  n_V06_B3_A --> n_TC_B1
  n_V06_B3_A --> n_TC_C1
  n_TIP_A1 --> n_TC_A2
  n_TC_B1 --> n_TC_B2
  n_TC_C1 --> n_TC_C2
  n_TIP_A1 --> n_T90_P90
  n_TC_C2 --> n_T90_C90
  n_T90_C90 --> n_T91_C91
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 3 (11-29 → 12-03): retraining the whole walker (V7 → V13 curriculum lanes)

```mermaid
flowchart LR
  n_V06_A2["V06-A2 ★◆<br/>11-22"]:::ext
  n_V06_B3_A["V06-B3-A ★<br/>11-23"]:::ext
  n_V7["V7 ·<br/>11-29"]
  n_V8_A["V8-A ·<br/>11-30"]
  n_V8_B["V8-B ·<br/>11-30"]
  n_V8_C["V8-C ◆<br/>11-30"]
  n_V9_A["V9-A ·<br/>12-01"]
  n_V9_B["V9-B ◆<br/>12-01"]
  n_V9_C["V9-C ·<br/>12-01"]
  n_V9_D["V9-D ·<br/>12-01"]
  n_V9_E["V9-E ·<br/>12-01"]
  n_V10_A["V10-A<br/>12-01"]
  n_V10_B["V10-B<br/>12-01"]
  n_V11_V10B["V11-V10B ·<br/>12-02"]
  n_V11_V9B_A25["V11-V9B-A25 ·<br/>12-02"]
  n_V11_V9B_A50["V11-V9B-A50 ·<br/>12-02"]
  n_V11_V9B_B1["V11-V9B-B1 ·<br/>12-02"]
  n_V11_V9B_B2["V11-V9B-B2 ·<br/>12-02"]
  n_V11_V9B_C1["V11-V9B-C1 ★<br/>12-02"]:::best
  n_V11_V9B_C2["V11-V9B-C2<br/>12-02"]
  n_V12_AC["V12-AC ·<br/>12-02"]
  n_V12_AL["V12-AL ★<br/>12-02"]:::best
  n_V12_CL["V12-CL ★<br/>12-02"]:::best
  n_V13_AL_clearance["V13-AL_clearance ·<br/>12-03"]
  n_V13_AL_speed["V13-AL_speed ·<br/>12-03"]
  n_V13_AL_step_length["V13-AL_step_length ·<br/>12-03"]
  n_V13_AL_straight["V13-AL_straight ·<br/>12-03"]
  n_V13_AL_width["V13-AL_width ·<br/>12-03"]
  n_V13_CL_clearance["V13-CL_clearance ★◆<br/>12-03"]:::best
  n_V13_CL_speed["V13-CL_speed ·<br/>12-03"]
  n_V13_CL_step_length["V13-CL_step_length ·<br/>12-03"]
  n_V13_CL_straight["V13-CL_straight ★◆<br/>12-03"]:::best
  n_V13_CL_width["V13-CL_width ★◆<br/>12-03"]:::best
  n_V06_B3_A --> n_V7
  n_V06_A2 --> n_V8_A
  n_V06_A2 --> n_V8_B
  n_V06_A2 --> n_V8_C
  n_V8_C --> n_V9_A
  n_V8_C --> n_V9_B
  n_V8_C --> n_V9_C
  n_V8_C --> n_V9_D
  n_V8_C --> n_V9_E
  n_V9_D --> n_V10_A
  n_V9_D --> n_V10_B
  n_V10_B --> n_V11_V10B
  n_V9_B --> n_V11_V9B_A25
  n_V9_B --> n_V11_V9B_A50
  n_V11_V9B_A25 --> n_V11_V9B_B1
  n_V11_V9B_A25 --> n_V11_V9B_B2
  n_V11_V9B_B1 --> n_V11_V9B_C1
  n_V11_V9B_B2 --> n_V11_V9B_C2
  n_V11_V9B_C1 --> n_V12_AC
  n_V11_V9B_C1 --> n_V12_AL
  n_V11_V9B_C1 --> n_V12_CL
  n_V12_AL --> n_V13_AL_clearance
  n_V12_AL --> n_V13_AL_speed
  n_V12_AL --> n_V13_AL_step_length
  n_V12_AL --> n_V13_AL_straight
  n_V12_AL --> n_V13_AL_width
  n_V12_CL --> n_V13_CL_clearance
  n_V12_CL --> n_V13_CL_speed
  n_V12_CL --> n_V13_CL_step_length
  n_V12_CL --> n_V13_CL_straight
  n_V12_CL --> n_V13_CL_width
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 4 (12-04 → 12-08): skills on V13 (clearance, stop, turn, lift), session walkers, human-gait attempts

```mermaid
flowchart LR
  n_SAS_V1["SAS-V1 ·<br/>11-27"]:::ext
  n_V13_CL_clearance["V13-CL_clearance ★◆<br/>12-03"]:::ext
  n_V13_CL_straight["V13-CL_straight ★◆<br/>12-03"]:::ext
  n_V13_CL_width["V13-CL_width ★◆<br/>12-03"]:::ext
  n_V14_A["V14-A ★◆<br/>12-04"]:::best
  n_V14_B["V14-B ★◆<br/>12-04"]:::best
  n_V15_v13_clearance["V15-v13_clearance ·<br/>12-04"]
  n_V15_v13_straight["V15-v13_straight<br/>12-04"]
  n_V15_v13_width["V15-v13_width ·<br/>12-04"]
  n_V15_v14_clearance["V15-v14_clearance ★◆<br/>12-04"]:::best
  n_V15_v14_straight["V15-v14_straight ·<br/>12-04"]
  n_V16_A_4cm["V16-A_4cm ◆<br/>12-04"]
  n_V16_A_5cm["V16-A_5cm ·<br/>12-04"]
  n_V16_B_3cm["V16-B_3cm ·<br/>12-04"]
  n_V16_B_4cm["V16-B_4cm ◆·<br/>12-04"]
  n_V16_B_5cm["V16-B_5cm ·<br/>12-04"]
  n_V17_T["V17-T ★<br/>12-05"]:::best
  n_V17_S["V17-S ·<br/>12-05"]
  n_V17_Sres["V17-Sres ★◆<br/>12-05"]:::best
  n_V17_L["V17-L ·<br/>12-05"]
  n_V18_Lref13["V18-Lref13 ◆·<br/>12-05"]
  n_V18_Lref16r["V18-Lref16r ·<br/>12-05"]
  n_V18_stop_turn["V18-stop-turn<br/>12-05"]
  n_TurnV3["TurnV3<br/>12-05"]
  n_V19_sess_w6000k["V19-sess-w6000k ◆<br/>12-06"]
  n_V19_walk_pilot["V19-walk-pilot ·<br/>12-06"]
  n_TurnV4_Pslip["TurnV4-Pslip ·<br/>12-06"]
  n_TurnV4["TurnV4 ·<br/>12-06"]
  n_V19_walk["V19-walk ·<br/>12-06"]
  n_V19_sess_v3late["V19-sess-v3late ★◆<br/>12-06"]:::best
  n_V19_sess_t17p50["V19-sess-t17p50 ★◆<br/>12-06"]:::best
  n_V20["V20 ·<br/>12-06"]
  n_V21["V21 ·<br/>12-07"]
  n_V22_run1["V22-run1 ·<br/>12-07"]
  n_V22["V22 ·<br/>12-08"]
  n_V23_A["V23-A ·<br/>12-08"]
  n_V23_B["V23-B ·<br/>12-08"]
  n_V23_C["V23-C ·<br/>12-08"]
  n_V13_CL_straight --> n_V14_A
  n_V13_CL_clearance --> n_V14_B
  n_V13_CL_clearance --> n_V15_v13_clearance
  n_SAS_V1 -.-> n_V15_v13_clearance
  n_V13_CL_straight --> n_V15_v13_straight
  n_SAS_V1 -.-> n_V15_v13_straight
  n_V13_CL_width --> n_V15_v13_width
  n_SAS_V1 -.-> n_V15_v13_width
  n_V14_B --> n_V15_v14_clearance
  n_SAS_V1 -.-> n_V15_v14_clearance
  n_V14_A --> n_V15_v14_straight
  n_SAS_V1 -.-> n_V15_v14_straight
  n_V14_A --> n_V16_A_4cm
  n_V14_A --> n_V16_A_5cm
  n_V14_B --> n_V16_B_3cm
  n_V14_B --> n_V16_B_4cm
  n_V14_B --> n_V16_B_5cm
  n_V13_CL_straight --> n_V17_T
  n_V15_v13_straight --> n_V17_S
  n_SAS_V1 -.-> n_V17_S
  n_V15_v13_straight --> n_V17_Sres
  n_SAS_V1 -.-> n_V17_Sres
  n_V14_B --> n_V17_L
  n_V14_B --> n_V18_Lref13
  n_V14_B --> n_V18_Lref16r
  n_V17_Sres --> n_V18_stop_turn
  n_V17_T -.-> n_V18_stop_turn
  n_V17_T --> n_TurnV3
  n_V17_Sres -.-> n_TurnV3
  n_V18_stop_turn -.-> n_TurnV3
  n_V19_walk --> n_V19_sess_w6000k
  n_V17_Sres -.-> n_V19_sess_w6000k
  n_TurnV3 -.-> n_V19_sess_w6000k
  n_V19_walk --> n_V19_walk_pilot
  n_TurnV4 --> n_TurnV4_Pslip
  n_TurnV3 --> n_TurnV4
  n_V13_CL_clearance --> n_V19_walk
  n_V13_CL_clearance --> n_V19_sess_v3late
  n_V17_Sres -.-> n_V19_sess_v3late
  n_TurnV3 -.-> n_V19_sess_v3late
  n_V13_CL_clearance --> n_V19_sess_t17p50
  n_V17_Sres -.-> n_V19_sess_t17p50
  n_V17_T -.-> n_V19_sess_t17p50
  n_V18_stop_turn -.-> n_V19_sess_t17p50
  n_V19_sess_t17p50 --> n_V20
  n_V13_CL_clearance --> n_V21
  n_V21 --> n_V22_run1
  n_V21 --> n_V22
  n_V22 --> n_V23_A
  n_V21 --> n_V23_B
  n_V21 --> n_V23_C
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 5 (12-08 → 12-13): straight line, friction, pitch, turn/stop loops on the real rug

```mermaid
flowchart LR
  n_TurnV3["TurnV3<br/>12-05"]:::ext
  n_V13_CL_clearance["V13-CL_clearance ★◆<br/>12-03"]:::ext
  n_V13_CL_straight["V13-CL_straight ★◆<br/>12-03"]:::ext
  n_V17_Sres["V17-Sres ★◆<br/>12-05"]:::ext
  n_V19_sess_w6000k["V19-sess-w6000k ◆<br/>12-06"]:::ext
  n_V13_2["V13.2 ★<br/>12-09"]:::best
  n_V19_2["V19.2 ·<br/>12-09"]
  n_V19_2_sym["V19.2-sym ·<br/>12-09"]
  n_V13_3["V13.3 ★<br/>12-09"]:::best
  n_V19_4["V19.4 ·<br/>12-09"]
  n_SS_x3["SS-x3 ·<br/>12-09"]
  n_V13_line_pow2_accum["V13-line-pow2/accum ·<br/>12-09"]
  n_V13_line30_slope_x2_["V13-line30-slope(x2) ·<br/>12-09"]
  n_V13_line30p_slope["V13-line30p-slope ◆<br/>12-09"]
  n_V13_line30p_slope_pos["V13-line30p-slope_pos ★<br/>12-09"]:::best
  n_V13_dir_x2_["V13-dir(x2) ·<br/>12-09"]
  n_Surf_high["Surf-high ·<br/>12-09"]
  n_Surf_medium["Surf-medium ·<br/>12-09"]
  n_Surf_rug["Surf-rug ·<br/>12-09"]
  n_V13_foot_rand["V13-foot-rand<br/>12-10"]
  n_V13_foot_rweak["V13-foot-rweak<br/>12-10"]
  n_V31["V31 ★<br/>12-10"]:::best
  n_V31_rweak["V31-rweak ·<br/>12-10"]
  n_F1_1_15["F1.1_15 ·<br/>12-10"]
  n_F1_2_20["F1.2_20 ·<br/>12-10"]
  n_F1_3_25["F1.3_25 ·<br/>12-10"]
  n_V31_2["V31.2 ·<br/>12-10"]
  n_V32["V32<br/>12-10"]
  n_V33["V33 ·<br/>12-10"]
  n_V34["V34<br/>12-10"]
  n_V32_2["V32.2 ·<br/>12-10"]
  n_V35["V35 ·<br/>12-10"]
  n_V36["V36<br/>12-10"]
  n_V37["V37 ·<br/>12-10"]
  n_V38["V38<br/>12-10"]
  n_V39["V39 ·<br/>12-11"]
  n_V40["V40 ★◆<br/>12-11"]:::best
  n_V41_1["V41.1 ·<br/>12-11"]
  n_V41_2["V41.2 ★◆<br/>12-11"]:::best
  n_V41_3["V41.3 ·<br/>12-11"]
  n_V41_4["V41.4 ·<br/>12-11"]
  n_V50_10["V50-10 ★<br/>12-12"]:::best
  n_V50_4["V50-4 ·<br/>12-12"]
  n_V50_6["V50-6 ★<br/>12-12"]:::best
  n_V50_8["V50-8 ·<br/>12-12"]
  n_V51_1in10["V51-1in10<br/>12-12"]
  n_V51_1in100["V51-1in100<br/>12-12"]
  n_V51_1in30["V51-1in30<br/>12-12"]
  n_V51_off["V51-off<br/>12-12"]
  n_V52_1in10["V52-1in10<br/>12-12"]
  n_V52_1in100["V52-1in100<br/>12-12"]
  n_V52_1in30["V52-1in30<br/>12-12"]
  n_V52_off["V52-off ★<br/>12-12"]:::best
  n_V60_2["V60.2 ★◆<br/>12-12"]:::best
  n_V60_3["V60.3 ·<br/>12-12"]
  n_V60_5["V60.5 ·<br/>12-12"]
  n_V60_6["V60.6 ·<br/>12-12"]
  n_V60_7["V60.7 ·<br/>12-12"]
  n_V60_8["V60.8 ·<br/>12-12"]
  n_V60_9["V60.9 ·<br/>12-12"]
  n_V61_1["V61.1 ·<br/>12-12"]
  n_V61_2["V61.2 ·<br/>12-12"]
  n_V61_3["V61.3 ◆·<br/>12-12"]
  n_V62_1["V62.1 ★◆<br/>12-12"]:::best
  n_V62_2["V62.2 ·<br/>12-12"]
  n_V53_one["V53-one ★<br/>12-12"]:::best
  n_V53_two["V53-two ·<br/>12-12"]
  n_V63_1["V63.1 ★<br/>12-13"]:::best
  n_V63_2["V63.2 ·<br/>12-13"]
  n_V65_c1R584["V65-c1R584<br/>12-13"]
  n_V65_R365["V65-R365<br/>12-13"]
  n_V66_1["V66.1 ★<br/>12-13"]:::best
  n_V66_2["V66.2 ·<br/>12-13"]
  n_V67_1a["V67.1a ·<br/>12-13"]
  n_V67_1b["V67.1b ·<br/>12-13"]
  n_V67_1c["V67.1c ·<br/>12-13"]
  n_V65_J241["V65-J241<br/>12-13"]
  n_V65_L1490["V65-L1490 ★◆<br/>12-13"]:::best
  n_V65_S818["V65-S818<br/>12-13"]
  n_V65_R700["V65-R700<br/>12-13"]
  n_V65_J1728["V65-J1728<br/>12-13"]
  n_V65_J293["V65-J293 ★<br/>12-13"]:::best
  n_V65_R1454["V65-R1454 ★<br/>12-13"]:::best
  n_V67_2a["V67.2a ·<br/>12-13"]
  n_V67_2b["V67.2b ·<br/>12-13"]
  n_V67_2c["V67.2c ·<br/>12-13"]
  n_V67_3S["V67.3S ·<br/>12-13"]
  n_V67_3T["V67.3T ·<br/>12-13"]
  n_V13_CL_straight --> n_V13_2
  n_V19_sess_w6000k --> n_V19_2
  n_V19_sess_w6000k --> n_V19_2_sym
  n_V13_2 --> n_V13_3
  n_V19_2_sym --> n_V19_4
  n_V19_sess_w6000k --> n_SS_x3
  n_V13_CL_straight --> n_V13_line_pow2_accum
  n_V13_CL_straight --> n_V13_line30_slope_x2_
  n_V13_CL_straight --> n_V13_line30p_slope
  n_V13_CL_straight --> n_V13_line30p_slope_pos
  n_V13_line30p_slope --> n_V13_dir_x2_
  n_V13_line30p_slope_pos -.-> n_V13_dir_x2_
  n_V19_sess_w6000k --> n_Surf_high
  n_V19_sess_w6000k --> n_Surf_medium
  n_V19_sess_w6000k --> n_Surf_rug
  n_V13_line30p_slope --> n_V13_foot_rand
  n_V13_line30p_slope --> n_V13_foot_rweak
  n_V13_foot_rand --> n_V31
  n_V13_foot_rweak --> n_V31_rweak
  n_V31 --> n_F1_1_15
  n_F1_1_15 --> n_F1_2_20
  n_F1_2_20 --> n_F1_3_25
  n_V31 --> n_V31_2
  n_V31 --> n_V32
  n_V31 --> n_V33
  n_V31 --> n_V34
  n_V32 --> n_V32_2
  n_V34 --> n_V35
  n_V35 --> n_V36
  n_V36 --> n_V37
  n_V37 --> n_V38
  n_V36 --> n_V39
  n_V39 --> n_V40
  n_V40 --> n_V41_1
  n_V40 --> n_V41_2
  n_V40 --> n_V41_3
  n_V41_2 --> n_V41_4
  n_V13_CL_clearance --> n_V50_10
  n_V13_CL_clearance --> n_V50_4
  n_V13_CL_clearance --> n_V50_6
  n_V13_CL_clearance --> n_V50_8
  n_V50_6 --> n_V51_1in10
  n_V50_6 --> n_V51_1in100
  n_V50_6 --> n_V51_1in30
  n_V50_6 --> n_V51_off
  n_V51_1in10 --> n_V52_1in10
  n_V51_1in100 --> n_V52_1in100
  n_V51_1in30 --> n_V52_1in30
  n_V51_off --> n_V52_off
  n_V50_8 --> n_V60_2
  n_V50_8 --> n_V60_3
  n_V41_2 --> n_V60_5
  n_V41_2 --> n_V60_6
  n_V19_sess_w6000k --> n_V60_7
  n_V19_sess_w6000k --> n_V60_8
  n_V19_sess_w6000k --> n_V60_9
  n_TurnV3 --> n_V61_1
  n_TurnV3 --> n_V61_2
  n_TurnV3 --> n_V61_3
  n_V60_2 --> n_V62_1
  n_V60_2 --> n_V62_2
  n_V52_off --> n_V53_one
  n_V52_off --> n_V53_two
  n_V60_2 --> n_V63_1
  n_V60_2 --> n_V63_2
  n_TurnV3 --> n_V65_c1R584
  n_V65_c1R584 --> n_V65_R365
  n_V60_2 --> n_V66_1
  n_V60_2 --> n_V66_2
  n_V17_Sres --> n_V67_1a
  n_V17_Sres --> n_V67_1b
  n_V17_Sres --> n_V67_1c
  n_V65_R365 --> n_V65_J241
  n_V65_J241 --> n_V65_L1490
  n_V17_Sres --> n_V65_S818
  n_V65_L1490 --> n_V65_R700
  n_V65_R700 --> n_V65_J1728
  n_V65_J1728 --> n_V65_J293
  n_V65_L1490 --> n_V65_R1454
  n_V65_L1490 --> n_V67_2a
  n_V65_L1490 --> n_V67_2b
  n_V65_L1490 --> n_V67_2c
  n_V67_1b --> n_V67_3S
  n_V67_2a --> n_V67_3T
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 6 (12-13 → 12-16): the speedsters (precise walkers V80-V83, runners V100-V113)

```mermaid
flowchart LR
  n_V60_2["V60.2 ★◆<br/>12-12"]:::ext
  n_V100["V100 ◆<br/>12-13"]
  n_V80["V80 ★◆<br/>12-13"]:::best
  n_V101["V101 ◆<br/>12-14"]
  n_V81["V81 ◆<br/>12-14"]
  n_V102["V102 ★<br/>12-14"]:::best
  n_V103["V103<br/>12-14"]
  n_V82A["V82A ★<br/>12-14"]:::best
  n_V82B["V82B<br/>12-14"]
  n_V104["V104<br/>12-15"]
  n_V105["V105 ·<br/>12-15"]
  n_V83a["V83a ·<br/>12-15"]
  n_V83b["V83b<br/>12-15"]
  n_V106["V106<br/>12-15"]
  n_V107["V107 ◆<br/>12-15"]
  n_V108["V108 ·<br/>12-15"]
  n_V109R["V109R ★<br/>12-15"]:::best
  n_V109S["V109S ·<br/>12-15"]
  n_V110R["V110R ·<br/>12-15"]
  n_V110S["V110S ·<br/>12-15"]
  n_V111["V111 ·<br/>12-16"]
  n_V112["V112 ·<br/>12-16"]
  n_V113["V113 ★<br/>12-16"]:::best
  n_V60_2 --> n_V100
  n_V60_2 --> n_V80
  n_V100 --> n_V101
  n_V80 --> n_V81
  n_V101 --> n_V102
  n_V100 --> n_V103
  n_V81 --> n_V82A
  n_V81 --> n_V82B
  n_V102 --> n_V104
  n_V103 --> n_V105
  n_V82A --> n_V83a
  n_V82B --> n_V83b
  n_V101 --> n_V106
  n_V102 --> n_V107
  n_V107 --> n_V108
  n_V107 --> n_V109R
  n_V107 --> n_V109S
  n_V107 --> n_V110R
  n_V107 --> n_V110S
  n_V109R --> n_V111
  n_V109R --> n_V112
  n_V109R --> n_V113
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```

## Era 7 (12-17 → 12-20): imitation restart (V120/V122), walk-to-run ramp, recovery, soft-floor strategies (V131)

```mermaid
flowchart LR
  n_V113["V113 ★<br/>12-16"]:::ext
  n_V120["V120 ·<br/>12-17"]
  n_V121["V121 ·<br/>12-17"]
  n_V122["V122 ◆<br/>12-17"]
  n_V123["V123 ·<br/>12-17"]
  n_V124["V124<br/>12-17"]
  n_V124b["V124b<br/>12-17"]
  n_V124c["V124c<br/>12-17"]
  n_V125_run60["V125-run60<br/>12-17"]
  n_V125_stable["V125-stable ★<br/>12-17"]:::best
  n_V126_fric1["V126-fric1<br/>12-18"]
  n_V126_fric1p5["V126-fric1p5<br/>12-18"]
  n_V126_fric2["V126-fric2<br/>12-18"]
  n_V126_fric2p5["V126-fric2p5<br/>12-18"]
  n_V127a["V127a ★<br/>12-18"]:::best
  n_V127b["V127b ·<br/>12-18"]
  n_V130a["V130a<br/>12-19"]
  n_V130b["V130b ★<br/>12-19"]:::best
  n_V131_calm["V131-calm ★<br/>12-19"]:::best
  n_V131_smooth["V131-smooth ★<br/>12-19"]:::best
  n_V131_steps["V131-steps ★<br/>12-19"]:::best
  n_V113 ==>|new start| n_V120
  n_V113 --> n_V121
  n_V120 ==>|new start| n_V122
  n_V113 --> n_V123
  n_V122 --> n_V124
  n_V124 --> n_V124b
  n_V124b --> n_V124c
  n_V124c --> n_V125_run60
  n_V124c --> n_V125_stable
  n_V125_stable --> n_V126_fric1
  n_V125_stable --> n_V126_fric1p5
  n_V125_stable --> n_V126_fric2
  n_V125_stable --> n_V126_fric2p5
  n_V126_fric1 --> n_V127a
  n_V126_fric2 --> n_V127b
  n_V127a --> n_V130a
  n_V127a --> n_V130b
  n_V130b --> n_V131_calm
  n_V130b --> n_V131_smooth
  n_V130b --> n_V131_steps
  classDef ext fill:#eeeeee,stroke:#999999,color:#555555
  classDef best fill:#dff3e4,stroke:#2e7d32
```
