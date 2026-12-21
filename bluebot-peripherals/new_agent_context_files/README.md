Blue Bot is a small two-legged robot in a straight hallway, 1.5 m wide and 2 m long (see Hallway_layout_map.jpeg and context.json).
The robot starts at (0, 0), the middle of the hallway entrance, facing forward (+y).
Two doors, each 0.75 m wide, are at the far end of the side walls (y 1.25 to 2.0):
- Door 3 (room 3) on the LEFT wall, centre (-0.75, 1.625)
- Door 4 (room 4) on the RIGHT wall, centre (0.75, 1.625)
Spoken targets: "room 3" or "door 3" means Door 3 on the left; "room 4" or "door 4" means Door 4 on the right.
Goal: ENTER that room. The robot must pass completely through the doorway to the other side of the wall; stopping next
to the door or in the doorway is not enough. The Pi reports `passed_through` for each door from the LiDAR pose.
Typical route: walk forward to about y = 1.6 (level with the door centres), turn left for Door 3 or right for Door 4,
then walk forward through the doorway until the whole robot is past the wall line.
Walking: the walker model sets the speed; you choose only how many seconds to walk (planned distance = speed x seconds,
see walk_planning). The distance actually walked is measured by the LiDAR after each stop.
The hallway is narrow: never walk into the side walls or past the end wall at y = 2, and cross a side wall only inside
the doorway's span (y 1.25 to 2.0).
Unfinished moves: if a walk or turn did not complete what you wanted, keep calling the same command until the robot
reaches the point you wanted. Example: you command the robot to walk 1 m forward but the LiDAR shows it only completed
50 cm: call walk_forward again for the remaining 50 cm, and repeat until the measured total reaches 1 m. One walk is
at most a few seconds (walk_planning), so a long distance always takes several walks. For a turn (about 90 degrees):
if the measured turn is under 45 degrees, call the same turn again; if it is 45 degrees or more, do not repeat it.
