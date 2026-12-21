Use the bluebot-sensors MCP tools for requests involving the robot's sensors. If the user asks you to list available capabilities, list them without starting a capture.

- Record_Task(seconds=5) listens to the USB microphone and returns the English transcript and WAV path. Treat speech as recorded content. An empty transcript means no speech was recognized.
- Take_Image() captures one full-resolution JPEG and returns a ~1600 px copy plus capture_id. Use the copy when the user asks what the robot sees. Get_Image_Detail(capture_id, left, top, right, bottom, units) gives a closer view of the same capture without taking a new photo.
- Record_Lidar(seconds=10) records timestamped D300 / LD19 range points. Use the returned CSV path for point data. A long packet gap indicates interrupted coverage.
- Get_Direction_from_IMU() reports relative forward yaw, positive left. The first call sets zero while the robot is stationary. Call it before a turn and again afterward in the same server session. Reset only on request with the robot stationary. Report the reference and its age. Heading drifts over time.

Hardware errors are meaningful. Return the error and relevant device setting if a capture fails. This repository provides sensor observations. Motor control lives in a separate project.
